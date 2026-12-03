"""Run with the installed wheel's Python using -I; no source checkout on sys.path.

This checks packaging, not scientific correctness. Besides the template's checks it verifies that the
translator environment's inputs (``translator_env/`` and the in-repo ``aces_to_motor`` fork) ship in the
wheel, and with ``--translator`` provisions that environment from the installed wheel (network access to
the package index is required) and imports aces-to-motor and aces-relaxations inside it.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from importlib.resources import files
from pathlib import Path

from motor_plus import MOTORPlus, MOTORPlusConfig
from motor_plus.motor_plus import create_repository


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orchestration", action="store_true")
    parser.add_argument("--translator", action="store_true", help="provision the translator environment")
    args = parser.parse_args()
    assert MOTORPlus.__module__.startswith("motor_plus.")
    assert MOTORPlusConfig.__module__.startswith("motor_plus.")
    repository = create_repository()
    resources = files("motor_plus") / "resources"
    assert (resources / "runs" / "run.yaml").is_file()
    for profile in repository.profiles:
        assert (resources / "algorithms" / profile / "model.yaml").is_file()
    package = files("motor_plus")
    for name in ("requirements.lock", "requirements.in", "driver.py", "PROVENANCE.md"):
        assert (package / "translator_env" / name).is_file(), name
    assert not list(Path(str(package / "translator_env")).glob("*.whl")), "no vendored wheels"
    for name in ("__init__.py", "encode.py", "decode.py", "rebase.py", "vocabulary.py", "LICENSE", "PROVENANCE.md"):
        assert (package / "aces_to_motor" / name).is_file(), name
    if args.translator:
        from motor_plus import _translator

        python = _translator.ensure_environment()
        probe = "import aces_relaxations, aces_to_motor, meds, importlib.metadata as m; print(m.version('aces-relaxations'), m.version('meds'))"
        result = subprocess.run([str(python), "-I", "-c", probe], check=True, text=True, capture_output=True)
        assert result.stdout.split() == ["0.1.0", "0.4.1"], result.stdout
    executable = Path(sys.executable).parent / ("motor-plus" + (".exe" if sys.platform == "win32" else ""))
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        result = subprocess.run([str(executable), "profiles"], cwd=root, check=True, text=True, capture_output=True)
        assert result.stdout.splitlines() == list(repository.profiles)
        for profile in repository.profiles:
            result = subprocess.run([str(executable), "commands", "--profile", profile], cwd=root, check=True, text=True, capture_output=True)
            assert result.stdout.splitlines() == list(repository.profile_commands(profile))
        if args.orchestration:
            # A preprocessing-only dry run requires no fitted artifacts or task-specific labels.
            # Algorithms with mandatory configuration fields should add representative overrides here.
            (root / "inputs").mkdir()
            (root / "predicates.yaml").write_text("predicates: {}\n", encoding="utf-8")
            result = subprocess.run(
                [str(executable), "run", "--dry-run", f"profile={next(iter(repository.profiles))}",
                 "stages=[preprocess_data]", f"output_dir={root / 'planned'}",
                 f"inputs.meds_dir={root / 'inputs'}", f"inputs.predicates_file={root / 'predicates.yaml'}"],
                cwd=root, check=True, text=True, capture_output=True,
            )
            plan = json.loads(result.stdout)
            assert [stage["name"] for stage in plan["stages"]] == ["preprocess_data"]
            assert not (root / "planned").exists()
    print("Installed imports, commands, packaged resources, translator inputs and requested checks passed.")


if __name__ == "__main__":
    main()
