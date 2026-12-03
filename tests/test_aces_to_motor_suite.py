"""Run the in-repo aces-to-motor fork's own suite inside the translator environment.

`motor_plus/aces_to_motor` imports ACES 0.7 (meds >= 0.4), which cannot be installed next to femr 0.2.4
(meds == 0.3.3), so its tests and doctests run under the translator interpreter -- the same one, with the
same installed copy of the package, that `predict` uses. The fixture plugin is upstream's conftest.
"""

import subprocess
from pathlib import Path

from motor_plus import _translator as translator

ROOT = Path(__file__).parents[1]
SUITE = ROOT / "tests" / "aces_to_motor"


def test_aces_to_motor_suite_passes_in_the_translator_environment():
    python = translator.ensure_environment()
    installed = subprocess.run(
        [str(python), "-I", "-c", "import aces_to_motor, pathlib; print(pathlib.Path(aces_to_motor.__file__).parent)"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    result = subprocess.run(
        [
            str(python), "-m", "pytest", "-q", "-p", "no:cacheprovider",
            "-c", str(SUITE / "pytest.ini"), "--rootdir", str(SUITE),
            installed, str(SUITE),
        ],
        capture_output=True,
        text=True,
        cwd=SUITE,
        env={"PYTHONPATH": str(SUITE), "PATH": "/usr/bin:/bin"},
    )
    tail = "\n".join(result.stdout.splitlines()[-25:])
    assert result.returncode == 0, f"{tail}\n{result.stderr[-3000:]}"
    assert " passed" in tail and "failed" not in tail, tail
