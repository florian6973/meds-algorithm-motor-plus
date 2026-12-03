"""The ACES-side translator environment: aces-to-motor, provisioned and called across a file boundary.

Why a second environment. aces-to-motor runs on aces-relaxations and ACES (`es-aces>=0.7.3`), which
require `meds>=0.4` (and numpy 2), while femr 0.2.4 and `meds_reader` 0.1.16 both pin `meds==0.3.3` and
femr's `nptyping` does not import under numpy 2; no femr release accepts `meds>=0.4`. A single resolution
is unsatisfiable, and overriding either side's pins would run one of them against a MEDS version it was
never tested on. aces-to-motor is designed for exactly this split -- "Inference is owned by the model's
own environment, not this package" -- so encode and decode run in their own pinned interpreter and
exchange only files with the model: `index.parquet` and `query.json` out of encode, `hazards.npz` into
decode.

The environment is built from `translator_env/requirements.lock` (complete, so it installs with
`--no-deps`; every entry, including `aces-relaxations==0.1.0`, comes from PyPI) and the in-repo
aces-to-motor fork (`motor_plus/aces_to_motor`, copied into the environment's site-packages as the
top-level package `aces_to_motor`). Both ship in the wheel as package data. The environment lives in a
directory keyed by the digest of the lock, the driver and the fork, so editing any of them rebuilds it.
It is created once, under a file lock, and reused; `MOTOR_PLUS_TRANSLATOR_ENV` overrides the location.
Provisioning needs `uv` (a declared dependency) and access to the package index on first use.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ENV_DIR = Path(__file__).parent / "translator_env"
PACKAGE_DIR = Path(__file__).parent / "aces_to_motor"
LOCK_FILE = ENV_DIR / "requirements.lock"
DRIVER = ENV_DIR / "driver.py"
PYTHON_VERSION = "3.12"
ENV_VARIABLE = "MOTOR_PLUS_TRANSLATOR_ENV"
READY_MARKER = ".motor_plus_translator_ready"

ACES_TO_MOTOR_BASE = "0df3ccbd353a8e9e87b7a138fa066510a9c0b794"  # in-repo fork; aces_to_motor/PROVENANCE.md
ACES_RELAXATIONS_VERSION = "0.1.0"  # PyPI; its source equals McDermottHealthAI/aces-relaxations @ adf4357
ACES_RELAXATIONS_REVISION = "adf435787169047c6e0de662461b4c0d9932608e"


class TranslatorError(RuntimeError):
    """The translator failed; the message carries its stderr, which is where the reason is."""


def _package_files() -> list[Path]:
    return sorted(p for p in PACKAGE_DIR.rglob("*") if p.is_file() and "__pycache__" not in p.parts)


def digest() -> str:
    """Identity of the translator environment: the lock, the driver, and the fork."""
    h = hashlib.sha256()
    for path in [LOCK_FILE, DRIVER, *_package_files()]:
        h.update(str(path.relative_to(Path(__file__).parent)).encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    h.update(PYTHON_VERSION.encode())
    return f"sha256:{h.hexdigest()}"


def identity() -> dict[str, Any]:
    """What a manifest records about the translator that produced or read an artifact."""
    return {
        "environment_digest": digest(),
        "aces_to_motor": {
            "source": "in-repo fork, motor_plus/aces_to_motor (does not track upstream)",
            "upstream": "https://github.com/McDermottHealthAI/aces-to-motor",
            "base_revision": ACES_TO_MOTOR_BASE,
        },
        "aces_relaxations": {
            "distribution": f"aces-relaxations=={ACES_RELAXATIONS_VERSION} (PyPI)",
            "repository": "https://github.com/McDermottHealthAI/aces-relaxations",
            "source_revision": ACES_RELAXATIONS_REVISION,
        },
    }


def _uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    try:
        from uv import find_uv_bin
    except ImportError as error:  # pragma: no cover - `uv` is a declared dependency
        raise TranslatorError("uv is required to provision the translator environment") from error
    return find_uv_bin()


def environment_dir() -> Path:
    configured = os.environ.get(ENV_VARIABLE)
    if configured:
        return Path(configured)
    cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache / "motor_plus" / f"translator-{digest().split(':', 1)[1][:16]}"


def _python(env: Path) -> Path:
    return env / ("Scripts" if sys.platform == "win32" else "bin") / "python"


def ensure_environment() -> Path:
    """Return the translator interpreter, building its environment first if needed."""
    env = environment_dir()
    expected = digest()
    marker = env / READY_MARKER
    if marker.is_file() and marker.read_text().strip() == expected:
        return _python(env)

    env.parent.mkdir(parents=True, exist_ok=True)
    with open(env.parent / f".{env.name}.lock", "w") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        if marker.is_file() and marker.read_text().strip() == expected:
            return _python(env)
        staging = Path(tempfile.mkdtemp(prefix=f".{env.name}.", dir=env.parent))
        try:
            uv = _uv()
            _run([uv, "venv", "--quiet", "--python", PYTHON_VERSION, str(staging)], what="create the translator venv")
            _run(
                [
                    uv, "pip", "install", "--quiet", "--no-deps",
                    "--python", str(_python(staging)),
                    "-r", str(LOCK_FILE),
                ],
                what="install the translator lock",
            )
            # The in-repo aces-to-motor fork, installed as the top-level package `aces_to_motor`.
            purelib = _run(
                [str(_python(staging)), "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                what="locate the translator site-packages",
            ).stdout.strip()
            shutil.copytree(PACKAGE_DIR, Path(purelib) / "aces_to_motor", ignore=shutil.ignore_patterns("__pycache__"))
            (staging / READY_MARKER).write_text(expected)
            if env.exists():
                shutil.rmtree(env)
            # Renaming a venv is safe for how it is used here: the interpreter derives `sys.prefix`
            # from its own path, so imports resolve after the move. Only console-script shebangs
            # embed the staging path, and this module calls the interpreter directly, never those.
            staging.replace(env)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
    return _python(env)


def _run(command: list[str], *, what: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    if result.returncode:
        raise TranslatorError(
            f"failed to {what} ({result.returncode}): {' '.join(command)}\n"
            f"--- stdout ---\n{result.stdout[-4000:]}\n--- stderr ---\n{result.stderr[-8000:]}"
        )
    return result


def call(action: str, request: dict[str, Any], *, workdir: Path) -> dict[str, Any]:
    """Run one driver action (`encode` or `decode`) in the translator environment."""
    python = ensure_environment()
    workdir.mkdir(parents=True, exist_ok=True)
    request_file = workdir / f"{action}_request.json"
    result_file = workdir / f"{action}_result.json"
    request_file.write_text(json.dumps(request, indent=2, sort_keys=True, default=str))
    _run([str(python), "-I", str(DRIVER), action, str(request_file), str(result_file)], what=f"run aces-to-motor {action}", cwd=workdir)
    return json.loads(result_file.read_text())
