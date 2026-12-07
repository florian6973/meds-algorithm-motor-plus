# What the translator environment is built from

| Component | Source | Notes |
|---|---|---|
| aces-to-motor | **in-repo fork**, `src/motor_plus/aces_to_motor/` (base: McDermottHealthAI/aces-to-motor @ `0df3ccbd353a8e9e87b7a138fa066510a9c0b794`) | Maintained here, not tracking upstream; local changes and license in `aces_to_motor/PROVENANCE.md`. `motor_plus._translator` copies it into the environment's site-packages as `aces_to_motor`. |
| aces-relaxations | PyPI, `aces-relaxations==0.1.0`, pinned in `requirements.lock` | See below. |
| everything else | public PyPI, pinned in `requirements.lock` (from `requirements.in`) | Includes pytest and upstream's doctest helpers, so `tests/aces_to_motor` runs here. |

## aces-relaxations

| | |
|---|---|
| Distribution | `aces-relaxations==0.1.0` on PyPI (MIT, Copyright (c) 2026 Matthew McDermott) |
| Source | https://github.com/McDermottHealthAI/aces-relaxations |
| Equivalence | The 0.1.0 package source is identical to commit `adf435787169047c6e0de662461b4c0d9932608e`, the revision this repository previously vendored as the wheel `aces_relaxations-0.1.dev46+gadf435787` (SHA-256 `6ae5156d2734b6e1d8a086687be8b5a30bd578621c4c4a9d94f3eba32b1dc896`). The commits between `adf4357` and the 0.1.0 release touch only CI, `uv.lock` and development tools. |
| Shared with | `meds-algorithm-everyquery` 0.1.0 pins the same release, so MOTOR+ and EveryQuery share one normal form. |

The lock was recompiled with the previous lock as constraints, so only the aces-relaxations line changed
(every other pin, e.g. `es-aces==0.7.3`, `meds==0.4.1`, `polars==1.44.2`, is the version the translator
was tested with before). The lock resolves identically for x86_64 and aarch64 Linux.

After changing `requirements.in` or the fork, recompile `requirements.lock` if dependencies changed
(command in `requirements.in`). `motor_plus._translator.digest()` covers the lock, the driver and every
file of the fork, so a changed input builds a fresh environment.

## Packaging

`translator_env/` (lock, `requirements.in`, `driver.py`, this file) and `aces_to_motor/` are inside the
`motor_plus` package, so the wheel carries them and an installation from PyPI can build the environment.
`tests/wheel_smoke.py --translator` (run by `scripts/check_distribution.sh`) provisions it from the
installed wheel and imports aces-to-motor and aces-relaxations there.
