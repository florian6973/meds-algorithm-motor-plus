# What the translator environment is built from

| Component | Source | Notes |
|---|---|---|
| aces-to-motor | **in-repo fork**, `src/motor_plus/aces_to_motor/` (base: McDermottHealthAI/aces-to-motor @ `0df3ccbd353a8e9e87b7a138fa066510a9c0b794`) | Maintained here, not tracking upstream; local changes and license in `aces_to_motor/PROVENANCE.md`. `motor_plus.translator` copies it into the environment's site-packages as `aces_to_motor`. |
| aces-relaxations | vendored wheel `aces_relaxations-0.1.dev46+gadf435787-py3-none-any.whl` | See below. |
| everything else | public PyPI, pinned in `requirements.lock` (from `requirements.in`) | Includes pytest and upstream's doctest helpers, so `tests/aces_to_motor` runs here. |

## aces-relaxations wheel

| | |
|---|---|
| Repository | https://github.com/McDermottHealthAI/aces-relaxations (**private**: a GitHub runner or MEDS-DEV cannot fetch it without credentials) |
| Commit | `adf435787169047c6e0de662461b4c0d9932608e` (main, "Merge pull request #23 ... normalized-sticks") |
| Version | `0.1.dev46+gadf435787` (setuptools-scm, from the commit above) |
| License | MIT, Copyright (c) 2026 Matthew McDermott (`LICENSE` in the wheel) |
| SHA-256 | `6ae5156d2734b6e1d8a086687be8b5a30bd578621c4c4a9d94f3eba32b1dc896` |
| Build | `git clone https://github.com/McDermottHealthAI/aces-relaxations.git && git -C aces-relaxations checkout adf435787169047c6e0de662461b4c0d9932608e && uv build --wheel --out-dir . ./aces-relaxations` |

The wheel is byte-identical to the one florian6973/meds-model-everyquery vendors (same SHA-256), so
MOTOR+ and EveryQuery share one normal form.

After changing the wheel, `requirements.in`, or the fork, recompile `requirements.lock` if
dependencies changed (command in `requirements.in`). `motor_plus.translator.digest()` covers the
lock, the wheel, the driver and every file of the fork, so a changed input builds a fresh environment.
