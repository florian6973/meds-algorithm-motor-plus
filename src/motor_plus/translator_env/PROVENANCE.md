# Vendored wheels

Both packages come from **private** McDermottHealthAI repositories, so neither can be fetched by a
GitHub runner (or MEDS-DEV) without credentials. They are vendored here as wheels built from exact
commits. The translator environment installs them from this directory (`--find-links`); every other
translator dependency comes from public PyPI, pinned in `requirements.lock`.

| Wheel | Repository | Commit | License | SHA-256 |
|---|---|---|---|---|
| `aces_to_motor-0.1.dev7+g1068dda-py3-none-any.whl` | https://github.com/McDermottHealthAI/aces-to-motor (private) | `1068ddaa66f829b872710f1b44a04ef963af3899`: the port branch `port-aces-relaxations-main` on top of `0df3ccbd353a8e9e87b7a138fa066510a9c0b794` (main). The commit exists only as `patches/aces-to-motor/0001-*.patch` in this repository: forking aces-to-motor is disabled and the user has pull access only, so it could not be pushed or proposed as a PR. | MIT (Copyright (c) 2026 Matthew McDermott; `LICENSE` in the wheel) | `e2e16540c763051b08849cb789dad830696121d6ba1f2b494cc5c36227a72a22` |
| `aces_relaxations-0.1.dev46+gadf435787-py3-none-any.whl` | https://github.com/McDermottHealthAI/aces-relaxations (private) | `adf435787169047c6e0de662461b4c0d9932608e` (main, "Merge pull request #23 ... normalized-sticks") | MIT (Copyright (c) 2026 Matthew McDermott; `LICENSE` in the wheel) | `6ae5156d2734b6e1d8a086687be8b5a30bd578621c4c4a9d94f3eba32b1dc896` |

The aces-relaxations wheel is byte-identical to the one florian6973/meds-model-everyquery vendors
(`vendor/aces_relaxations-0.1.dev46+gadf435787-py3-none-any.whl`, same SHA-256), so MOTOR+ and
EveryQuery share one normal form.

## What the aces-to-motor port changes

aces-relaxations main was rewritten (PR #18) and no longer exports `restrict_to_vocabulary`,
`vocabulary_matches`, `label_only`, `MARGINAL_CODE` or `relax`, which aces-to-motor `0df3ccb` imported;
its tested revision `8639ddd` survives only on `refs/pull/10/head`. The port (one commit):

- moves the vocabulary module and `label_only` into aces-to-motor, unchanged from `8639ddd`, with their
  doctests and new unit tests;
- pins aces-relaxations to main @ `adf4357`;
- adds the label-preserving prediction-time rebase (`aces_to_motor.rebase`, ported from EveryQuery's
  translator) as a pre-pass, recorded first in the relaxation report, with ACES-equivalence tests, so
  MEDS-DEV `mortality/in_icu/first_24h` becomes posable. It is model-independent and should move to
  aces-relaxations.

aces-to-motor's suite at the port commit: 50 passed (36 pre-existing, unchanged, plus the moved
doctests and the rebase/vocabulary tests).

## Build commands

```bash
# aces-to-motor: main @ 0df3ccb plus this repository's patch series
git clone https://github.com/McDermottHealthAI/aces-to-motor.git
git -C aces-to-motor checkout -b port-aces-relaxations-main 0df3ccbd353a8e9e87b7a138fa066510a9c0b794
git -C aces-to-motor am ../patches/aces-to-motor/*.patch
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ACES_TO_MOTOR=0.1.dev7+g1068dda uv build --wheel --out-dir . ./aces-to-motor

# aces-relaxations: main @ adf4357 (as meds-model-everyquery builds it)
git clone https://github.com/McDermottHealthAI/aces-relaxations.git
git -C aces-relaxations checkout adf435787169047c6e0de662461b4c0d9932608e
uv build --wheel --out-dir . ./aces-relaxations
```

`git am` on another machine produces a different commit SHA from `1068dda` (committer time), but the
same tree. After replacing a wheel, recompile `requirements.lock` (command in `requirements.in`);
`motor_plus.translator.digest()` then changes, so a fresh environment is built.
