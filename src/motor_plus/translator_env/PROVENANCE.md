# Vendored wheels

Both packages come from **private** McDermottHealthAI repositories, so neither can be fetched by a
GitHub runner (or MEDS-DEV) without credentials. They are vendored here as wheels built from exact
commits. The translator environment installs them from this directory (`--find-links`); every other
translator dependency comes from public PyPI, pinned in `requirements.lock`.

| Wheel | Repository | Commit | License |
|---|---|---|---|
| `aces_to_motor-0.1.dev6+g0df3ccbd3-py3-none-any.whl` | https://github.com/McDermottHealthAI/aces-to-motor | `0df3ccbd353a8e9e87b7a138fa066510a9c0b794` | MIT (Copyright (c) 2026 Matthew McDermott; `LICENSE` inside the wheel) |
| `aces_relaxations-0.1.dev18+g8639dddfc-py3-none-any.whl` | https://github.com/McDermottHealthAI/aces-relaxations | `8639dddfc1982465d70106e4daf6a65efa687cd0` | MIT (Copyright (c) 2026 Matthew McDermott; `LICENSE` inside the wheel) |

## Why these commits

- aces-to-motor `0df3ccb` is the head of its `main` at the time of vendoring.
- Its `uv.lock` pins aces-relaxations `8639ddd`. aces-relaxations `main` was later rewritten (PR #18,
  "Trim main to the normalized form, degeneracies, and constraint simplification") and no longer
  exports `restrict_to_vocabulary`, `label_only` or `vocabulary_matches`, which aces-to-motor imports.
  `8639ddd` is now reachable only through `refs/pull/10/head`.

## Build commands

```bash
# aces-to-motor
git clone https://github.com/McDermottHealthAI/aces-to-motor.git && git -C aces-to-motor checkout 0df3ccbd353a8e9e87b7a138fa066510a9c0b794
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ACES_TO_MOTOR=0.1.dev6+g0df3ccbd3 uv build --wheel --out-dir . ./aces-to-motor

# aces-relaxations (the commit is only on a pull-request ref)
git clone https://github.com/McDermottHealthAI/aces-relaxations.git aces-relaxations
git -C aces-relaxations fetch origin refs/pull/10/head
git -C aces-relaxations checkout --detach 8639dddfc1982465d70106e4daf6a65efa687cd0
SETUPTOOLS_SCM_PRETEND_VERSION_FOR_ACES_RELAXATIONS=0.1.dev18+g8639dddfc uv build --wheel --out-dir . ./aces-relaxations
```

The version strings are what setuptools-scm reports for those commits (the git-dependency resolution
of aces-to-motor's own `uv.lock` names `0.1.dev18+g8639dddfc`). Both wheels are pure Python
(`py3-none-any`). After replacing a wheel, recompile `requirements.lock` (command in
`requirements.in`); `motor_plus.translator.digest()` then changes, so a fresh environment is built.
