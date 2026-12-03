# `motor_plus/aces_to_motor`: a maintained in-repo fork

This package is aces-to-motor, maintained here as part of MOTOR+. **It does not track upstream.**

| | |
|---|---|
| Upstream | https://github.com/McDermottHealthAI/aces-to-motor (private) |
| Base commit | `0df3ccbd353a8e9e87b7a138fa066510a9c0b794` (main, "Merge pull request #1 ... actions group") |
| License | MIT, Copyright (c) 2026 Matthew McDermott (`LICENSE`, kept unchanged) |
| Why in-repo | The upstream repository is private, forking it is disabled, and the user has pull access only, so changes cannot be proposed upstream. Vendoring it as source keeps it reviewable, testable and installable without credentials. |

It is imported as the top-level package `aces_to_motor` inside MOTOR+'s **translator environment**
(`motor_plus._translator` copies this directory into that environment's site-packages). It is never
imported in the model environment: aces-to-motor depends on ACES 0.7, which needs `meds>=0.4`, while
femr 0.2.4 pins `meds==0.3.3`.

## Local changes since `0df3ccb`

1. **Runs on aces-relaxations main @ `adf4357`.** Main was rewritten (aces-relaxations PR #18) and no
   longer exports `restrict_to_vocabulary`, `vocabulary_matches`, `label_only`, `MARGINAL_CODE` or
   `relax`, which `0df3ccb` imported; its tested revision `8639ddd` survives only on
   `refs/pull/10/head`. `vocabulary.py` (`restrict_to_vocabulary`, `vocabulary_matches`,
   `matching_codes`, `quantized_value_codes`, `MARGINAL_CODE`) and `encode.label_only` are moved here
   unchanged from `8639ddd`, with their doctests; the test fixtures no longer import `relax`.
   The translator now installs `aces-relaxations==0.1.0` from PyPI, whose source is identical to
   `adf4357` (`../translator_env/PROVENANCE.md`).
2. **Prediction-time rebase pre-pass** (`rebase.py`, ported from the EveryQuery translator in
   florian6973/meds-model-everyquery): trigger-rooted criteria windows are re-anchored on the prediction
   time before normalization (label-preserving; recorded first in the relaxation report), so MEDS-DEV
   `mortality/in_icu/first_24h` is posable. `encode`, `to_model_query` and `encode_tasks` take
   `prepass_notes`; the CLI loads tasks through `rebase.load_task_config`. It is model-independent and
   would belong in aces-relaxations, shared with EveryQuery.
3. **No direct `meds` import**: `schema.py` names the label columns as literals instead of reading them
   from `meds.LabelSchema`.

Changes 1 and 2 were developed as one commit (`1068ddaa66f829b872710f1b44a04ef963af3899`) on a local
`port-aces-relaxations-main` branch of `0df3ccb`; that commit was never pushed anywhere.

## Tests

Upstream's tests and doctests live in `tests/aces_to_motor/` (fixtures in
`aces_to_motor_fixtures.py`, loaded with `-p`; the rebase's ACES-equivalence tests use a synthetic ICU
cohort ported from EveryQuery). They run inside the translator environment, driven from the model
environment by `tests/test_aces_to_motor_suite.py`. `README.md` is upstream's, unchanged; its install
and `uv` instructions refer to the upstream repository, not to this copy.
