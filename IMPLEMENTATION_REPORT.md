# Implementation report: MOTOR+

MOTOR+ is MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only
ACES task from its *pre-training* time-to-event head, through aces-to-motor's reduction, with no
task-specific training. Status: **pre-demo**. The local and MEDS-DEV gates pass; the MIMIC-IV demo and
the full-data run need human approval and have not been run.

## Source

- Paper/repository: https://github.com/gkondas/femr_runner, https://github.com/McDermottHealthAI/aces-to-motor, https://github.com/florian6973/meds-model-motor (preprocess/pretrain), https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
- Exact revision/version:
  - florian6973/meds-model-motor @ `ce686d0` (`preprocess_data`, `pretrain`, FEMR backend, extended manifest).
  - gkondas/femr_runner @ `0890ff2` (`scripts/eval.py`: `head_logits`, `p_within`, `match_logits_to_rows`).
  - McDermottHealthAI/aces-to-motor @ `0df3ccbd353a8e9e87b7a138fa066510a9c0b794` (encode/decode).
  - McDermottHealthAI/aces-relaxations @ `8639dddfc1982465d70106e4daf6a65efa687cd0` (aces-to-motor's tested revision; vendored wheel, see below).
  - som-shahlab/femr @ `a67aad87c44c4ec9581c65d079287b27ceb391fc` (inherited from meds-model-motor).
  - Template: florian6973/MEDS_model_template branch `zero-shot-task-interface` (PR #29).

## Model profile choice

- Selected model profile: `zero_shot_materialized`
- Justification: MOTOR has a task-independent pre-training stage (`pretrain`) and no task-specific
  training in this use. The expensive, task-conditioned step is reading the backbone's hazards at the
  requested keys. That is `infer`, which publishes the aces-to-motor bundle (query plus `hazards.npz`).
  The cheap probability composition is `predict` (aces-to-motor decode). Splitting at that boundary is
  exactly aces-to-motor's own encode -> model inference -> decode split.

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| meds-model-motor `preprocess_data` (MEDS -> meds_reader, train-split tokenizer and MOTOR prefit) | ported (vendored unchanged) | `commands.PreprocessData`, `femr_backend`, `meds_io`, `cohort`, `config` | Same backbone as meds-model-motor. Its `patients` artifact format family is kept, so artifacts are interchangeable. |
| meds-model-motor `pretrain` (training and `pretrain.adopt=`) | ported, one addition | `commands.Pretrain`, `write_model_metadata` | Also writes aces-to-motor's `metadata.json` (`vocabulary` = task-head codes in head order). A meds-model-motor checkpoint can be adopted. |
| meds-model-motor `supervised_train` / adapted `predict` | omitted | n/a | Zero-shot: no task-specific fitting. |
| meds-model-motor extended `measured_artifact` (`gpu_metrics`, `extra`) | ported | `src/meds_model_contract/manifest.py` | Needed by the vendored commands; a superset of the template's version. |
| femr_runner `head_logits` (MOTORTaskHead logit path) | ported | `hazards.head_logits` | Verbatim logic. |
| femr_runner base-2 hazard convention (`2**logit` per second) and `p_within` | ported, tested | `hazards.rates_from_logits`; `tests/test_hazards.py::test_bundle_decodes_to_femr_runners_readout` | aces-to-motor's real decode of our bundle equals `p_within` to float32 precision for a single-code fixed-horizon task. |
| femr_runner `match_logits_to_rows` | adapted (via meds-model-motor) | `femr_backend.assign_positions` | meds-model-motor's operator-approved tie-break by deepest history. |
| aces-to-motor encode (vocabulary restriction, normalize, label_only, last_link_target) | ported (called, not copied) | `translator_env/driver.py::encode` | Runs in the translator environment (see "Two environments"). |
| aces-to-motor hazards contract (`hazards.npz`) | implemented (new) | `hazards.compute`, `hazards.write_bundle` | aces-to-motor leaves inference to "the model's own environment"; femr_runner computes the right logits but writes no bundle. |
| aces-to-motor marginal CDF (`marginal_*` arrays) | implemented (new) | `hazards.mean_cdf`; `tests/test_hazards.py::test_mean_cdf_matches_its_definition` | Mean first-occurrence CDF over the full task head, on a log grid out to aces-to-motor's 200-year cap. |
| aces-to-motor decode | ported (called) | `translator_env/driver.py::decode` | Unchanged `DecodeOptions` (seeded Monte Carlo for mixed bounds). |
| aces-to-motor `relaxation_report.md` | kept and mapped | `bundle/relaxation_report.md` plus `relaxations.yaml` from `ledger.build` | Prose notes mapped to the contract's ledger. |
| aces-to-motor multi-task bundles (one inference pass for many tasks) | omitted | n/a | The contract runs one task per `infer`. A follow-up could share one pass across tasks. |
| aces-relaxations `degeneracies` check | omitted | n/a | Absent at the pinned `8639ddd`. Only `validate_future_only` runs (inside encode). |

## Zero-shot task translation

- **Query language of the model:** per task-head code, a piecewise-exponential first-occurrence
  distribution from the prediction time over MOTOR's time bins. A query is a composition of these
  (or/and under independence) over a fixed horizon, until a bounding event, or to record end. Codes
  outside the task head are decoded as aces-to-motor's "marginal" (a uniformly drawn task-head code).
- **Task -> inference target (`infer`, encode half):**
  1. `TaskSpec` (criteria plus predicates) and the label-blind index (`read_index`, then the cohort's
     split map) go to aces-to-motor `encode` in the translator environment.
  2. aces-to-motor applies aces-relaxations' `restrict_to_vocabulary`, `normalize`, `label_only` and
     `last_link_target`, and raises on non-future-only tasks.
  3. The driver additionally records which plain predicates the normalized task references, by role
     (label, bound, criteria), and which carry value bounds. That is what makes the ledger accurate (below).
- **Raw outputs and decoding:** the hazards runner reads MOTOR's pre-training head at the last event
  at or before each key, and writes `rates = 2**logit` for the query's codes (plus the marginal grid
  when needed) as `hazards.npz`. `predict` checks the semantics digest, runs aces-to-motor decode, and
  checks coverage with `check_decoded`.
- **Relaxations per evaluated task:** see the next section. `exact: true` holds for the synthetic
  single-code tasks.
- **Tasks rejected as not posable:**
  - MEDS-DEV `mortality/in_icu/first_24h` is rejected by `validate_future_only`, at the pinned
    `8639ddd` and equally on aces-relaxations `main` (measured). Its `gap` window is rooted at the
    trigger rather than at the prediction time (`input.end`), so the prediction node is not an
    ancestor of the label window.
  - All 7 MEDS-DEV `abnormal_lab/*/first_24h` tasks are future-only and posable (measured with
    MIMIC-IV predicates).

### Relaxation ledgers

Synthetic tasks (fixture `tests/fixtures.py`, the trained task head):

| Task | decoded_quantity | exact |
|---|---|---|
| `signal` (SIGNAL//POS within 30 d of the anchor) | `P(leaf(SIGNAL//POS) within 30.0 days of the prediction time)` | true |
| `noise` (NOISE//EVENT within 30 d) | `P(leaf(NOISE//EVENT) within 30.0 days of the prediction time)` | true |

MEDS-DEV `abnormal_lab/blood_chemistry/hyponatremia/first_24h` with MIMIC-IV predicates. This is an
encode-only measurement against an *assumed* task head containing `LAB//220645//mEq/L` and
`LAB//RESULT//50983//mEq/L` but not `LAB//RESULT//52623//mEq/L`; the real head is only known after
pre-training on MIMIC:

```
decoded_quantity: P(or(leaf(LAB//220645//mEq/L, LAB//RESULT//50983//mEq/L), marginal) within 1.0 days of the prediction time)
exact: false
steps: normalize (exact) · restrict_to_vocabulary (unknown) · drop_value_constraints_label (weakening:
  "< 135 mEq/L" becomes "any sodium") · out_of_vocabulary_predicate x2 (unknown) · label_only (unknown:
  dropped "sodium measured in target") · independent_label_leaves (unknown)
```

The value-bound weakening is the important one. aces-relaxations' `restrict_to_vocabulary` drops
`value_min`/`value_max` by default (its docstring calls it a weakening), and aces-to-motor does not
note it. Without the driver's check, the ledger would have called the restriction exact. **Every
`abnormal_lab` task therefore decodes "any measurement of the lab", not "an abnormal one"**, unless
the MOTOR vocabulary carries quantized value codes (`restrict_to_vocabulary(quantized_values=True)`),
which a FEMR task head does not.

## Two environments

aces-to-motor requires `meds~=0.4.1` (via ACES 0.7.3, with numpy 2). FEMR and `meds_reader` 0.1.16
both pin `meds==0.3.3`, and FEMR's `nptyping` does not import under numpy 2 (measured: a single
resolution is unsatisfiable). Overriding either side would run a library against a MEDS version it was
never tested on. So:

- **The model environment** (`pyproject.toml`) is meds-model-motor's exact stack. It adds only `uv`
  and caps pyarrow below 25: pyarrow 25+ refuses to import under numpy < 2 without declaring the
  requirement (measured).
- **The translator environment** is built from `src/motor_plus/translator_env/requirements.lock`
  (complete, installed `--no-deps`) plus the vendored aces-relaxations wheel. It is provisioned by
  `motor_plus.translator` with `uv` into `~/.cache/motor_plus/translator-<digest>` (or
  `$MOTOR_PLUS_TRANSLATOR_ENV`), once, under a file lock.
- The two environments exchange only files (`index.parquet`, `query.json`, `hazards.npz`, the decoded
  parquet). This is the split aces-to-motor prescribes.
- **aces-relaxations pin:** aces-to-motor's `uv.lock` pins `8639ddd`. aces-relaxations `main` was
  rewritten (PR #18 "Trim main...") and no longer exports `restrict_to_vocabulary`, `label_only` or
  `vocabulary_matches`, which aces-to-motor imports. `8639ddd` is reachable only through
  `refs/pull/10/head`, which uv cannot fetch, so a wheel built from it is vendored. The translator
  environment digest is recorded in every task-conditioned manifest.

## Inputs and predicates

- **MEDS assumptions:** as in meds-model-motor: a birth event per subject, split-sharded MEDS, and
  `metadata/subject_splits.parquet`. The index comes from upstream (SPEC 2.2) and is read without its
  label column.
- **Required predicate names:** none fixed. The task's own predicates are used, bound to the dataset
  predicates file when the criteria leave them as `???` (`TaskExtractorConfig.load(criteria, predicates)`).
- **Predicate interpretation:** each plain predicate is restricted to the task-head codes it matches.
  Unmatched predicates become marginal, and value bounds are dropped (recorded). `preprocess_data`
  also records predicate coverage against the vocabulary, as in meds-model-motor.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| preprocess_data | `motor/meds-reader-cohort/v1` | n/a | MEDS dir, predicates digest, FEMR identity, cohort fingerprint |
| pretrain | `motor/femr-motor-checkpoint/v1` (+ `metadata.json`) | patients type and format family | cohort fingerprint, settings |
| infer | `motor_plus/aces-to-motor-bundle/v1` | patients and pretrained families; cohort fingerprint; `metadata.json` present; window parity with pretraining | `inputs.task` provenance, `semantics_digest`, translator identity (lock digest, aces-to-motor and aces-relaxations revisions) |
| predict | `motor_plus/meds-evaluation-predictions/v1` | inference family; **semantics digest equals this task's**; every requested key is in the bundle | task provenance, translator identity; copies `relaxations.yaml` |

## Scientific deviations

1. **The pre-training head is read zero-shot, not adapted.** That is the point of MOTOR+. The
   paper's zero-shot use reads the same head.
2. **Unscorable keys** (subject absent from the database, or no event at or before the prediction
   time) get the **population-mean hazard over scored rows**, a label-free fallback taken from the
   model. meds-model-motor used the train-split prevalence instead, which needs labels. The count is
   in the inference manifest (`hazards.fallback_rows`).
3. **Ground truth in the predictions file.** MEDS-evaluation's schema requires `boolean_value`, so
   `predict` attaches it by key *after* the probabilities are final. That is the only read of a label
   column in the zero-shot path. Infer and decode read keys only.
4. All of aces-to-motor's relaxations apply (ledger above), plus the value-bound weakening it does not
   note.

## Verification

### Primary behavior

- **Signal and expected behavior:**
  - `SIGNAL//POS` recurs every 2-6 days through the whole timeline of half the subjects, so its
    occurrence in the 30 days after the anchor is predictable from the past. The zero-shot readout
    must rank it.
  - `NOISE//EVENT` has a common per-day rate (memoryless), so its future is independent of its past.
    The same backbone must not rank it.
- **How the signal enters the model:** both codes are asserted to be in the pretrain artifact's
  `metadata.json` vocabulary (the task head), and both ledgers are `exact: true`.
- **Example generator:** `tests/fixtures.build_zero_shot_dataset`, adapted from meds-model-motor's
  MOTOR-compatible fixture. Signal and noise days are disjoint, so the noise rate is identical in both
  groups.
- **Positive-control result:** AUROC **1.00** on 160 held-out subjects (CPU, ~3 min).
- **Negative-control result:**
  - With no labels, a shuffled-label control does not apply. Its zero-shot analogue is the
    unpredictable `noise` task on the same backbone: AUROC **0.594** in the 80-subject exploratory run,
    with the test asserting |AUROC − 0.5| ≤ 0.2 at 160 held-out.
  - An earlier fixture with a noise code present in every subject was rejected as a control: FEMR
    dropped the code from the vocabulary and the task decoded as marginal.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` (here: `.venv/bin/python -m pytest -rs`) | **16 passed, 2 skipped**, 186 s. Both skips are the opt-in tiers (`meds_dev`, `real_data` not selected); zero `model_stub` skips | e2e keys equal the requested held-out index; primary behavior as above |
| MEDS-DEV | `MOTOR_WHEELHOUSE=<wheelhouse> uv run pytest -m meds_dev -rs` | **1 passed, 17 deselected**, 27 s (warm caches) | `meds-dev-model mode=full dataset_type=full task_criteria_path=...` ran all four commands in MEDS-DEV's isolated venv at PR #330 head `19a8aa3`; predictions validated and keys compared |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run: needs human approval, and is **blocked**: the required task `mortality/in_icu/first_24h` is not future-only (see above) | n/a |
| Full target dataset (name/revision: not selected) | not run | n/a | n/a |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | Pending: needs a decision on the demo task (mortality is not posable zero-shot; proposed: `abnormal_lab/blood_chemistry/hyponatremia/first_24h`, with its value-bound weakening) | not yet requested |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | Pending (after demo) | not yet requested |

## Resource measurements

Behavior-scale fixture (200 train subjects; hidden 64, 2 layers, 10 epochs), CPU, NVIDIA GB10 host
(aarch64, 20 cores), from the artifacts' own manifests:

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| preprocess_data | 3.7 | 556,123,136 | 568,356,864 | null (CPU) |
| pretrain | 161.9 | 897,712,128 | 2,421,309,440 | null (CPU) |
| infer (encode in translator env + hazards) | 1.1 | 690,087,936 | 706,584,576 | null (CPU) |
| predict (decode in translator env) | 0.7 | 694,257,664 | 710,619,136 | null (CPU) |

The translator environment's first build takes ~2 s with a warm uv cache (measured), and is reused after.

## Environment and provenance

- Model commit and dirty state: recorded per artifact in `manifest.yaml` (`code.git_commit`,
  `code.dirty`). This report is committed on `main` of florian6973/meds-model-motor-plus.
- Dataset/task identifiers: the synthetic fixture only (`motor_plus_signal`; tasks `signal`, `noise`).
- Dataset, task, and predicate revisions: MEDS-DEV PR #330 head `19a8aa3` for the gate; MIMIC-IV
  predicates read for the encode-only hyponatremia ledger.
- Full-data task-selection repository commit: not applicable yet (no full-data run).
- Shared task-bundle identifier/path: not applicable yet.
- Task-bundle `tasks.yaml` SHA-256: not applicable yet.
- Cluster checkout commit and job IDs: none (no cluster run).
- Structured-result branch/PR: none yet.
- Dependency/platform/hardware summary: Python 3.12.13, torch 2.10.0+cpu, femr `a67aad8`, meds 0.3.3,
  meds_reader 0.1.16, pyarrow 24.0.0. aarch64 wheels for `meds_reader`, `torch_hawk` and `xformers`
  come from a local wheelhouse (meds-model-motor `docs/FULL_RUN.md` section 3). The xformers wheel is
  a CPU build, so CUDA was not exercised. Translator: meds 0.4.1, es-aces 0.7.3, numpy 2.5.4,
  aces-to-motor `0df3ccb`, aces-relaxations `8639ddd`.

## Known limitations

- **No zero-shot answer to MEDS-DEV mortality tasks shaped like `in_icu/first_24h`** until the task is
  re-rooted or aces-relaxations accepts trigger-rooted gap windows.
- **Value-thresholded labels (all `abnormal_lab` tasks) decode as "any measurement"**: a recorded
  weakening, inherent to a code-only task head.
- **Dropped criteria (`label_only`)**: exclusions such as "no discharge in the gap" are ignored. A
  criterion sharing codes with the label makes the decode wrong for every data distribution
  (aces-to-motor `docs/relaxation_examples.md`).
- **The translator environment needs network access** to GitHub (private aces-to-motor) on first
  build, and the aces-relaxations commit survives only as a vendored wheel.
- **GPU path not exercised** on this host (CPU xformers build). The full run would use the x86_64
  cluster with published wheels, as meds-model-motor does.
- **One task per `infer`**: aces-to-motor's multi-task bundle (one inference pass for many tasks) is
  not used.
