# Implementation report: MOTOR+

MOTOR+ is MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only
ACES task from its *pre-training* time-to-event head, through aces-to-motor's reduction, with no
task-specific training. The backbone is gkondas/femr_runner's MOTOR: same scripts, same configuration.

Status: **pre-demo**. The local and MEDS-DEV gates pass. The MIMIC-IV demo and the full-data run need
human approval and have not been run.

## Source

- Paper/repository: https://github.com/gkondas/femr_runner, https://github.com/McDermottHealthAI/aces-to-motor, https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
- Exact revision/version:
  - gkondas/femr_runner @ `0890ff2`: `scripts/meds_reader_convert.sh`, `scripts/flat_ont.py`,
    `scripts/train.py`, `scripts/eval.py`, `conf/eval.yaml`, and `uv.lock` (the model environment's pins).
  - femr 0.2.4 (PyPI), as in femr_runner's `uv.lock`.
  - McDermottHealthAI/aces-to-motor @ `0df3ccbd353a8e9e87b7a138fa066510a9c0b794` (encode/decode).
  - McDermottHealthAI/aces-relaxations @ `8639dddfc1982465d70106e4daf6a65efa687cd0` (aces-to-motor's
    tested revision; vendored wheel, see "Two environments").
  - Template: florian6973/MEDS_model_template branch `zero-shot-task-interface` (PR #29). Rendered at
    an earlier commit; profile-dependent template files were re-synced from `a9b58dd`.

## Model profile choice

- Selected model profile: `zero_shot_direct`
- Justification: MOTOR answers a query derived from the task directly: per-code first-occurrence
  hazards from the prediction time. It generates no futures, so there is nothing task-independent to
  materialize between pre-training and the answer. `zero_shot_materialized` is for models that
  generate trajectories and evaluate the task on them. `predict` therefore runs the whole
  task-conditioned path: aces-to-motor encode, then femr_runner `eval.py` scoring, then aces-to-motor
  decode. The query bundle and `relaxations.yaml` are published inside the predictions artifact.

## Source-element ledger

Every femr_runner element, in file order. "Ported" means the same calls with the same arguments; the
only systematic change is that femr_runner's hardcoded cluster paths (`/users/gbk2114/...`,
`motor_model/`, `tmp_trainer/<run>`) are command arguments or artifact directories here.

| femr_runner element | Status | Implementation evidence | Justification/deviation |
|---|---|---|---|
| `scripts/meds_reader_convert.sh`: `meds_reader_convert SRC DST --num_threads 16` | ported | `femr_runner.convert_meds_to_reader`, `PreprocessConfig.convert_num_threads=16` | `SRC` is `external_meds_dir`; `DST` is the patients artifact's `db/`. The SLURM header is replaced by the repository's own SLURM interface. |
| `scripts/flat_ont.py`: empty `femr.ontology.Ontology` built via `__new__` | ported | `femr_runner.build_flat_ontology` | Written into the patients artifact instead of `ont/ontology_flat.pkl`. |
| `train.py`: import-time `MOTORTask.needs_exact = lambda self: True` | ported | top of `femr_runner.py`; `assert motor_task.needs_exact()` in `Pretrain._train` | Applied on import of `motor_plus.femr_runner`, before any `SubjectDatabase` is opened. |
| `train.py`: `setup_multiprocessing` (meds_reader fork context) | ported | `femr_runner.setup_multiprocessing` | Called before database work in `pretrain` and `predict`. |
| `train.py`: `load_data` (`SubjectDatabase(num_threads=16)`, split ids intersected with the db) | ported | `femr_runner.open_database`, `split_subject_ids`, `PretrainConfig.db_num_threads=16` | Splits come from the MEDS dataset's `metadata/subject_splits.parquet`, copied into the patients artifact, instead of `motor_model/subject_splits.parquet`. Same `train`/`tuning` strings. |
| `train.py`: `get_tokenizer` (`HierarchicalTokenizer.train`, vocab 12000, min_fraction 1e-30, TRAIN only) | ported | `femr_runner.train_tokenizer`; `pretrain.vocab_size`, `pretrain.tokenizer_min_fraction` | Saved to the pretrained artifact's `motor_model/` (femr_runner's layout). |
| `train.py`: `get_motor_task` (8192 tasks, 8 bins, final layer 512, min_fraction 1e-4, TRAIN only) | ported | `femr_runner.fit_motor_task`; `pretrain.num_tasks/num_bins/final_layer_size/task_min_fraction` | Saved as `motor_model/motor_task.pkl`. |
| `train.py`: `get_batches` (16384 tokens, 64 subjects -> 256-event window, num_proc 16) | ported | `femr_runner.build_batches`; `pretrain.tokens_per_batch/min_subjects_per_batch/num_proc` | femr 0.2.4 hands `num_proc // 4` to `datasets`, so `num_proc < 4` becomes `Pool(0)`. Tests keep `num_proc=4` rather than changing the femr version. |
| `train.py`: stage caching (`motor_model/*` and batches reused if present) | adapted | Trainer state in `<output>.trainer/` is reused for resume | Contract artifacts are published atomically, so per-stage caching inside an artifact is replaced by Trainer checkpoint resume (femr_runner's `resume_from_checkpoint` logic). Batches are rebuilt per run. |
| `train.py`: `build_model` (8 layers, hidden 768, intermediate 1536, 12 heads, attention width 256, swiglu, hierarchical, normed ages, no bias; hawk on even layers) | ported | `femr_runner.build_model` | Identical config; FEMR itself places torch_hawk on even layers. |
| `train.py`: `train_model` (HF Trainer: lr 1e-4, wd 0.1, 2 epochs, eval/save 5000, `save_total_limit=1`, keep best on eval_loss, logging 100, `dataloader_num_workers=8`, EarlyStopping patience 3, fp32, default AdamW incl. beta2 0.999, no warmup, resume from checkpoint) | ported, two changes | `femr_runner.train_model` | (1) `report_to=[]`: wandb is omitted (no experiment-tracking dependency); its run name, which femr_runner uses as the output dir, is replaced by `<output>.trainer/`. (2) `use_cpu` when `pretrain.device=cpu`, an added switch for the CPU gates. The default `auto` leaves device choice to the Trainer, as femr_runner does. |
| `train.py`: `model.save_pretrained(out_dir)` (best weights) | ported | the pretrained artifact's `model/` | Same `save_pretrained` directory. |
| `eval.py`: `load_model_and_tokenizer` (`low_cpu_mem_usage=False`) | ported | `femr_runner.load_model`, `load_tokenizer` | Tokenizer and `motor_task.pkl` come from `motor_model/` ("motor_task.pkl lives alongside the tokenizer"). |
| `eval.py`: `build_processor` (one `LabeledSubjectTask` label per unique key, placeholder `boolean_value`) | ported | `femr_runner.build_label_processor` | |
| `eval.py`: `run_inference` (16384 / 64 window, `DataLoader(num_workers=num_proc)`, per-subject uint8 segment ids, bf16 autocast on CUDA, `head_logits`, keep selected head columns) | ported | `femr_runner.run_inference` | Selected columns are the query's codes, or every head column when the query needs aces-to-motor's marginal. |
| `eval.py`: `head_logits` | ported | `femr_runner.head_logits` | |
| `eval.py`: `match_logits_to_rows` (last representation at or before the prediction time) | ported | `femr_runner.match_logits_to_rows` | Same tie behaviour (lexsort by subject, then time). |
| `eval.py`: `p_within` (piecewise-exponential `1 - exp(-sum 2**logit * dt)`) | ported as a test oracle | `tests/test_hazards.py::femr_runner_p_within` | Probabilities come from aces-to-motor's decode; the test proves its output equals `p_within` (float32 precision) for a single-code fixed-horizon task. |
| `eval.py`: device fallback (configured device if CUDA is available, else CPU) | ported | `commands._resolve_device`, `predict.device=cuda` | |
| `eval.py`: `load_eval_codes`, `load_eval_df`, `score_probs`, `compute_auroc_table`, and `conf/task_heads.yaml` | omitted | n/a | femr_runner's own per-(code, horizon) evaluation harness. Here the task arrives as ACES, codes resolve through aces-to-motor, and evaluation belongs to MEDS-DEV / meds-evaluation. |
| `uv.lock` versions (femr 0.2.4, meds 0.3.3, meds_reader 0.1.16, torch 2.10.0, torch-hawk 0.0.8, transformers 4.50.3, xformers 0.0.35, datasets 5.0.0, accelerate 1.14.0, numpy 1.26.4, pyarrow 24.0.0, polars 1.42.0, ...) | ported (pinned) | `pyproject.toml` | Omitted: wandb, hydra-core (femr_runner's CLI layer), ruff. Added: `uv` (provisions the translator). |
| Adoption of a femr_runner-trained checkpoint (`motor_model/` + `tmp_trainer/<run>[/checkpoint-*]`) | implemented | `pretrain.adopt_motor_model_dir`, `pretrain.adopt_checkpoint_dir`; `tests/test_adopt_femr_runner.py` | Checks that the tokenizer and task load, the checkpoint's vocab size matches the tokenizer, and the weights load with the task config. femr_runner's split fit is recorded as unverifiable (SPEC 2.1). |

| aces-to-motor element | Status | Evidence | Note |
|---|---|---|---|
| encode (vocabulary restriction, normalize, label_only, last_link_target) | ported (called) | `translator_env/driver.py::encode` | Runs in the translator environment. |
| hazards contract (`hazards.npz`) and marginal CDF | implemented (new) | `hazards.compute`, `write_bundle`, `mean_cdf`; `tests/test_hazards.py` | aces-to-motor leaves inference to the model's environment. |
| decode | ported (called) | `translator_env/driver.py::decode` | Unchanged `DecodeOptions`. |
| `relaxation_report.md` | kept and mapped | `bundle/relaxation_report.md` plus `relaxations.yaml` (`ledger.build`) | |
| multi-task bundles | omitted | n/a | One task per `predict`. |
| aces-relaxations `degeneracies` | omitted | n/a | Not present at the pinned `8639ddd`. |

## Zero-shot task translation

- **Query language of the model:** per task-head code, a piecewise-exponential first-occurrence
  distribution from the prediction time over MOTOR's time bins. Queries compose these (or/and under
  independence) over a fixed horizon, until a bounding event, or to record end. Codes outside the head
  are decoded as aces-to-motor's "marginal".
- **Encode:** `TaskSpec` (criteria plus predicates) and the label-blind index (`read_index`, then the
  cohort's split map) go to aces-to-motor `encode`. The driver also records which plain predicates the
  normalized task references, by role (label, bound, criteria), and which carry value bounds. Cohort-only
  predicates such as the trigger are not counted as relaxations.
- **Scoring and decode:** femr_runner `eval.py` scoring produces `hazards.npz` (`rates = 2**logit`
  per second); aces-to-motor decode produces the probabilities, and `check_decoded` checks coverage.
- **Tasks rejected as not posable:** MEDS-DEV `mortality/in_icu/first_24h` fails `validate_future_only`
  at `8639ddd`, and equally on aces-relaxations `main` (measured). Its `gap` window is rooted at the
  trigger, not at the prediction time. All 7 MEDS-DEV `abnormal_lab/*/first_24h` tasks are posable.

### Relaxation ledgers

| Task | decoded_quantity | exact |
|---|---|---|
| fixture `signal` | `P(leaf(SIGNAL//POS) within 30.0 days of the prediction time)` | true |
| fixture `noise` | `P(leaf(NOISE//EVENT) within 30.0 days of the prediction time)` | true |
| MEDS-DEV `abnormal_lab/blood_chemistry/hyponatremia/first_24h` (MIMIC-IV predicates; encode-only, against an assumed head with 2 of the 3 sodium codes) | `P(or(leaf(LAB//220645//mEq/L, LAB//RESULT//50983//mEq/L), marginal) within 1.0 days ...)` | false: normalize (exact), restrict_to_vocabulary (unknown), **drop_value_constraints_label (weakening: "< 135" becomes "any sodium")**, out_of_vocabulary_predicate x2, label_only, independent_label_leaves |

aces-relaxations' `restrict_to_vocabulary` drops value bounds by default (it documents this as a
weakening), and aces-to-motor does not note it. A FEMR task head has no value-binned codes, so **every
`abnormal_lab` task decodes as "any measurement" rather than "an abnormal one"**. The ledger records this.

## Two environments

aces-to-motor needs `meds~=0.4.1` (ACES 0.7.3, numpy 2). femr 0.2.4 and meds_reader 0.1.16 pin
`meds==0.3.3`, and femr's `nptyping` does not import under numpy 2, so a single resolution is
unsatisfiable (measured).
- **Model environment:** femr_runner's `uv.lock` pins, locked in this repository's `uv.lock` for Linux
  (x86_64 and aarch64) and Python 3.12.
- **Translator environment:** `src/motor_plus/translator_env/requirements.lock` (complete, installed
  `--no-deps`) plus the aces-to-motor (`0df3ccb`) and aces-relaxations (`8639ddd`) wheels vendored next
  to it. Both McDermottHealthAI repositories are private, so nothing is fetched from them at install
  time; `PROVENANCE.md` records the commits, build commands and MIT licenses. `motor_plus.translator` provisions it with uv
  into `~/.cache/motor_plus/translator-<digest>` (or `$MOTOR_PLUS_TRANSLATOR_ENV`), once, under a file
  lock. The two environments exchange only files.
- **aces-relaxations pin:** aces-relaxations `main` was rewritten (PR #18) and no longer exports
  `restrict_to_vocabulary`, `label_only` or `vocabulary_matches`, which aces-to-motor imports. `8639ddd`
  is reachable only via `refs/pull/10/head`, which uv cannot fetch, hence the vendored wheel.

## Inputs and predicates

- **MEDS assumptions:** split-sharded MEDS with `metadata/subject_splits.parquet`, and a birth event per
  subject (FEMR requires it). The index is built upstream (SPEC 2.2) and read without labels.
- **Required predicate names:** none fixed. The task's predicates bind to the dataset predicates file
  when the criteria leave them as `???`.
- **Predicate interpretation:** each plain predicate is restricted to the task-head codes it matches;
  unmatched ones become marginal; value bounds are dropped and recorded.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| preprocess_data | `motor_plus/meds-reader-db/v1` (`db/`, `ontology_flat.pkl`, `subject_splits.parquet`) | requires `metadata/subject_splits.parquet` | MEDS dir, predicates digest, settings |
| pretrain | `motor_plus/femr-runner-checkpoint/v1` (`motor_model/`, `model/`, `metadata.json`, `pretrained.json`) | patients type and format family | settings, plus deviations from femr_runner's values (`settings_differing_from_femr_runner`); adoption provenance |
| predict | `motor_plus/meds-evaluation-predictions/v1` (`predictions.parquet`, `relaxations.yaml`, `bundle/`, `predict.json`) | patients and pretrained families; scoring window == training window | task provenance and semantics digest, translator identity (lock digest, aces-to-motor and aces-relaxations revisions) |

The bundle's index is stored as `bundle/index.arrow` rather than aces-to-motor's `index.parquet`. The
template's key-coverage check reads every `*.parquet` with key columns under the predictions artifact,
and would count it twice.

## Scientific deviations

1. **The pre-training head is read zero-shot**, never adapted.
2. **Unscorable keys** (subject absent from the database, or no event at or before the prediction
   time) get the population-mean hazard over scored keys, a label-free fallback taken from the model.
   femr_runner's `score_probs` drops such rows, which SPEC 5 does not allow. The count is in
   `predict.json` (`hazards.fallback_rows`).
3. **Ground truth in the predictions file.** MEDS-evaluation requires `boolean_value`, so `predict`
   attaches it by key after the probabilities are final. That is the only read of a label column.
4. All of aces-to-motor's relaxations, plus the value-bound weakening it does not note (ledger above).
5. Two femr_runner changes in training: wandb reporting is omitted, and a `use_cpu` switch is added.
   Trainer resume replaces in-artifact stage caching (source ledger).

## Verification

### Primary behavior

- **Signal and expected behavior:**
  - `SIGNAL//POS` recurs every 2-6 days through the whole timeline of half the subjects, so its
    occurrence in the next 30 days is predictable from the past. Zero-shot MOTOR must rank it.
  - `NOISE//EVENT` has a common per-day rate (memoryless), so its future is independent of its past.
    The same backbone must not rank it.
- **How the signal enters the model:** both codes are asserted to be in the pretrain artifact's
  `metadata.json` (the task head), and both ledgers are `exact: true`.
- **Example generator:** `tests/fixtures.build_zero_shot_dataset`. Signal and noise days are disjoint,
  so the noise rate is identical in both groups.
- **Positive-control result:** AUROC **1.00** (femr_runner's training path, with test-size overrides
  of 200 train subjects, hidden 64, lr 1e-3, 10 epochs; 80 held-out in the measured run, 160 in the
  test).
- **Negative-control result:** with no labels, there is nothing to shuffle; the zero-shot analogue is
  the unpredictable `noise` task on the same backbone. AUROC **0.57** in the measured run; the test
  asserts |AUROC − 0.5| ≤ 0.2.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` (here: `.venv/bin/python -m pytest -rs`) | **17 passed, 2 skipped**, 353 s. Both skips are the opt-in `meds_dev`/`real_data` tiers; zero `model_stub` skips | e2e keys equal the requested held-out index; femr_runner-checkpoint adoption; hazards equal to `p_within` |
| CI (GitHub `ubuntu-latest`, x86_64, CPU, no secrets) | `uv sync --locked --extra test && uv run pytest -rs` | **17 passed, 2 skipped** (the opt-in tiers), 250 s; https://github.com/florian6973/meds-model-motor-plus/actions/runs/39303670644 on `d400dce` | Same suite as Local, including the CPU e2e chain and primary behavior; translator built from the vendored wheels plus PyPI |
| MEDS-DEV | `MOTOR_WHEELHOUSE=<wheelhouse> uv run pytest -m meds_dev -rs` | **1 passed, 18 deselected**, 54 s | `meds-dev-model mode=full dataset_type=full task_criteria_path=...` at MEDS-DEV PR #330 head `19a8aa3`; predictions validated and keys compared |
| MIMIC-IV demo | `uv run pytest -m real_data -rs` | not run: needs human approval, and is **blocked**: `mortality/in_icu/first_24h` is not future-only | n/a |
| Full target dataset (name/revision: not selected) | not run | n/a | n/a |

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | Pending: needs a decision on the demo task (mortality is not posable zero-shot; proposed: `abnormal_lab/blood_chemistry/hyponatremia/first_24h`, with its recorded weakening) | not yet requested |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | Pending (after demo) | not yet requested |

## Resource measurements

Behavior-scale fixture (200 train subjects; hidden 64, 2 layers, 10 epochs; all other values as in
`tests/fixtures.tiny_settings`), CPU, NVIDIA GB10 host (aarch64, 20 cores), from the artifacts' own
manifests:

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| preprocess_data | 0.3 | 538,902,528 | 554,799,104 | null (CPU) |
| pretrain | 298.4 | 670,883,840 | 674,062,336 | null (CPU) |
| predict (encode + eval.py scoring + decode) | 1.2 | 776,641,536 | 4,239,454,208 | null (CPU) |

`predict`'s RSS counts the 4 forked DataLoader workers (`num_workers=num_proc`, as `eval.py` does)
once each, which is why PSS is the comparison value.

## Environment and provenance

- Model commit and dirty state: recorded per artifact (`code.git_commit`, `code.dirty`). This report is
  committed on `main` of florian6973/meds-model-motor-plus.
- Dataset/task identifiers: the synthetic fixture only (`motor_plus_signal`; tasks `signal`, `noise`).
- Dataset, task, and predicate revisions: MEDS-DEV PR #330 head `19a8aa3` for the gate; MIMIC-IV
  predicates read for the encode-only hyponatremia ledger.
- Full-data task-selection repository commit: not applicable yet.
- Shared task-bundle identifier/path: not applicable yet.
- Task-bundle `tasks.yaml` SHA-256: not applicable yet.
- Cluster checkout commit and job IDs: none.
- Structured-result branch/PR: none yet.
- Dependency/platform/hardware summary:
  - Model environment: Python 3.12.13, femr 0.2.4, meds 0.3.3, meds_reader 0.1.16, torch 2.10.0+cpu,
    transformers 4.50.3, datasets 5.0.0, numpy 1.26.4, pyarrow 24.0.0.
  - aarch64 wheels for meds_reader, torch_hawk and xformers come from a locally built wheelhouse. The
    xformers wheel is a CPU build, so CUDA was not exercised.
  - Translator environment: meds 0.4.1, es-aces 0.7.3, numpy 2.5.4, aces-to-motor `0df3ccb`,
    aces-relaxations `8639ddd`.

## Known limitations

- **No zero-shot answer to MEDS-DEV tasks shaped like `mortality/in_icu/first_24h`** (gap rooted at
  the trigger) until the task is re-rooted or aces-relaxations accepts it.
- **Value-thresholded labels decode as "any measurement"**, a recorded weakening inherent to a
  code-only task head.
- **`label_only` drops every criterion branch.** A criterion sharing codes with the label makes the
  decode wrong for every data distribution.
- **femr 0.2.4 needs `num_proc >= 4`** in `convert_dataset` (`num_proc // 4`).
- **The two McDermottHealthAI packages exist here only as vendored wheels** (private repositories;
  aces-relaxations `8639ddd` is no longer on any branch). Updating either means rebuilding its wheel
  (`translator_env/PROVENANCE.md`).
- **GPU path not exercised** on this host.
