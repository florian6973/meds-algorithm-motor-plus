# Implementation report: MOTOR+

MOTOR+ is MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only
ACES task from its *pre-training* time-to-event head, through aces-to-motor's reduction, with no
task-specific training. The backbone is gkondas/femr_runner's MOTOR: same scripts, same configuration.

Status: the local, CI and MEDS-DEV gates pass. The MIMIC-IV demo gate was approved and run, and did
**not complete**: it stalls in femr's batch building on this CPU-only host (see "MIMIC-IV demo"). The
full-data run has not been started.

## Source

- Paper/repository: https://github.com/gkondas/femr_runner, https://github.com/McDermottHealthAI/aces-to-motor, https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
- Exact revision/version:
  - gkondas/femr_runner @ `0890ff2`: `scripts/meds_reader_convert.sh`, `scripts/flat_ont.py`,
    `scripts/train.py`, `scripts/eval.py`, `conf/eval.yaml`, and `uv.lock` (the model environment's pins).
  - femr 0.2.4 (PyPI), as in femr_runner's `uv.lock`.
  - aces-to-motor: **an in-repo, maintained fork** in `src/motor_plus/aces_to_motor/` (MIT), based on
    McDermottHealthAI/aces-to-motor @ `0df3ccbd353a8e9e87b7a138fa066510a9c0b794`. It does not track
    upstream; `src/motor_plus/aces_to_motor/PROVENANCE.md` lists the local changes.
  - McDermottHealthAI/aces-relaxations @ `adf435787169047c6e0de662461b4c0d9932608e` (main; vendored
    wheel, byte-identical to meds-model-everyquery's, so both translators share one normal form).
  - Template: florian6973/MEDS_model_template branch `zero-shot-task-interface` (PR #29), updated with
    `copier update --trust --vcs-ref zero-shot-task-interface` to `d349471`. Adopted from it: predictions
    under `{output_dir}/predictions` with ground truth joined through `attach_ground_truth`,
    `config_digest`, `E2EResult.predict_arguments`, split canaries (`tests.signal.add_split_canaries`)
    checked absent from `fitted_codes(artifacts)` (tokenizer vocabulary, MOTOR task codes, metadata
    vocabulary), the label-stripped predict rerun, meds-evaluation==0.0.3, and the slurm
    `STAGES`/`SHARED_DIR`/`TASK_PREDICATES_FILE` config. Model-owned files (`commands.py`, `model.yaml`
    env suffixes, this report) kept their customizations.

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

aces-to-motor is a maintained in-repo fork (`src/motor_plus/aces_to_motor/`), not a dependency: the
upstream repository is private, forking it is disabled, and the user has pull access only. Its local
changes since `0df3ccb`: (1) it runs on aces-relaxations main @ `adf4357`, with `vocabulary.py`
(`restrict_to_vocabulary`, `vocabulary_matches`, `matching_codes`, `quantized_value_codes`,
`MARGINAL_CODE`) and `label_only` moved in unchanged from `8639ddd`, which main dropped; (2) a
prediction-time rebase pre-pass (`rebase.py`, ported from EveryQuery's translator); (3) no direct `meds`
import. Its upstream tests and doctests (plus the new rebase/vocabulary tests) are in
`tests/aces_to_motor/` and run in the translator environment: **50 passed**.

| aces-to-motor element | Status | Evidence | Note |
|---|---|---|---|
| prediction-time rebase (`rebase.load_task_config`) | added | `tests/aces_to_motor/test_rebase.py` (ACES gives the rebased task the same rows and labels on a synthetic ICU cohort) | Label-preserving; recorded first in the ledger. Makes `mortality/in_icu/first_24h` posable. Should move to aces-relaxations (shared with EveryQuery). |
| encode (vocabulary restriction, normalize, label_only, last_link_target) | ported (called) | `translator_env/driver.py::encode` | Runs in the translator environment. |
| hazards contract (`hazards.npz`) and marginal CDF | implemented (new) | `hazards.compute`, `write_bundle`, `mean_cdf`; `tests/test_hazards.py` | aces-to-motor leaves inference to the model's environment. |
| decode | ported (called) | `translator_env/driver.py::decode` | Unchanged `DecodeOptions`. |
| `relaxation_report.md` | kept and mapped | `bundle/relaxation_report.md` plus `relaxations.yaml` (`ledger.build`) | |
| multi-task bundles | omitted | n/a | One task per `predict`. |
| aces-relaxations `degeneracies` | omitted | n/a | Available on main @ `adf4357` but not yet called by encode. |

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
- **Posability:** MEDS-DEV `mortality/in_icu/first_24h` roots its `gap` window at the trigger rather
  than at the prediction time, so aces-relaxations rejects it as written (`validate_future_only`, at
  `8639ddd` and on main). The rebase pre-pass re-anchors that window on the prediction time without
  changing any label, after which it is posable. All 7 MEDS-DEV `abnormal_lab/*/first_24h` tasks are
  posable as written.

### Relaxation ledgers

| Task | decoded_quantity | exact |
|---|---|---|
| fixture `signal` | `P(leaf(SIGNAL//POS) within 30.0 days of the prediction time)` | true |
| fixture `noise` | `P(leaf(NOISE//EVENT) within 30.0 days of the prediction time)` | true |
| MEDS-DEV `mortality/in_icu/first_24h` (MIMIC-IV predicates; encoded against the task head prefitted on the demo: 2,238 codes, 8 bins) | `P(leaf(MEDS_DEATH) before the first leaf(ICU_DISCHARGE//<6 care units>, MEDS_DEATH) after the prediction time)` | false: **rebase_on_prediction_time (exact)**, normalize (exact), restrict_to_vocabulary (unknown: regex predicates resolved), label_only x2 (unknown: the gap's no-discharge/no-death criterion and the bound's realizability dropped), tte_stationarity (unknown), unbounded_when_bound_never_occurs (unknown), shared_occurrence_draws (unknown) |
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
  `--no-deps`; aces-to-motor's own dependencies plus pytest), the vendored aces-relaxations wheel
  (private repository), and the in-repo aces-to-motor fork, which `motor_plus.translator` copies into the
  environment's site-packages as `aces_to_motor`. Nothing is fetched from a private repository.
  `motor_plus.translator` provisions it with uv into `~/.cache/motor_plus/translator-<digest>` (or
  `$MOTOR_PLUS_TRANSLATOR_ENV`), once, under a file lock; the digest covers the lock, the wheel, the
  driver and every file of the fork. The two environments exchange only files.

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
| Local | `uv run pytest -rs` (here: `.venv/bin/python -m pytest -rs`) | **18 passed, 2 skipped**, 395 s (after the template update; the separate schema test was folded into the template's e2e). Both skips are the opt-in `meds_dev`/`real_data` tiers; zero `model_stub` skips | e2e keys equal the requested held-out index; femr_runner-checkpoint adoption; hazards equal to `p_within`; the aces-to-motor fork's suite (50 passed) in the translator environment |
| CI (GitHub `ubuntu-latest`, x86_64, CPU, no secrets) | `uv sync --locked --extra test && uv run pytest -rs` | **18 passed, 2 skipped**, 172 s; https://github.com/florian6973/meds-model-motor-plus/actions/runs/39478393535 on `3347942` | Same suite as Local; translator built from the vendored aces-relaxations wheel, the in-repo fork and PyPI |
| MEDS-DEV | `MOTOR_WHEELHOUSE=<wheelhouse> uv run pytest -m meds_dev -rs` | **1 passed, 19 deselected**, 79 s (after the template update) | `meds-dev-model mode=full dataset_type=full task_criteria_path=...` at MEDS-DEV PR #330 head `19a8aa3`; predictions validated and keys compared |
| MIMIC-IV demo | `MEDS_DEMO_DIR=<demo> MEDS_DEV_DIR=<PR #330 checkout> uv run pytest -m real_data -rs` | **0 passed**; CPU and GPU attempts stopped at their timeboxes | Stalls in batch building (femr 0.2.4 itself, see diagnosis); see "MIMIC-IV demo" |
| Full target dataset (name/revision: not selected) | not run | n/a | n/a |

### MIMIC-IV demo

Approved by the user. **It validates execution only, and it did not complete.**

- **Data:** the shared MEDS-DEV MIMIC-IV demo built for this round
  (`/home/fpollet/.claude/jobs/9ec8b24e/tmp/shared/mimic-iv-demo`; MIMIC-IV 3.1:0.1.0, MEDS_transforms
  ETL 0.6.2, MEDS 0.4.1).
- **Task:** MEDS-DEV `mortality/in_icu/first_24h` with MEDS-DEV's MIMIC-IV predicates, from MEDS-DEV
  PR #330 head `19a8aa3`.
- **Cohort** (MEDS-DEV's extraction):

  | Split | Rows | Subjects | Positives |
  |---|---:|---:|---:|
  | train | 60 | 47 | 8 |
  | tuning | 8 | 5 | 1 |
  | held_out | 6 | 4 | 0 |

  The held-out split has no positives, so AUROC is undefined on this demo regardless.
- **Settings** (`tests/fixtures.demo_subset_settings`): femr_runner's tokenizer (12,000), task head
  (8,192 tasks requested, 8 bins, final layer 512) and 256-event window; a small architecture (2 layers,
  hidden 32); pretraining on the first **15 train and 5 tuning subjects** (by id) for 5 steps with one
  evaluation; `num_proc=16`; `predict` on the full held-out split. CPU: this host's torch is
  `2.10.0+cpu`, and its xformers wheel is a CPU build.

Measured timeline of the final attempt (start 11:37:27, timeout 12:22:27):

| Stage | Duration |
|---|---|
| MEDS-DEV label extraction | 7 s |
| `preprocess_data` (meds_reader conversion, flat ontology) | 4.5 s (manifest) |
| tokenizer on 15 train subjects | < 1 s |
| MOTOR prefit (2,238 tasks found) | 0.2 s |
| batch building (`convert_dataset`) | did not finish in 44 min 47 s; no training step reached |

**Bottleneck:** femr 0.2.4's `convert_dataset` (batch building), not training or scoring. On 15
subjects it wrote no `datasets` cache in 45 minutes, while an earlier attempt with all 80 train subjects
at the same `num_proc=16` did build its batches. That rules out data volume and points at a fork/thread
interaction (pytest warned "This process is multi-threaded, use of fork() may lead to deadlocks"; femr
hands `num_proc // 4` to `datasets`, which forks).

Earlier attempts:

| # | Settings | Outcome |
|---|---|---|
| 1 | demo settings merged onto the tiny fixture | failed in 15 s: `np.percentile` on empty samples, because the merge re-imposed `vocab_size=64`, which holds no `code` entry on MIMIC (0 MOTOR tasks). Test-driver bug, fixed. |
| 2 | femr_runner sizes, all 80 train subjects, `num_proc=16`, `eval_steps=5` | timed out at 3 h 53 min at step 75 of 918. Batch building completed; each tuning evaluation took ~410 s on CPU with the 8,192-task head. Peak RSS 21 GB. |
| 3 | as 2, `num_proc=8`, 5% of an epoch | hung in batch building for 3 h 53 min, peak RSS 570 MB |
| 4 | as 2, 5% of an epoch | stopped at the 45-minute timebox, still in batch building |
| 5 | test scale, `num_proc=4` | stopped at its cap, still in batch building (one process at ~107% CPU) |
| 6 | `demo_subset_settings` (above) | timed out at 45 minutes, in batch building |
| 7 | as 6, on the GB10 GPU env (`docs/GPU_DGX.md`) | stopped after 15 minutes with no trainer directory, still in batch building |

Diagnosis. femr_runner's own `scripts/train.py` batching (`get_tokenizer`, `get_motor_task`,
`get_batches`, unmodified except for dropping `import wandb`), run as a plain process on the same
converted demo database (80 train / 10 tuning subjects, 5,174 MOTOR tasks), also did not finish in the
45-minute timebox (exit 124, max RSS 895 MB). Its four `datasets` workers sat at ~99% CPU each, so it is
slow, not deadlocked. The stall is femr 0.2.4's exact-windowing batch construction on this host and
data, not the MOTOR+ port, pytest, or the device.

What the demo did validate on real data: MEDS-DEV extraction of the task, meds_reader conversion of the
MEDS 0.4.1 demo, femr_runner's tokenizer and MOTOR prefit, and the translator. The task encodes on the
demo's own task head, with the ledger in "Relaxation ledgers" above. Batching, training, scoring and key
coverage on real data remain unverified on this host. femr_runner's full sizes, and a real demo pass,
remain deferred: the GPU environment works (tiny pretrain + scoring on CUDA, `docs/GPU_DGX.md`), but
batch building precedes the GPU and is the bottleneck.

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | Approved by the user (run on the shared demo, task `mortality/in_icu/first_24h`) | 2026-10-20 |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | Pending: the demo did not complete (batch-building stall on this host) | not yet requested |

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
- Dataset/task identifiers: the synthetic fixture (`motor_plus_signal`; tasks `signal`, `noise`); the
  MEDS-DEV MIMIC-IV demo with `mortality/in_icu/first_24h` (demo gate, not completed).
- Dataset, task, and predicate revisions: MEDS-DEV PR #330 head `19a8aa3` for the MEDS-DEV and demo
  gates, including its MIMIC-IV predicates; demo built as MIMIC-IV 3.1:0.1.0, MEDS_transforms 0.6.2,
  MEDS 0.4.1.
- Full-data task-selection repository commit: not applicable yet.
- Shared task-bundle identifier/path: not applicable yet.
- Task-bundle `tasks.yaml` SHA-256: not applicable yet.
- Cluster checkout commit and job IDs: none.
- Structured-result branch/PR: none yet.
- Dependency/platform/hardware summary:
  - Model environment: Python 3.12.13, femr 0.2.4, meds 0.3.3, meds_reader 0.1.16, torch 2.10.0+cpu,
    transformers 4.50.3, datasets 5.0.0, numpy 1.26.4, pyarrow 24.0.0.
  - aarch64 wheels for meds_reader, torch_hawk and xformers come from a locally built wheelhouse.
  - GPU environment on this DGX (`.venv-gpu`, host-local; `docs/GPU_DGX.md`): `torch 2.10.0+cu130`,
    xformers `0.0.35+sm121` (one-line patch raising its CUTLASS capability cap so fp32 attention runs on
    sm_121 via PyTorch's kernel), torch_hawk and meds_reader reused. Verified on the GB10: torch_hawk and
    xformers kernels on GPU, and a tiny MOTOR+ pretrain + predict on CUDA.
  - Translator environment: meds 0.4.1, es-aces 0.7.3, numpy 2.5.4, aces-relaxations `adf4357` (vendored
    wheel), and the in-repo aces-to-motor fork (base `0df3ccb`).

## Known limitations

- **The MIMIC-IV demo gate does not complete on this host:** femr 0.2.4's batch building stalls
  (above). Real-data batching, training, scoring and key coverage are unverified until a GPU / x86_64 run.
- **Trigger-rooted MEDS-DEV tasks rely on the in-repo rebase pre-pass**, which should move to
  aces-relaxations so MOTOR+ and EveryQuery share it.
- **Value-thresholded labels decode as "any measurement"**, a recorded weakening inherent to a
  code-only task head.
- **`label_only` drops every criterion branch.** A criterion sharing codes with the label makes the
  decode wrong for every data distribution.
- **femr 0.2.4 needs `num_proc >= 4`** in `convert_dataset` (`num_proc // 4`).
- **aces-to-motor is an in-repo fork that does not track upstream**; upstream changes must be merged by
  hand. aces-relaxations is a vendored wheel (`translator_env/PROVENANCE.md`).
- **GPU path exercised at test scale only** (`docs/GPU_DGX.md`); the patched xformers capability cap is local to this host.
