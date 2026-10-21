# Implementation report: MOTOR+

MOTOR+ is MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only
ACES task from its *pre-training* time-to-event head, through aces-to-motor's reduction, with no
task-specific training. The backbone is gkondas/femr_runner's MOTOR: same scripts, same configuration.

**One deliberate deviation from femr_runner HEAD: exact windowing is disabled by default** (next
section). Everything else is femr_runner's configuration.

Status: the local, CI and MEDS-DEV gates pass, and the MIMIC-IV demo gate passes (see "MIMIC-IV
demo"). The full-data run has not been started.

## Deviation from femr_runner HEAD: exact windowing disabled

Decided by the operator on 2026-10-21 ("option 2"). Setting: `pretrain.exact_windowing`, default
`false`.

- **What femr_runner HEAD does.** `scripts/train.py` patches `MOTORTask.needs_exact` to return `True`
  at import time (c414fee, e4969e6). femr 0.2.4's batch building then takes its *exact* branch
  (`processor.py`, `map_preliminary_batch_stats`): the whole timeline is tiled into 256-event windows,
  and once past the first window the window slides by one label, so a subject yields about one window
  per MOTOR label.
- **What motor+ does instead.** It leaves `needs_exact` at femr's default (`False`) for pretraining:
  femr's non-exact branch, **one window per subject, anchored at the end of the timeline** (the last
  256 events). All other settings are femr_runner's. Scoring is unchanged: `LabeledSubjectTask` is exact
  in femr itself, so every requested prediction time gets its own window. Training and scoring
  windowing therefore differ by design, exactly as in the checkpoint gkondas evaluated (below).
- **Why.**
  1. *Cost.* Each exact window re-featurizes the subject's whole timeline (`BatchCreator.add_subject`
     featurizes everything, then slices), so batch building costs ≈ 4.3e-6 s × windows × events per
     subject, quadratic in history length (measured with `scripts/measure_batching.py`, "MIMIC-IV
     demo"). One 55,567-event demo subject alone took 217 s; the 80-subject demo train split needs
     ~105 CPU-minutes (femr_runner's own `get_batches` did not finish in 45 minutes); full MIMIC-IV
     extrapolates to ~10^3–10^4 CPU-hours. With the patch off, the same 80-subject batching takes
     **8.5 s**.
  2. *The evaluated checkpoint predates the patch.* femr_runner's history: the 256-event context came
     in 163c274 (07-15); that run overfit fast (`NOTES_overfitting.md`, first line: "cut seq length 8192
     → 256, model started overfitting fast"); the exact-windowing patch (c414fee / e4969e6, 07-19
     21:21–21:38) was added as the fix. The checkpoint gkondas evaluated afterwards,
     `tmp_trainer_256_first/checkpoint-18000` (`conf/eval.yaml`, 771d1f6, 07-20 12:19), is the pre-patch
     run, and no later commit shows an exact-windowing run completing.
- **What is lost.** Most of each long history during pretraining. femr_runner's own note
  (`NOTES_overfitting.md`): at `max_length=256` about **2.6%** of a 10,000-event history is retained per
  subject per epoch, and because the window is end-anchored the discarded history never appears in a
  later epoch. This is the data-volume loss (and the overfitting) the patch was meant to fix; expect it
  to be present in motor+ pretraining as it is in the evaluated checkpoint.
- **How to re-enable it.** Pass `pretrain.exact_windowing=true` to the `pretrain` command (it is an
  ordinary `key=value` command argument). `femr_runner.set_exact_windowing` is
  applied before the database's worker pool forks; `tests/test_exact_windowing.py` runs the real
  `pretrain` with it on and off. Budget the batch-building cost above.
- **Where it is recorded.** `pretrain.exact_windowing` is in the pretrained artifact's settings and
  config digest, in `pretrained.json` (`exact_windowing`), and, while it differs from femr_runner, under
  `settings_differing_from_femr_runner` as `{"value": false, "femr_runner": true}`.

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
| `train.py`: import-time `MOTORTask.needs_exact = lambda self: True` (exact windowing) | adapted, **disabled by default** | `femr_runner.set_exact_windowing`; `pretrain.exact_windowing` (default `false`); `assert motor_task.needs_exact() == settings.exact_windowing` in `Pretrain._train`; `tests/test_exact_windowing.py` | Operator decision of 2026-10-21; see "Deviation from femr_runner HEAD: exact windowing disabled". When enabled, applied in `Pretrain._train` before the `SubjectDatabase` (and its forked pool) is opened. |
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
6. **Exact windowing is off by default** (femr's one end-anchored window per subject in pretraining);
   see "Deviation from femr_runner HEAD".
7. **femr 0.2.4 tokenizer reducer fix** (age statistics merged by key union); a bug fix with no effect
   at full scale (see "MIMIC-IV demo").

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
- **Positive-control result:** AUROC **1.00** on 160 held-out (femr_runner's training path, exact
  windowing off, with test-size overrides of 200 train subjects, hidden 64, lr 1e-3, 10 epochs). It was
  also 1.00 with exact windowing on, before the 2026-10-21 decision.
- **Negative-control result:** with no labels, there is nothing to shuffle; the zero-shot analogue is
  the unpredictable `noise` task on the same backbone. AUROC **0.578** (0.57 with exact windowing on);
  the test asserts |AUROC − 0.5| ≤ 0.2.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local | `uv run pytest -rs` (here: `.venv/bin/python -m pytest -rs`) | **21 passed, 2 skipped**, 76 s (423 s with exact windowing on; the template update folded the separate schema test into the template's e2e; the femr patch and windowing tests were added). Both skips are the opt-in `meds_dev`/`real_data` tiers; zero `model_stub` skips | e2e keys equal the requested held-out index; femr_runner-checkpoint adoption; hazards equal to `p_within`; the aces-to-motor fork's suite (50 passed) in the translator environment |
| CI (GitHub `ubuntu-latest`, x86_64, CPU, no secrets) | `uv sync --locked --extra test && uv run pytest -rs` | **20 passed, 2 skipped**, 207 s; https://github.com/florian6973/meds-model-motor-plus/actions/runs/39500207841 on `f915096` | Same suite as Local; translator built from the vendored aces-relaxations wheel, the in-repo fork and PyPI |
| MEDS-DEV | `MOTOR_WHEELHOUSE=<wheelhouse> uv run pytest -m meds_dev -rs` | **1 passed, 22 deselected**, 35 s | `meds-dev-model mode=full dataset_type=full task_criteria_path=...` at MEDS-DEV PR #330 head `19a8aa3`; predictions validated and keys compared |
| MIMIC-IV demo | `MEDS_DEMO_DIR=<demo> MEDS_DEV_DIR=<PR #330 checkout> uv run pytest -m real_data -rs` | **1 passed**, 51 s on the GB10 GPU env (all 80 train / 10 tuning pretraining subjects, exact windowing off) | Full chain on real data: batching, training, CUDA scoring of all 6 held-out keys, ledger; see "MIMIC-IV demo" |
| Full target dataset (name/revision: not selected) | not run | n/a | n/a |

### MIMIC-IV demo

Approved by the user. **The gate passes on the whole demo** (all 80 train and 10 tuning subjects,
femr_runner's sizes except a small architecture, exact windowing off), after an execution check at 2
subjects that located the earlier stalls: a femr reducer bug at small subject counts (fixed) and
quadratic exact-windowing batch building at demo scale (now off by default; see "Deviation from
femr_runner HEAD"). It validates execution only, not performance.

- **Data:** the shared MEDS-DEV MIMIC-IV demo built for this round
  (`/home/fpollet/.claude/jobs/9ec8b24e/tmp/shared/mimic-iv-demo`; MIMIC-IV 3.1:0.1.0, MEDS_transforms
  ETL 0.6.2, MEDS 0.4.1). 100 subjects: train 80 (899,463 events), tuning 10 (76,169), held_out 10.
- **Task:** MEDS-DEV `mortality/in_icu/first_24h` with MEDS-DEV's MIMIC-IV predicates, from MEDS-DEV
  PR #330 head `19a8aa3`.
- **Cohort** (MEDS-DEV's extraction):

  | Split | Rows | Subjects | Positives |
  |---|---:|---:|---:|
  | train | 60 | 47 | 8 |
  | tuning | 8 | 5 | 1 |
  | held_out | 6 | 4 | 0 |

  The held-out split has no positives, so AUROC is undefined on this demo regardless.

#### Demo gate (pass)

`MEDS_DEMO_DIR=<demo> MEDS_DEV_DIR=<PR #330 checkout> .venv-gpu/bin/python -m pytest -m real_data -rs`
on the GB10 GPU environment (`docs/GPU_DGX.md`) with `tests/fixtures.demo_subset_settings`:
femr_runner's tokenizer (12,000), task head (8,192 tasks requested, 8 bins, final layer 512) and
256-event window; exact windowing off; small architecture (2 layers, hidden 32; 3,237,318 parameters
with the 5,174-task head); all train and tuning subjects; 5 steps with one evaluation; `predict` on the
full held-out split.

**1 passed in 51 s wall time** (pytest 45 s, peak RSS 3.2 GB):

| Stage | Result |
|---|---|
| tokenizer + MOTOR prefit (80 subjects) | 12,000 vocabulary entries, 5,174 MOTOR tasks |
| train batches | 2 batches from 80 subjects, 9.4 s |
| tuning batches | 1 batch from 10 subjects, 1.1 s |
| training | 5 steps on CUDA (6.2 s), one evaluation, eval loss 0.026 |
| scoring batches (LabeledSubjectTask, held_out) | 1 batch from 4 subjects / 6 labels, 0.7 s |
| scoring | on `cuda`; 6/6 rows scored by the model, 0 fallback rows, 0 subjects absent; representation gap median 0.015 d, max 0.073 d |
| key coverage | 6 requested = 6 written held-out keys (`assert_prediction_keys`) |
| manifest | `exact_windowing: false`; `settings_differing_from_femr_runner` lists it with the architecture/step caps |
| ledger | `exact: false`; steps below |

Ledger (decoded quantity `P(MEDS_DEATH before the first ICU discharge or MEDS_DEATH after the
prediction time)`; the predicates resolve to 9 `ICU_DISCHARGE//*` head codes plus `MEDS_DEATH`):
`rebase_on_prediction_time` (label-preserving, exact), `normalize` (label-preserving, exact),
`restrict_to_vocabulary`, two `label_only` (dropped condition branches of the gap window),
`tte_stationarity`, `unbounded_when_bound_never_occurs`, `shared_occurrence_draws` (all model
assumptions, direction unknown).

#### Execution check at 2 subjects (exact windowing on, before the decision)

With femr_runner's patch still on, the chain passed at 2 train / 1 tuning subjects in 40 s: 7 train
batches in 3.8 s, 3 tuning batches in 1.9 s, scoring 0.4 s, 270 MOTOR tasks, 6/6 keys scored on CUDA,
the same ledger.

Why 2 subjects and not 1: with 1 train subject femr 0.2.4's hierarchical tokenizer keeps 1 `code`
entry (every code is in 100% of subjects, so its entropy weight is 0), the MOTOR prefit finds no
time-to-event samples, and `np.percentile` fails on an empty array (17 s). This is femr's design, not a
stall. With 2 subjects the tokenizer keeps 482 codes.

#### The small-subset stall: femr reducer bug (fixed)

The first 2-subject attempt hung for 16 minutes with all 14 pool workers asleep on futexes, two worker
processes defunct, and the parent blocked on a pipe read. Cause: femr 0.2.4's tokenizer reducer
(`hierarchical_tokenizer.agg_statistics`) merges per-shard `age_stats` over the first operand's keys
only. A meds_reader shard holding none of a filtered subset's subjects returns empty `age_stats`; when it
is reduced first (completion order), every shard's age statistics are dropped, the saved dictionary has
`age_stats: {}`, and the first `get_time_data` raises `KeyError: 'age'` inside a batching worker, which
meds_reader's pool does not propagate. Reproduced at 2 and 5 subjects (order-dependent). Fixed by an
import-time patch in `src/motor_plus/femr_runner.py` (union the keys before merging; values unchanged:
the 5-subject `age` mean equals the unpatched good fit, 2,044,094,797), guarded by
`tests/test_femr_patches.py`. At full scale every shard is non-empty, so femr_runner's runs are
unaffected. Attempts 3–7 below (15-subject and `num_proc` variants) most likely hit this bug; it was not
reproduced for those exact settings.

#### Batch-building scaling (measured)

With vs without femr_runner's exact-windowing patch, femr_runner's 80-subject fit (12,000 vocabulary,
5,174 tasks), `num_proc=16`:

| Scope | Exact windowing ON (femr_runner HEAD) | OFF (motor+ default) |
|---|---|---|
| subject 10005817 (33,328 events) | 1,764 windows, 255.8 s | 1 window |
| 80-subject demo train split | 58,990 windows; ~105 CPU-min, ≥ 26 min wall (estimate); femr_runner's own `get_batches` did not finish in 45 min | 80 windows, 2 batches, **8.5 s** measured (9.4 s inside the gate) |
| 10-subject tuning split | 4,829 windows, ~6 CPU-min (estimate) | 1 batch, 1.0 s |
| full MIMIC-IV train | ~6,400 CPU-hours (estimate, below) | linear in subjects: ~0.1 s per subject here |

The rest of this subsection is the exact-windowing (ON) analysis.

`scripts/measure_batching.py` times `convert_dataset` per subject (num_proc 16, as femr_runner). Per
subject, femr 0.2.4's exact windowing opens about one 256-token window per MOTOR label once the
timeline passes 256 tokens, and `BatchCreator.add_subject` featurizes the **whole** timeline for every
window before slicing it. Cost is therefore ≈ windows × events per subject, quadratic in history
length.

With the run's 2-subject tokenizer (which tokenizes only 17% of events):

| Subject | Events | Tokens | Labels | Windows | Batches | Batch build |
|---|---:|---:|---:|---:|---:|---:|
| 10000032 | 2,123 | 1,068 | 274 | 218 | 4 | 1.89 s |
| 10001217 | 3,686 | 1,108 | 259 | 204 | 4 | 1.81 s |
| both together | | | | | 7 | 3.75 s |
| held_out scoring (4 subjects, 6 labels, 32,955 events) | | | 6 | – | 1 | 0.32 s |

Over the first 42 train subjects (15-minute cap; ID-sorted) the per-subject time fits
`t ≈ 0.26 s + 1.66e-6 s × windows × events` (power-law exponent in windows 2.26); 10003400
(55,567 events, 2,312 windows) alone took 217 s.

With femr_runner's own fit on all 80 train subjects (12,000 vocabulary, 5,174 MOTOR tasks, 38% of
events tokenized), `convert_dataset` measured 3.1 s (231 windows), 46.1 s (799) and 255.8 s (1,764),
i.e. **≈ 4.3e-6 s per window × event**:

| Scope | Subjects | Events | Windows | Σ windows×events | Batch build (estimate) |
|---|---:|---:|---:|---:|---|
| 1 subject (median demo size) | 1 | ~5,500 | ~300 | ~1.6e6 | ~7 s |
| demo train split | 80 | 899,463 | 58,990 | 1.47e9 | ~105 CPU-min; ≥ 26 min wall on femr's 4 generator processes (`num_proc // 4`), more with imbalance (10003400 alone: 3,201 windows, ~13 min) |
| demo tuning split | 10 | 76,169 | 4,829 | 8.2e7 | ~6 CPU-min |
| full MIMIC-IV train (~290k subjects) | ~290,000 | – | – | – | ~6,400 CPU-hours |

Consistent with femr_runner's unmodified `get_batches` on the 80 demo subjects not finishing in 45
minutes (4 workers at ~99% CPU). Full-MIMIC assumption: per-subject windows × events distributed as in
the demo (mean 1.84e7, i.e. ~79 CPU-s per subject), linear in subject count. Demo subjects are ICU
patients, heavier than the MIMIC average, so this likely overestimates the mean, while the quadratic
tail can dominate; read it as order 10^3–10^4 CPU-hours. Scoring is not affected: LabeledSubjectTask
creates one label per index row, so held-out batching is sub-second here.

#### Earlier attempts

| # | Settings | Outcome |
|---|---|---|
| 1 | demo settings merged onto the tiny fixture | failed in 15 s: `np.percentile` on empty samples, because the merge re-imposed `vocab_size=64` (0 MOTOR tasks). Test-driver bug, fixed. |
| 2 | femr_runner sizes, all 80 train subjects, `num_proc=16`, `eval_steps=5`, CPU | timed out at 3 h 53 min at step 75 of 918. Batch building completed; each tuning evaluation took ~410 s on CPU with the 8,192-task head. Peak RSS 21 GB. |
| 3 | as 2, `num_proc=8`, 5% of an epoch | hung in batch building for 3 h 53 min, peak RSS 570 MB |
| 4 | as 2, 5% of an epoch | stopped at the 45-minute timebox, still in batch building |
| 5 | test scale, `num_proc=4` | stopped at its cap, still in batch building |
| 6 | 15 train / 5 tuning subjects | timed out at 45 minutes, in batch building |
| 7 | as 6, GB10 GPU env | stopped after 15 minutes, in batch building |
| 8 | 1 train / 1 tuning, GPU | femr tokenizer degenerate at 1 subject (above), 17 s |
| 9 | 2 train / 1 tuning, GPU | hung 16 min: reducer bug (above) |
| 10 | 2 train / 1 tuning, GPU, reducer patched | **passed, 40 s** |
| 11 | all 80 train / 10 tuning, GPU, exact windowing off | **passed, 51 s** (the gate above) |

Deferred: femr_runner's full architecture and epoch count on the demo, and any full-data run.

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | Approved by the user (run on the shared demo, task `mortality/in_icu/first_24h`) | 2026-10-20 |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | Pending: the demo gate passed (whole demo, exact windowing off); full-data run not requested | not yet requested |

## Resource measurements

Behavior-scale fixture (200 train subjects; hidden 64, 2 layers, 10 epochs; all other values as in
`tests/fixtures.tiny_settings`; exact windowing off), CPU, NVIDIA GB10 host (aarch64, 20 cores), from
the artifacts' own manifests:

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| preprocess_data | 0.5 | 609,572,864 | 664,752,128 | null (CPU) |
| pretrain | 37.9 (298.4 with exact windowing on) | 645,684,224 | 649,117,696 | null (CPU) |
| predict (encode + eval.py scoring + decode) | 2.5 | 776,144,896 | 4,277,919,744 | null (CPU) |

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

- **Pretraining sees one end-anchored 256-event window per subject** (exact windowing off): most of a
  long history is never trained on (~2.6% retained for a 10,000-event subject). Re-enabling it costs
  batch building quadratic in history length.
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
