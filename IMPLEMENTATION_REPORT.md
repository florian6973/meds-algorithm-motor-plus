# Implementation report: MOTOR+

MOTOR+ is MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only
ACES task from its *pre-training* time-to-event head, through aces-to-motor's reduction, with no
task-specific training. The backbone is gkondas/femr_runner's MOTOR: same scripts, same configuration.

**One deliberate deviation from femr_runner HEAD: exact windowing is disabled by default** (section
"Deviation from femr_runner HEAD"). Everything else is femr_runner's configuration.

Status: ported from the old minimal MEDS model contract (florian6973/MEDS_model_template @ `d349471`,
vendored `meds_model_contract`) to the MEDS algorithm template @ `560c1a8` (v0.4.0a4-2) and
`meds-algorithm==0.4.0a7`, on branch `meds-algorithm-port`. On the ported code the local suite passes (24 passed, 3 skipped, the inherited conformance suite included), as do the release-metadata and distribution checks. The MEDS-DEV and MIMIC-IV
demo gates passed before the port (on `838568a`) and have **not** been rerun on the ported code; the
full-data run has not been started.

## Scientific assumptions and decisions

- Mode: confirmation required (default). Exploratory mode was not enabled.
- Unresolved blocking questions: none for the local gates. Rerunning the MEDS-DEV and MIMIC-IV demo
  gates on the ported code is left to the user (they need a MEDS-DEV checkout, the shared demo and, for
  the demo, the GPU host).
- Provisional choices still requiring review before a faithful-reproduction claim: the request seed
  replaces the HF Trainer's implicit seed 42 (row "Training seed" below; pass `seed=42` to reproduce
  femr_runner's Trainer seed); the femr 0.2.4 planning-pass behaviour fixed only on femr `main`
  (`37a9974`, row "femr fixes not in any release") is kept as femr_runner runs it; the request seed now
  also fixes femr's MOTOR label subsampling and the order of meds_reader's multi-process reductions
  (row "Reproducibility for a fixed seed"), which femr_runner left to chance.

| Missing/conflicting detail | Sources consulted | Options and scientific consequences | Choice/rationale and status | User decision or source resolution | Affected code/tests/results |
|---|---|---|---|---|---|
| Exact windowing in pretraining (femr_runner HEAD patches `MOTORTask.needs_exact` to `True`) | femr_runner `train.py` (c414fee, e4969e6), `NOTES_overfitting.md`, `conf/eval.yaml` (771d1f6); measured batch-building cost | (1) keep the patch: every label covered, batch building quadratic in history length (~105 CPU-min on the 80-subject demo, ~10^3–10^4 CPU-h on full MIMIC-IV); (2) femr's own one end-anchored window per subject: linear cost, most of a long history unseen in pretraining (the setting of the checkpoint gkondas evaluated) | Option 2, default `pretrain.exact_windowing: false`; option 1 remains a setting. **Confirmed** | Operator decision, 2026-10-21 ("option 2") | `_femr_runner.set_exact_windowing`, `PretrainSettings.exact_windowing`, `tests/test_exact_windowing.py`; recorded in `pretrained.json` |
| One environment for femr and aces-relaxations | PyPI metadata of femr 0.2.4 (every release; femr `main` a67aad8 too), meds-reader 0.1.16/0.2.0, aces-relaxations 0.1.0, es-aces 0.6.1–0.8.2; `uv pip compile` | femr 0.2.4 and meds-reader 0.1.16 pin `meds==0.3.3`; aces-relaxations 0.1.0 needs `es-aces>=0.7.3`, which needs `meds>=0.4` (meds-reader 0.2.0 needs `meds>=0.4.1,<0.5`). (1) one environment: unsatisfiable (uv: "aces-relaxations==0.1.0 and femr==0.2.4 are incompatible"); (2) override a `meds` pin: runs femr or ACES on a MEDS version it was not tested with, and a PyPI install would not resolve; (3) a separate, package-managed translator environment (template `AGENTS.md`: "for a genuine conflict, run it from a separate environment this package creates and manages") | Option 3: two environments; the translator lock now installs `aces-relaxations==0.1.0` from PyPI instead of the vendored dev wheel. **Confirmed** | User decision during the port, 2026-12-03 | `_translator`, `translator_env/`, `tests/wheel_smoke.py --translator`, `scripts/check_distribution.sh`; "Two environments" |
| aces-relaxations source | aces-relaxations @ `adf4357` (previously vendored wheel) and the 0.1.0 PyPI release | 0.1.0's package source equals `adf4357`; the 7 later commits touch CI, `uv.lock` and dev tools only | Use 0.1.0 from PyPI; translator lock recompiled with the old lock as constraints, so no other translator pin moved. **Resolved from source** | Verified before the port | `translator_env/requirements.lock` (only the aces-relaxations line changed) |
| polars in the algorithm environment (aces-relaxations requires `polars>=1.44.1`; femr_runner's lock has `1.42.0`) | aces-relaxations 0.1.0 metadata; old and new locks | Only relevant if both shared an environment, which the `meds` conflict rules out | Keep femr_runner's `polars==1.42.0` in the algorithm environment; the translator environment has `polars==1.44.2`. **Resolved** (moot) | n/a | `pyproject.toml`, `translator_env/requirements.lock` |
| Training seed | femr_runner `train.py` (`TrainingArguments` without `seed`: HF default 42); contract: every RNG follows the request seed | (1) ignore the request seed (non-conformant; reruns differ); (2) the request seed (default 0) seeds weight initialization (`transformers.set_seed`) and the Trainer | Option 2. Passing `seed=42` reproduces femr_runner's Trainer seed; femr_runner itself did not seed weight initialization before building the model. **Provisional** (awaiting review) | none yet | `motor_plus._train`, `_femr_runner.train_model(seed=...)`; the Monte Carlo decode seed is the request seed too (was `predict.seed`) |
| femr fixes not in any release: `264eb13` (`convert_dataset` passes `num_proc // 4`, so `num_proc < 4` becomes `Pool(0)`) and `37a9974` (`MOTORTask.add_event` returns 1 for `actually_add=False` before checking for future events) | femr git history (`0.2.4` tag vs `main` a67aad8); femr 0.2.4 `processor.py` | Patch femr at runtime, or stay with femr 0.2.4 as femr_runner runs it | No femr patch for either. `264eb13`: the configuration refuses `num_proc < 4` (both groups) with an explanation; every default and test uses `>= 4`, so nothing here is affected. `37a9974`: kept as in femr 0.2.4 (subsection below). **Provisional** for `37a9974` (awaiting review) | none yet | `config.MIN_NUM_PROC`; "Scientific deviations" 8 |
| Reproducibility for a fixed seed: femr 0.2.4 draws MOTOR's pretraining labels from the unseeded global `random`, and meds_reader's multi-process `map` hands shard results to femr's reducers in completion order | femr 0.2.4 `processor.py` (`BatchCreator.add_subject`: `random.random() < subsample_task_fraction`; `_batch_generator`; `convert_dataset`), `stat_utils.ReservoirSampler`, `tokenizer/hierarchical_tokenizer.py`, `tasks.py` (prefit reduce); meds_reader 0.1.16 `_map_fast`; the conformance label-blind rerun (24 of 24 predictions moved, max 6.27e-4); two runs on identical inputs and seed: same database, tokenizer and MOTOR task, different weights; the pretraining batches change with the process's `random` state (293 vs 278 labels kept); training twice on identical batches is bit-identical on CPU | (1) leave both unseeded, as femr_runner: reruns train different weights and the conformance suite fails; (2) seed the parent process: not enough, since `datasets` (`num_proc // 4 > 1`) and meds_reader build in forked workers, which CPython reseeds from `os.urandom`; (3) seed inside each batch part (request seed, first subject and offset) and inside each database shard (request seed, first subject), and reduce shards in subject order: same distribution of draws and femr's arithmetic unchanged, at the cost of two wrappers around femr/meds_reader internals, shard results held until all have arrived (per-shard summaries, megabytes), and label draws that depend on `num_proc` through the part layout; (4) `torch.use_deterministic_algorithms` or one torch thread: not needed, CPU training is already bit-identical with 4 threads | Option 3: `_femr_runner._seeded_batch_generator` (import-time, active only for creators that `build_batches(seed=...)` marked), `_femr_runner.reproducible_maps(seed)` around tokenizer, MOTOR prefit and batches in `pretrain` and around scoring, and the Trainer's `data_seed`. The seed is on the BatchCreator, so it is part of `datasets`' cache fingerprint. Two runs now match bit for bit at every step, also with a 4-process database. **Provisional** (awaiting review): it fixes which labels are drawn, not how many | none yet | `_femr_runner`, `motor_plus._train`, `motor_plus._score`; `tests/test_reproducibility.py`; the conformance `test_end_to_end` (label-blind and future-blind reruns) |
| Ground truth in the predictions file | contract v4 (`StepRunner` prediction checks) | The old contract had `predict` join `boolean_value`; v4 forbids it and lets the runner attach evaluation labels | The algorithm writes probabilities and decisions only; the runner attaches `boolean_value` when `external_evaluation_labels_dir` is given. **Resolved from source** | n/a | `predict_zero_shot_direct`; payload `motor_plus/meds-evaluation-predictions/v2` |
| Where the translator environment's identity is recorded | template guide (manifest), contract v4 (core owns `manifest.yaml`) | (1) write it into the manifest: not possible, core writes the manifest; (2) record it inside the predictions artifact | Option 2: `predict.json` carries `translator` (`environment_digest`, the lock digest, the aces-to-motor and aces-relaxations revisions). **Provisional** (awaiting review) | none yet | `motor_plus.predict_zero_shot_direct`, `_translator.identity` |

### femr 0.2.4 planning pass (`37a9974`, not patched)

`map_preliminary_batch_stats` featurizes every subject once with `actually_add=False` to plan the
windows. In femr 0.2.4, `MOTORTask.add_event` returns 1 for every new event time in that pass, including
the tail of a timeline after the last occurrence of any task-head code, where the real pass
(`actually_add=True`) returns 0. Consequences for pretraining (scoring uses `LabeledSubjectTask` and is
unaffected):

- With exact windowing **off** (the default), the single end-anchored window is placed at the last
  *planned* label, i.e. the last event rather than the last real label, and `num_tasks` is over-counted,
  so `desired_task_fraction` (the label subsampling) is lower than intended. A subject whose window holds
  no real label is still batched.
- With exact windowing **on**, the planned windows cover phantom labels at the tail, so more windows are
  built than needed.

It neither crashes nor touches labels, and femr_runner trained with exactly this behaviour (femr 0.2.4
from PyPI), so it is kept for fidelity and recorded here rather than patched.

## Deviation from femr_runner HEAD: exact windowing disabled

Decided by the operator on 2026-10-21 ("option 2"). Setting: `pretrain.exact_windowing`, default
`false`.

- **What femr_runner HEAD does.** `scripts/train.py` patches `MOTORTask.needs_exact` to return `True`
  at import time (c414fee, e4969e6). femr 0.2.4's batch building then takes its *exact* branch
  (`processor.py`, `map_preliminary_batch_stats`): the whole timeline is tiled into 256-event windows,
  and once past the first window the window slides by one label, so a subject yields about one window
  per MOTOR label.
- **What MOTOR+ does instead.** It leaves `needs_exact` at femr's default (`False`) for pretraining:
  femr's non-exact branch, **one window per subject, anchored at the end of the timeline** (the last
  256 events). All other settings are femr_runner's. Scoring is unchanged: `LabeledSubjectTask` is exact
  in femr itself, so every requested prediction time gets its own window. Training and scoring
  windowing therefore differ by design, exactly as in the checkpoint gkondas evaluated (below).
- **Why.**
  1. *Cost.* Each exact window re-featurizes the subject's whole timeline (`BatchCreator.add_subject`
     featurizes everything, then slices), so batch building costs ≈ 4.3e-6 s × windows × events per
     subject, quadratic in history length (measured with `scripts/measure_batching.py`, "Batch-building
     scaling"). One 55,567-event demo subject alone took 217 s; the 80-subject demo train split needs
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
  in MOTOR+ pretraining as it is in the evaluated checkpoint.
- **How to re-enable it.** Pass a configuration file with `{"pretrain": {"exact_windowing": true}}` as
  `config_file=...` to every step (core refuses a prediction whose configuration differs from the
  pretrained artifact's). `_femr_runner.set_exact_windowing` is applied before the database's worker pool
  forks; `tests/test_exact_windowing.py` runs the real `pretrain` with it on and off. Budget the
  batch-building cost above.
- **Where it is recorded.** `pretrain.exact_windowing` is in every artifact's recorded configuration and
  config digest, in `pretrained.json` (`exact_windowing`), and, while it differs from femr_runner, under
  `settings_differing_from_femr_runner` as `{"value": false, "femr_runner": true}`.

## Source

- Paper/repository: https://github.com/gkondas/femr_runner, https://github.com/McDermottHealthAI/aces-to-motor, https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
- Exact revision/version:
  - gkondas/femr_runner @ `0890ff2`: `scripts/meds_reader_convert.sh`, `scripts/flat_ont.py`,
    `scripts/train.py`, `scripts/eval.py`, `conf/eval.yaml`, and `uv.lock` (the algorithm environment's pins).
  - femr 0.2.4 (PyPI), as in femr_runner's `uv.lock`.
  - aces-to-motor: **an in-repo, maintained fork** in `src/motor_plus/aces_to_motor/` (MIT), based on
    McDermottHealthAI/aces-to-motor @ `0df3ccbd353a8e9e87b7a138fa066510a9c0b794`. It does not track
    upstream; `src/motor_plus/aces_to_motor/PROVENANCE.md` lists the local changes.
  - aces-relaxations 0.1.0 (PyPI; source identical to McDermottHealthAI/aces-relaxations @
    `adf435787169047c6e0de662461b4c0d9932608e`, which this repository previously vendored as a wheel).
  - Template: McDermottHealthAI/MEDS_algorithm_template @ `560c1a8` (v0.4.0a4-2), generated fresh with
    `copier copy` (the old template's answer keys were renamed, so `copier update` from florian6973/
    MEDS_model_template @ `d349471` does not apply), with `meds-algorithm==0.4.0a7`. The algorithm code
    was ported into it and committed on top of the old tree, preserving history.

### Port from the old contract

| Old (`meds-model`, vendored `meds_model_contract`) | New (`motor-plus`, `meds-algorithm` typed API) |
|---|---|
| `meds-model preprocess_data external_meds_dir=... output_data_dir=... [preprocess.*=...]` (`commands.PreprocessData`) | `motor-plus preprocess_data external_meds_dir=... output_data_dir=... [config_file=...]` (`MOTORPlus.preprocess_data(PreprocessDataRequest)`) |
| `meds-model pretrain input_data_dir=... output_pretrained_model_dir=... [pretrain.*=...]` (`commands.Pretrain`) | `motor-plus pretrain input_data_dir=... output_pretrained_algorithm_dir=... [config_file=...]` (`MOTORPlus.pretrain(PretrainRequest)`) |
| `meds-model predict ... external_labels_dir=<labels> external_task_criteria_file=... splits=[...] output_predictions_dir=... [predict.*=...]` (`commands.Predict`) | `motor-plus predict_zero_shot_direct ... external_index_dir=<index> external_task_criteria_file=... splits=[...] output_predictions_dir=... [external_evaluation_labels_dir=<labels>] [config_file=...]` (`MOTORPlus.predict_zero_shot_direct(PredictZeroShotDirectRequest)`) |
| `key=value` settings namespaced per command (`pretrain.n_layers=2`), validated per command | One frozen `MOTORPlusConfig` with groups `preprocess`, `pretrain`, `predict`, passed as `config_file` to every step; core refuses a pretrained artifact whose recorded configuration differs from the predicting one, which replaces the old explicit window-parity check (the configuration also validates it) |
| `predict.seed` (Monte Carlo decode) | the request `seed` (also seeds pretraining) |
| `predict` joined `boolean_value` itself (`attach_ground_truth`) | the algorithm writes no label; core attaches evaluation labels after checking the predictions |
| `measured_artifact`, manifests, `config_digest` written by the vendored contract | written by core's `StepRunner`; algorithm methods only fill staging and return `PayloadMetadata` |
| `model.yaml`, `${oc.env:MOTOR_PLUS_{PREPROCESS,PRETRAIN,PREDICT}_ARGS}` | `algorithms/zero_shot_direct/model.yaml`, one `${oc.env:MOTOR_PLUS_ARGS,''}` (carries `config_file=`) |
| translator: vendored `aces_relaxations-0.1.dev46+gadf435787` wheel + `--find-links` | translator lock pins `aces-relaxations==0.1.0` from PyPI; the wheel is removed |
| `motor_plus.{commands,config,femr_runner,hazards,ledger,translator}` | `motor_plus.{motor_plus,config}` public; `_femr_runner`, `_hazards`, `_ledger`, `_translator` private |

## Profile choices

### zero_shot_direct

- Lifecycle justification: MOTOR answers a query derived from the task directly: per-code
  first-occurrence hazards from the prediction time. It generates no futures, so there is nothing
  task-independent to materialize between pre-training and the answer (`zero_shot_materialized` is for
  algorithms that generate trajectories). `predict_zero_shot_direct` runs the whole task-conditioned
  path: aces-to-motor encode, femr_runner `eval.py` scoring, aces-to-motor decode.
- Implemented profile methods, algorithm-owned configuration and payload formats:
  `MOTORPlus.preprocess_data` (`motor_plus/meds-reader-db/v1`), `MOTORPlus.pretrain`
  (`motor_plus/femr-runner-checkpoint/v1`), `MOTORPlus.predict_zero_shot_direct`
  (`motor_plus/meds-evaluation-predictions/v2`: no `boolean_value` column, unlike v1); `MOTORPlusConfig`
  (groups `preprocess`, `pretrain`, `predict`; femr_runner's values as defaults). `validate_inputs` adds a
  payload-format check to core's same-algorithm, same-configuration rule.
- Frozen/fitted parameters and permitted label access: `pretrain` fits the hierarchical tokenizer, the
  MOTOR prefit (task-head codes and time bins) and the transformer on the train split (tuning for early
  stopping), self-supervised. Prediction reads the pre-training head unchanged. No step reads a label:
  `predict_zero_shot_direct` reads only the index keys; core attaches evaluation labels afterwards.
- Local and MEDS-DEV evidence for this profile: see "Verification" (local suite on the ported code; the
  MEDS-DEV and demo gates are pre-port results).

## Source-element ledger

| Source element | Status: ported/adapted/omitted | Implementation evidence | Justification/deviation |
|---|---|---|---|
| `scripts/meds_reader_convert.sh`: `meds_reader_convert SRC DST --num_threads 16` | ported | `_femr_runner.convert_meds_to_reader`, `preprocess.convert_num_threads=16` | `SRC` is `external_meds_dir`; `DST` is the prepared-data artifact's `db/`. The SLURM header is replaced by the repository's own SLURM interface. |
| `scripts/flat_ont.py`: empty `femr.ontology.Ontology` built via `__new__` | ported | `_femr_runner.build_flat_ontology` | Written into the prepared-data artifact instead of `ont/ontology_flat.pkl`. |
| `train.py`: import-time `MOTORTask.needs_exact = lambda self: True` (exact windowing) | adapted, **disabled by default** | `_femr_runner.set_exact_windowing`; `pretrain.exact_windowing` (default `false`); `assert motor_task.needs_exact() == settings.exact_windowing` in `motor_plus._train`; `tests/test_exact_windowing.py` | Operator decision of 2026-10-21; see "Deviation from femr_runner HEAD". When enabled, applied in `motor_plus._train` before the `SubjectDatabase` (and its forked pool) is opened. |
| `train.py`: `setup_multiprocessing` (meds_reader fork context) | ported | `_femr_runner.setup_multiprocessing` | Called before database work in `pretrain` and `predict_zero_shot_direct`. |
| `train.py`: `load_data` (`SubjectDatabase(num_threads=16)`, split ids intersected with the db) | ported | `_femr_runner.open_database`, `split_subject_ids`, `pretrain.db_num_threads=16` | Splits come from the MEDS dataset's `metadata/subject_splits.parquet`, copied into the prepared-data artifact, instead of `motor_model/subject_splits.parquet`. Same `train`/`tuning` strings. |
| `train.py`: `get_tokenizer` (`HierarchicalTokenizer.train`, vocab 12000, min_fraction 1e-30, TRAIN only) | ported | `_femr_runner.train_tokenizer`; `pretrain.vocab_size`, `pretrain.tokenizer_min_fraction` | Saved to the pretrained artifact's `motor_model/` (femr_runner's layout). |
| `train.py`: `get_motor_task` (8192 tasks, 8 bins, final layer 512, min_fraction 1e-4, TRAIN only) | ported | `_femr_runner.fit_motor_task`; `pretrain.num_tasks/num_bins/final_layer_size/task_min_fraction` | Saved as `motor_model/motor_task.pkl`. |
| `train.py`: `get_batches` (16384 tokens, 64 subjects -> 256-event window, num_proc 16) | ported | `_femr_runner.build_batches`; `pretrain.tokens_per_batch/min_subjects_per_batch/num_proc` | femr 0.2.4 hands `num_proc // 4` to `datasets`, so `num_proc < 4` becomes `Pool(0)`. The configuration refuses `num_proc < 4`; tests use 4. Fixed on femr `main` (`264eb13`), in no release; not patched here. MOTOR's label subsampling is seeded from the request seed (`build_batches(seed=...)`), and the database maps run inside `reproducible_maps`; femr_runner leaves both to chance (deviation 10). |
| `train.py`: stage caching (`motor_model/*` and batches reused if present) | adapted | Trainer state in `<output>.trainer/` is reused for resume | Artifacts are published atomically by core, so per-stage caching inside an artifact is replaced by Trainer checkpoint resume (femr_runner's `resume_from_checkpoint` logic). Batches are rebuilt per run. |
| `train.py`: `build_model` (8 layers, hidden 768, intermediate 1536, 12 heads, attention width 256, swiglu, hierarchical, normed ages, no bias; hawk on even layers) | ported | `_femr_runner.build_model` | Identical config; FEMR itself places torch_hawk on even layers. |
| `train.py`: `train_model` (HF Trainer: lr 1e-4, wd 0.1, 2 epochs, eval/save 5000, `save_total_limit=1`, keep best on eval_loss, logging 100, `dataloader_num_workers=8`, EarlyStopping patience 3, fp32, default AdamW incl. beta2 0.999, no warmup, resume from checkpoint) | ported, three changes | `_femr_runner.train_model` | (1) `report_to=[]`: wandb is omitted (no experiment-tracking dependency); its run name, which femr_runner uses as the output dir, is replaced by `<output>.trainer/` next to the published artifact. (2) `use_cpu` when `pretrain.device=cpu`, an added switch for the CPU gates. The default `auto` leaves device choice to the Trainer, as femr_runner does. (3) The request seed (default 0) seeds weight initialization and the Trainer (`seed` and `data_seed`); femr_runner uses the Trainer default 42 and does not seed weight initialization (see "Scientific assumptions and decisions"). |
| `train.py`: `model.save_pretrained(out_dir)` (best weights) | ported | the pretrained artifact's `model/` | Same `save_pretrained` directory. |
| `eval.py`: `load_model_and_tokenizer` (`low_cpu_mem_usage=False`) | ported | `_femr_runner.load_model`, `load_tokenizer` | Tokenizer and `motor_task.pkl` come from `motor_model/` ("motor_task.pkl lives alongside the tokenizer"). |
| `eval.py`: `build_processor` (one `LabeledSubjectTask` label per unique key, placeholder `boolean_value`) | ported | `_femr_runner.build_label_processor` | The placeholder is a constant, not a label. |
| `eval.py`: `run_inference` (16384 / 64 window, `DataLoader(num_workers=num_proc)`, per-subject uint8 segment ids, bf16 autocast on CUDA, `head_logits`, keep selected head columns) | ported | `_femr_runner.run_inference` | Selected columns are the query's codes, or every head column when the query needs aces-to-motor's marginal. |
| `eval.py`: `head_logits` | ported | `_femr_runner.head_logits` | Unchanged. |
| `eval.py`: `match_logits_to_rows` (last representation at or before the prediction time) | ported | `_femr_runner.match_logits_to_rows` | Same tie behaviour (lexsort by subject, then time). |
| `eval.py`: `p_within` (piecewise-exponential `1 - exp(-sum 2**logit * dt)`) | ported as a test oracle | `tests/test_hazards.py::femr_runner_p_within` | Probabilities come from aces-to-motor's decode; the test proves its output equals `p_within` (float32 precision) for a single-code fixed-horizon task. |
| `eval.py`: device fallback (configured device if CUDA is available, else CPU) | ported | `motor_plus._resolve_device`, `predict.device=cuda` | Unchanged. |
| `eval.py`: `load_eval_codes`, `load_eval_df`, `score_probs`, `compute_auroc_table`, and `conf/task_heads.yaml` | omitted | n/a | femr_runner's own per-(code, horizon) evaluation harness. Here the task arrives as ACES, codes resolve through aces-to-motor, and evaluation belongs to MEDS-DEV / meds-evaluation. |
| `uv.lock` versions (femr 0.2.4, meds 0.3.3, meds_reader 0.1.16, torch 2.10.0, torch-hawk 0.0.8, transformers 4.50.3, xformers 0.0.35, datasets 5.0.0, accelerate 1.14.0, numpy 1.26.4, pyarrow 24.0.0, polars 1.42.0, ...) | ported (pinned) | `pyproject.toml`, `uv.lock` | Omitted: wandb, hydra-core (femr_runner's CLI layer), ruff. Added: `uv` (provisions the translator) and `meds-algorithm[data]==0.4.0a7` (the contract). |
| Adoption of a femr_runner-trained checkpoint (`motor_model/` + `tmp_trainer/<run>[/checkpoint-*]`) | implemented | `pretrain.adopt_motor_model_dir`, `pretrain.adopt_checkpoint_dir`; `tests/test_adopt_femr_runner.py` | Checks that the tokenizer and task load, the checkpoint's vocab size matches the tokenizer, and the weights load with the task config. femr_runner's split fit is recorded as unverifiable (SPEC 2.1). |

aces-to-motor is a maintained in-repo fork (`src/motor_plus/aces_to_motor/`), not a dependency: the
upstream repository is private, forking it is disabled, and the user has pull access only. Its local
changes since `0df3ccb`: (1) it runs on aces-relaxations `adf4357` (installed now as
`aces-relaxations==0.1.0` from PyPI, the same source), with `vocabulary.py` (`restrict_to_vocabulary`,
`vocabulary_matches`, `matching_codes`, `quantized_value_codes`, `MARGINAL_CODE`) and `label_only` moved in
unchanged from `8639ddd`, which aces-relaxations main dropped; (2) a prediction-time rebase pre-pass
(`rebase.py`, ported from EveryQuery's translator); (3) no direct `meds` import. Its upstream tests and
doctests (plus the new rebase/vocabulary tests) are in `tests/aces_to_motor/` and run in the translator
environment: **50 passed**.

| aces-to-motor element | Status | Evidence | Note |
|---|---|---|---|
| prediction-time rebase (`rebase.load_task_config`) | added | `tests/aces_to_motor/test_rebase.py` (ACES gives the rebased task the same rows and labels on a synthetic ICU cohort) | Label-preserving; recorded first in the ledger. Makes `mortality/in_icu/first_24h` posable. Should move to aces-relaxations (shared with EveryQuery). |
| encode (vocabulary restriction, normalize, label_only, last_link_target) | ported (called) | `translator_env/driver.py::encode` | Runs in the translator environment. |
| hazards contract (`hazards.npz`) and marginal CDF | implemented (new) | `_hazards.compute`, `write_bundle`, `mean_cdf`; `tests/test_hazards.py` | aces-to-motor leaves inference to the model's environment. |
| decode | ported (called) | `translator_env/driver.py::decode` | Unchanged `DecodeOptions`. |
| `relaxation_report.md` | kept and mapped | `bundle/relaxation_report.md` plus `relaxations.yaml` (`_ledger.build`) | Both published in the predictions artifact. |
| multi-task bundles | omitted | n/a | One task per `predict_zero_shot_direct`. |
| aces-relaxations `degeneracies` | omitted | n/a | Available in 0.1.0 but not yet called by encode. |

## Zero-shot task translation

- Query language of the algorithm: per task-head code, a piecewise-exponential first-occurrence
  distribution from the prediction time over MOTOR's time bins. Queries compose these (or/and under
  independence) over a fixed horizon, until a bounding event, or to record end. Codes outside the head
  are decoded as aces-to-motor's "marginal".
- Task -> algorithm query (`encode`), including use of aces-relaxations: `TaskSpec` (criteria plus
  predicates) and the label-blind index (core's `read_index`, checked against the cohort's split map) go
  to aces-to-motor `encode` in the translator environment, which normalizes the task with
  aces-relaxations 0.1.0 and restricts its predicates to the task-head vocabulary. The driver also records
  which plain predicates the normalized task references, by role (label, bound, criteria), and which carry
  value bounds. Cohort-only predicates such as the trigger are not counted as relaxations.
- Raw algorithm outputs and their decoding into probabilities (`decode`): femr_runner `eval.py` scoring
  produces `hazards.npz` (`rates = 2**logit` per second, per bin, per selected code, plus the marginal
  when needed); aces-to-motor decode turns them into one probability per key (closed form, quantiles, or a
  Monte Carlo draw seeded with the request seed), and `check_decoded` checks coverage.
- Relaxations per evaluated task (each run publishes `relaxations.yaml` in its predictions artifact):

  | Task | decoded_quantity | exact |
  |---|---|---|
  | fixture `signal` | `P(leaf(SIGNAL//POS) within 30.0 days of the prediction time)` | true |
  | fixture `noise` | `P(leaf(NOISE//EVENT) within 30.0 days of the prediction time)` | true |
  | MEDS-DEV `mortality/in_icu/first_24h` (MIMIC-IV predicates; pre-port demo gate, head prefitted on the demo) | `P(leaf(MEDS_DEATH) before the first leaf(ICU_DISCHARGE//<care units>, MEDS_DEATH) after the prediction time)` | false: **rebase_on_prediction_time (exact)**, normalize (exact), restrict_to_vocabulary (unknown: regex predicates resolved), label_only x2 (unknown: the gap's no-discharge/no-death criterion and the bound's realizability dropped), tte_stationarity (unknown), unbounded_when_bound_never_occurs (unknown), shared_occurrence_draws (unknown) |
  | MEDS-DEV `abnormal_lab/blood_chemistry/hyponatremia/first_24h` (MIMIC-IV predicates; encode-only, against an assumed head with 2 of the 3 sodium codes) | `P(or(leaf(LAB//220645//mEq/L, LAB//RESULT//50983//mEq/L), marginal) within 1.0 days ...)` | false: normalize (exact), restrict_to_vocabulary (unknown), **drop_value_constraints_label (weakening: "< 135" becomes "any sodium")**, out_of_vocabulary_predicate x2, label_only, independent_label_leaves |

  aces-relaxations' `restrict_to_vocabulary` drops value bounds by default (it documents this as a
  weakening), and aces-to-motor does not note it. A FEMR task head has no value-binned codes, so **every
  `abnormal_lab` task decodes as "any measurement" rather than "an abnormal one"**. The ledger records it.
- Tasks rejected as not posable (not future-only, degenerate, outside the vocabulary): none of the
  evaluated tasks. MEDS-DEV `mortality/in_icu/first_24h` roots its `gap` window at the trigger rather than
  at the prediction time, so aces-relaxations rejects it as written (`validate_future_only`); the rebase
  pre-pass re-anchors that window on the prediction time without changing any label, after which it is
  posable. All 7 MEDS-DEV `abnormal_lab/*/first_24h` tasks are posable as written. A task whose label
  predicates match no head code is answered from the marginal (`predict.unmatched: marginal`) and
  recorded as `out_of_vocabulary_predicate`.

## Two environments

aces-to-motor needs `meds~=0.4.1` (ACES 0.7.3, numpy 2). femr 0.2.4 and meds_reader 0.1.16 pin
`meds==0.3.3`, and femr's `nptyping` does not import under numpy 2, so a single resolution is
unsatisfiable (measured).

- **Algorithm environment:** femr_runner's `uv.lock` pins plus `meds-algorithm[data]==0.4.0a7`, locked in
  this repository's `uv.lock` for Linux (x86_64 and aarch64) and Python 3.12.
- **Translator environment:** `src/motor_plus/translator_env/requirements.lock` (complete, installed
  `--no-deps`, everything from PyPI: aces-relaxations 0.1.0, es-aces 0.7.3, meds 0.4.1, polars 1.44.2,
  numpy 2.5.4, plus pytest for the fork's suite), and the in-repo aces-to-motor fork, which
  `motor_plus._translator` copies into the environment's site-packages as `aces_to_motor`. The lock, the
  driver and the fork ship as package data. `_translator` provisions the environment with uv into
  `~/.cache/motor_plus/translator-<digest>` (or `$MOTOR_PLUS_TRANSLATOR_ENV`), once, under a file lock;
  the digest covers the lock, the driver and every file of the fork. The two environments exchange only
  files. `scripts/check_distribution.sh` builds it from the installed wheel into a scratch location
  (`tests/wheel_smoke.py --translator`), so it needs network access to PyPI.

## Inputs and predicates

- MEDS assumptions: split-sharded MEDS with `metadata/subject_splits.parquet`, and a birth event per
  subject (FEMR requires it). The index is built upstream (SPEC 2.2) and read without labels; rows the
  cohort's split map assigns to a split that was not requested are refused.
- Required predicate names: none fixed. The task's predicates bind to the dataset predicates file
  (`external_predicates_file`) when the criteria leave them as `???`.
- Predicate interpretation and derived features: each plain predicate is restricted to the task-head
  codes it matches; unmatched ones become marginal; value bounds are dropped and recorded. No derived
  feature is built: MOTOR's own tokenizer featurizes the timeline.

## Intermediate artifacts

| Command | Payload format/version | Compatibility check | Inputs/provenance |
|---|---|---|---|
| preprocess_data | `motor_plus/meds-reader-db/v1` (`db/`, `ontology_flat.pkl`, `subject_splits.parquet`) | requires `metadata/subject_splits.parquet` | core's manifest: MEDS dir, predicates digest, configuration digest |
| pretrain | `motor_plus/femr-runner-checkpoint/v1` (`motor_model/`, `model/`, `metadata.json`, `pretrained.json`) | core: same algorithm and configuration as the data artifact; `validate_inputs`: payload format | `pretrained.json`: mode (trained/adopted), seed, subject and batch counts, window, `exact_windowing`, `settings_differing_from_femr_runner`; adoption provenance |
| predict_zero_shot_direct | `motor_plus/meds-evaluation-predictions/v2` (`predictions.parquet` without `boolean_value`, `relaxations.yaml`, `bundle/`, `predict.json`) | core: same algorithm and configuration as both inputs (so the scoring window equals the training window); `validate_inputs`: payload formats | core's manifest: task criteria digest and semantics digest; `predict.json`: key counts, decoded quantity, hazards statistics, translator identity (environment digest, aces-to-motor and aces-relaxations revisions) |

The bundle's index is stored as `bundle/index.arrow` rather than aces-to-motor's `index.parquet`: the
runner and meds-evaluation read every `*.parquet` under the predictions artifact, so `predictions.parquet`
must be its only parquet file.

## Scientific deviations

1. **The pre-training head is read zero-shot**, never adapted.
2. **Unscorable keys** (subject absent from the database, or no event at or before the prediction
   time) get the population-mean hazard over scored keys, a label-free fallback taken from the model.
   femr_runner's `score_probs` drops such rows, which SPEC 5 does not allow. The count is in
   `predict.json` (`hazards.fallback_rows`).
3. **No ground truth in the predictions payload.** Contract v4 lets core attach `boolean_value` from
   `external_evaluation_labels_dir` after it has checked the predictions; the algorithm never reads it.
4. All of aces-to-motor's relaxations, plus the value-bound weakening it does not note (ledger above).
5. Two femr_runner changes in training: wandb reporting is omitted, and a `use_cpu` switch is added.
   Trainer resume replaces in-artifact stage caching (source ledger).
6. **Exact windowing is off by default** (femr's one end-anchored window per subject in pretraining);
   see "Deviation from femr_runner HEAD".
7. **femr 0.2.4 tokenizer reducer fix** (age statistics merged by key union); a bug fix with no effect
   at full scale ("The small-subset stall" below).
8. **femr 0.2.4's planning pass is kept unpatched** (`37a9974`, fixed only on femr `main`); see "femr
   0.2.4 planning pass". Pretraining therefore subsamples fewer labels than `desired_task_fraction`
   intends and places the end-anchored window at the last event, exactly as femr_runner trains.
9. **The request seed** (default 0) seeds weight initialization, the Trainer and the Monte Carlo decode;
   femr_runner's Trainer used 42 and its weight initialization was unseeded (`seed=42` reproduces the
   Trainer seed).
10. **Seeded femr sampling and ordered meds_reader reductions** (row "Reproducibility for a fixed seed").
    femr_runner draws MOTOR's pretraining labels, and its tokenizer/prefit reservoir samples, from
    unseeded state, and reduces database shards in whatever order its workers finish. MOTOR+ seeds those
    draws from the request seed inside the worker that makes them and reduces shards in subject order,
    through two wrappers around femr 0.2.4 / meds_reader 0.1.16 internals (`_batch_generator`,
    `SubjectDatabase._map_fast`) in `src/motor_plus/_femr_runner.py`. The distribution of every draw is
    femr's; a given seed reproduces a run bit for bit on CPU.

## Verification

### Primary behavior

- Signal and expected behavior:
  - `SIGNAL//POS` recurs every 2-6 days through the whole timeline of half the subjects, so its
    occurrence in the next 30 days is predictable from the past. Zero-shot MOTOR must rank it.
  - `NOISE//EVENT` has a common per-day rate (memoryless), so its future is independent of its past.
    The same backbone must not rank it.
- How the signal enters the algorithm's selected codes/features: both codes are asserted to be in the
  pretrained artifact's `metadata.json` (the task head the zero-shot readout uses), and both ledgers are
  `exact: true` with the asked code as the decoded quantity.
- Example generator used or adaptation made: `tests/fixtures.build_zero_shot_dataset` (200 train, 40
  tuning, 160 held-out subjects). Signal and noise days are disjoint, so the noise rate is identical in
  both groups. Both tasks are asked of **one** pre-trained backbone.
- Positive-control result: AUROC **1.000** on 160 held-out keys (femr_runner's training path,
  exact windowing off, test-size overrides: hidden 64, 4 heads, final layer 32, lr 1e-3, 10 epochs);
  the test requires >= 0.90.
- Shuffled-label negative-control result: with no labels there is nothing to shuffle; the zero-shot
  analogue is the unpredictable `noise` task on the same backbone: AUROC **0.480**; the test
  requires |AUROC − 0.5| <= 0.2.

Shared acceptance suite (`tests/test_conformance.py`, inherited from `meds-algorithm` 0.4.0a7):
every inherited check that applies to `zero_shot_direct` passes. Profile commands match the contract;
the three configurations (femr_runner defaults, tiny, demo subset) round-trip; the end-to-end run has
manifests, config digests and resource records for all three steps, predictions for exactly the requested
held-out keys, no split canary among the fitted codes, both task-conditioned artifacts bound to the task,
and a valid `relaxations.yaml`; the report and `algorithms/zero_shot_direct/model.yaml` validate; the SLURM
dry run leaves the checkout untouched. The **label-blind rerun** (every label file stripped to its keys,
fresh artifacts, same seed) and the **future-blind rerun** (each evaluated subject's events after its
prediction time rewritten; tolerance 1e-12 relative) both reproduce the original predictions. Before the
reproducibility fix (row "Reproducibility for a fixed seed") the label-blind rerun failed: 24 of 24 keys
moved, max |change| 6.27e-4, because femr's MOTOR label subsampling was unseeded, not because of a leak (no
step reads a label). Skipped: the null-world check (zero-shot profiles need a task; the suite delegates the
temporal cutoff to the future-blind rerun) and the opt-in `meds_dev` and `real_data` tiers.

| Suite/run | Exact command | Pass/skip counts | Coverage/result |
|---|---|---|---|
| Local (ported code, WSL2 Ubuntu 24.04, x86_64 AMD Ryzen 5 7640HS, CPU only, 4 BLAS/OpenMP threads) | `uv run pytest -rs` | **24 passed, 3 skipped**, 51 s. Skips: the null-world check (not applicable to zero-shot; covered by the future-blind rerun) and the opt-in `meds_dev` and `real_data` tiers; zero `algorithm_stub` skips | the inherited conformance suite (label-blind and future-blind reruns reproduce the predictions); primary behavior (signal AUROC 1.000, noise 0.480); femr_runner-checkpoint adoption; hazards equal to `p_within`; femr patches and the exact-windowing setting; seeded label subsampling and ordered, seeded database maps (`tests/test_reproducibility.py`); the aces-to-motor fork's suite (50 passed) in the translator environment |
| Release metadata | `uv run python scripts/check_release.py` | **passed** (`Release metadata and profile completion verified: meds-algorithm-motor-plus 0.1.0`) | license, repository URL, no stub profiles, index-installable dependencies |
| Distribution | `bash scripts/check_distribution.sh` | **passed**, 36 s with a warm uv cache: sdist and wheel built, `twine check --strict` PASSED for both, the installed-wheel, translator (built from the installed wheel's package data and PyPI into a scratch directory) and `[orchestration]` smoke tests passed, `uv pip check`: all 100 installed packages compatible | sdist -> wheel, `twine check --strict`, installed-wheel smoke test, translator environment built from the installed wheel, `[orchestration]` extra and `uv pip check` |
| MEDS-DEV (pre-port, `838568a`) | `MOTOR_WHEELHOUSE=<wheelhouse> uv run pytest -m meds_dev -rs` | **1 passed, 22 deselected**, 35 s | `meds-dev-model mode=full dataset_type=full task_criteria_path=...` at MEDS-DEV PR #330 head `19a8aa3`; predictions validated and keys compared. Not rerun on the ported code. |
| MIMIC-IV demo (pre-port, `838568a`) | `MEDS_DEMO_DIR=<demo> MEDS_DEV_DIR=<PR #330 checkout> uv run pytest -m real_data -rs` | **1 passed**, 51 s on the GB10 GPU env (all 80 train / 10 tuning pretraining subjects, exact windowing off) | Full chain on real data: batching, training, CUDA scoring of all 6 held-out keys, ledger; see "MIMIC-IV demo". Not rerun on the ported code. |
| Full target dataset (name/revision: not selected) | not run | n/a | n/a |

### MIMIC-IV demo (pre-port evidence)

Approved by the user and run on `838568a`, before the port; the ported code has not been run on the
demo. **The gate passed on the whole demo** (all 80 train and 10 tuning subjects, femr_runner's sizes
except a small architecture, exact windowing off), after an execution check at 2 subjects that located
the earlier stalls: a femr reducer bug at small subject counts (fixed) and quadratic exact-windowing batch
building at demo scale (now off by default). It validates execution only, not performance.

- **Data:** the shared MEDS-DEV MIMIC-IV demo (MIMIC-IV 3.1:0.1.0, MEDS_transforms ETL 0.6.2, MEDS
  0.4.1). 100 subjects: train 80 (899,463 events), tuning 10 (76,169), held_out 10.
- **Task:** MEDS-DEV `mortality/in_icu/first_24h` with MEDS-DEV's MIMIC-IV predicates, from MEDS-DEV
  PR #330 head `19a8aa3`.
- **Cohort** (MEDS-DEV's extraction): train 60 rows / 47 subjects / 8 positives; tuning 8 / 5 / 1;
  held_out 6 / 4 / 0. The held-out split has no positives, so AUROC is undefined on this demo.
- **Gate run:** small architecture (2 layers, hidden 32; 3,237,318 parameters with the 5,174-task head),
  femr_runner's tokenizer (12,000), task head (8,192 requested, 8 bins, final layer 512) and 256-event
  window; 5 training steps with one evaluation; `predict` on the full held-out split. **1 passed in 51 s**
  (peak RSS 3.2 GB): 2 train batches from 80 subjects in 9.4 s, 1 tuning batch in 1.1 s, 5 CUDA steps in
  6.2 s (eval loss 0.026), 6/6 held-out keys scored on CUDA with 0 fallback rows, ledger as in the table
  above. The ported code uses the same settings (`tests/fixtures.demo_subset_config`).

#### The small-subset stall: femr reducer bug (fixed)

The first 2-subject attempt hung for 16 minutes with all pool workers asleep on futexes. Cause: femr
0.2.4's tokenizer reducer (`hierarchical_tokenizer.agg_statistics`) merges per-shard `age_stats` over the
first operand's keys only. A meds_reader shard holding none of a filtered subset's subjects returns empty
`age_stats`; when it is reduced first, every shard's age statistics are dropped and the first
`get_time_data` raises `KeyError: 'age'` inside a batching worker, which meds_reader's pool does not
propagate. Fixed by an import-time patch in `src/motor_plus/_femr_runner.py` (union the keys before
merging; values unchanged), guarded by `tests/test_femr_patches.py`. At full scale every shard is
non-empty, so femr_runner's runs are unaffected. With 1 train subject femr's tokenizer is degenerate by
design (every code is in 100% of subjects), which is why the smallest check used 2.

#### Batch-building scaling (measured)

`scripts/measure_batching.py`, femr_runner's 80-subject fit (12,000 vocabulary, 5,174 tasks),
`num_proc=16`:

| Scope | Exact windowing ON (femr_runner HEAD) | OFF (MOTOR+ default) |
|---|---|---|
| subject 10005817 (33,328 events) | 1,764 windows, 255.8 s | 1 window |
| 80-subject demo train split | 58,990 windows; ~105 CPU-min, ≥ 26 min wall (estimate); femr_runner's own `get_batches` did not finish in 45 min | 80 windows, 2 batches, **8.5 s** measured |
| 10-subject tuning split | 4,829 windows, ~6 CPU-min (estimate) | 1 batch, 1.0 s |
| full MIMIC-IV train (~290k subjects) | ~6,400 CPU-hours (estimate; read as order 10^3–10^4) | linear in subjects: ~0.1 s per subject here |

Each exact window re-featurizes the whole timeline before slicing it, so cost ≈ 4.3e-6 s × windows ×
events per subject (fit on 3.1 s / 231 windows, 46.1 s / 799, 255.8 s / 1,764). Scoring is not affected:
`LabeledSubjectTask` creates one label per index row, so held-out batching is sub-second.

Earlier demo attempts (pre-decision, with exact windowing on): full sizes on CPU timed out at step 75 of
918 after 3 h 53 min (each tuning evaluation ~410 s with the 8,192-task head, peak RSS 21 GB); five
reduced-size variants stalled in batch building (most likely the reducer bug, or quadratic batching);
2 train / 1 tuning subjects passed in 40 s once the reducer was patched. Deferred: femr_runner's full
architecture and epoch count on the demo, and any full-data run.

## Review gates

| Gate | Evidence reviewed | Reviewer/approval | Date or reference |
|---|---|---|---|
| Before MIMIC-IV demo | Source fidelity, local/MEDS-DEV results, predicates, demo plan | Approved by the user (run on the shared demo, task `mortality/in_icu/first_24h`) | 2026-10-20; passed on `838568a` (pre-port), not rerun after the port |
| Before full target dataset | Demo result, target-dataset/task/predicate compatibility, access, full-run resources | Pending: the demo gate passed before the port; the port's open questions (seed, seeded femr sampling and ordered reductions, `37a9974`, translator identity location) await review; full-data run not requested | not yet requested |

## Resource measurements

Behavior-scale fixture of `tests/test_primary_behavior.py` (200 train / 40 tuning / 160 held-out
subjects; hidden 64, 2 layers, 4 heads, final layer 32, 10 epochs; exact windowing off), CPU, WSL2 on an
AMD Ryzen 5 7640HS (4 BLAS/OpenMP threads), from the artifacts' own manifests. The steps run inside the
pytest process, so the memory figures include the test process (torch, femr and their imports).

| Environment/command | Wall seconds | Peak tree PSS bytes | Peak tree RSS bytes | GPU bytes |
|---|---:|---:|---:|---:|
| preprocess_data | 0.6 | 1,052,093,440 | 1,110,761,472 | null (CPU) |
| pretrain | 15.0 | 1,026,597,888 | 1,034,739,712 | null (CPU) |
| predict_zero_shot_direct, `signal` (encode + eval.py scoring + decode) | 1.9 | 1,116,061,696 | 6,020,308,992 | null (CPU) |
| predict_zero_shot_direct, `noise` (same backbone) | 1.7 | 1,127,143,424 | 6,024,298,496 | null (CPU) |

`predict`'s RSS counts the 4 forked DataLoader workers (`num_workers=num_proc`, as `eval.py` does) and the
4 meds_reader workers once each, which is why PSS is the comparison value.

## Environment and provenance

- Algorithm commit and dirty state: recorded per artifact by core (`code.git_commit`, `code.dirty`). This
  report is committed on branch `meds-algorithm-port` of florian6973/meds-model-motor-plus (draft PR).
- Dataset/task identifiers: the synthetic fixture (`motor_plus_signal`; tasks `signal`, `noise`); the
  MEDS-DEV MIMIC-IV demo with `mortality/in_icu/first_24h` (pre-port demo gate).
- Dataset, task, and predicate revisions: MEDS-DEV PR #330 head `19a8aa3` for the MEDS-DEV and demo
  gates, including its MIMIC-IV predicates; demo built as MIMIC-IV 3.1:0.1.0, MEDS_transforms 0.6.2,
  MEDS 0.4.1.
- Task-bundle kind (clinical ACES tasks / sampled code-by-horizon tasks) and the commit of the tool that built it: not applicable yet (no full-data run).
- Shared task-bundle identifier/path: not applicable yet.
- Digest of the bundle's task definitions: not applicable yet.
- Cluster checkout commit and job IDs: none.
- Structured-result branch/PR: none yet.
- Dependency/platform/hardware summary:
  - Algorithm environment (local run): Python 3.12.3 on WSL2 Ubuntu 24.04 (x86_64, AMD Ryzen 5 7640HS, 12 threads, 29 GB RAM, CPU only; `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=4`), femr 0.2.4, meds_reader 0.1.16, meds 0.3.3, torch 2.10.0, torch-hawk 0.0.8, xformers 0.0.35, transformers 4.50.3, datasets 5.0.0, accelerate 1.14.0, numpy 1.26.4, polars 1.42.0, pyarrow 24.0.0, meds-algorithm 0.4.0a7.
  - aarch64 wheels for meds_reader, torch_hawk and xformers come from a locally built wheelhouse
    (`UV_FIND_LINKS`); see `docs/GPU_DGX.md` for the GB10 GPU environment used by the pre-port demo gate.
  - Translator environment: meds 0.4.1, es-aces 0.7.3, numpy 2.5.4, polars 1.44.2, aces-relaxations
    0.1.0 (PyPI), and the in-repo aces-to-motor fork (base `0df3ccb`).

## Known limitations

- **Pretraining sees one end-anchored 256-event window per subject** (exact windowing off): most of a
  long history is never trained on (~2.6% retained for a 10,000-event subject). Re-enabling it costs
  batch building quadratic in history length.
- **femr 0.2.4's planning pass** (`37a9974`, unpatched) places that window at the last event and
  under-samples labels relative to `desired_task_fraction`.
- **Trigger-rooted MEDS-DEV tasks rely on the in-repo rebase pre-pass**, which should move to
  aces-relaxations so MOTOR+ and EveryQuery share it.
- **Value-thresholded labels decode as "any measurement"**, a recorded weakening inherent to a
  code-only task head.
- **`label_only` drops every criterion branch.** A criterion sharing codes with the label makes the
  decode wrong for every data distribution.
- **femr 0.2.4 needs `num_proc >= 4`** in `convert_dataset` (`num_proc // 4`); the configuration enforces it.
- **aces-to-motor is an in-repo fork that does not track upstream**; upstream changes must be merged by
  hand.
- **The MEDS-DEV and MIMIC-IV demo gates have not been rerun since the port.**
- **GPU path exercised at test scale only** (`docs/GPU_DGX.md`); the patched xformers capability cap is
  local to that host.
- **Bit-for-bit reproducibility is shown on CPU only.** Every random draw follows the request seed, but
  CUDA kernels are not forced deterministic (no `torch.use_deterministic_algorithms`, which xformers and
  torch_hawk kernels may not support), and scoring uses bf16 autocast on CUDA, so GPU reruns can differ in
  floating point. Label draws also depend on `pretrain.num_proc` (the batch-part layout).
