# MOTOR+

MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only ACES task
from its pre-training time-to-event head, through
[aces-to-motor](https://github.com/McDermottHealthAI/aces-to-motor)'s reduction, with no task-specific
training.

| Step | What runs | Where |
|---|---|---|
| `preprocess_data`, `pretrain` | MOTOR on FEMR, ported from [femr_runner](https://github.com/gkondas/femr_runner) @ `0890ff2` (`meds_reader_convert.sh`, `flat_ont.py`, `train.py`) with its configuration as defaults; a femr_runner checkpoint can be adopted | algorithm environment |
| `predict_zero_shot_direct` | aces-to-motor **encode** (task + label-blind index -> query), femr_runner `eval.py` scoring (MOTOR's pre-training head -> `hazards.npz`), aces-to-motor **decode** -> predictions, with the bundle and `relaxations.yaml` published next to them | translator env, algorithm env, translator env |

Profile: **`zero_shot_direct`**. MOTOR answers the query directly (hazards); it generates no futures.

**One deviation from femr_runner HEAD: exact windowing is off by default.** Pretraining uses femr's
own one end-anchored 256-event window per subject instead of femr_runner's `needs_exact` patch, whose
batch building is quadratic in history length (operator decision, 2026-10-21). Re-enable it with
`{"pretrain": {"exact_windowing": true}}` in the configuration file. Rationale, cost measurements and what
is lost: [`IMPLEMENTATION_REPORT.md`](IMPLEMENTATION_REPORT.md#deviation-from-femr_runner-head-exact-windowing-disabled).

**aces-to-motor is an in-repo fork** (`src/motor_plus/aces_to_motor/`, base McDermottHealthAI/aces-to-motor
@ `0df3ccb`, MIT; `PROVENANCE.md` there lists the local changes). It is maintained here and does not
track upstream.

**Two environments.** aces-to-motor runs on `aces-relaxations==0.1.0` and ACES (`es-aces>=0.7.3`), which
need `meds>=0.4`, while femr 0.2.4 (every femr release) and `meds_reader` 0.1.16 pin `meds==0.3.3`, so no
single environment exists. `motor_plus._translator` provisions a separate pinned environment from
`src/motor_plus/translator_env/requirements.lock` (all from PyPI) plus the in-repo fork, with `uv`, on first
use, cached under `~/.cache/motor_plus/` (`MOTOR_PLUS_TRANSLATOR_ENV` overrides it). Both ship in the
wheel, so a PyPI installation can build it; the first `predict_zero_shot_direct` needs access to the package
index. The two environments exchange only files. The fork's own tests run in the translator environment
(`tests/test_aces_to_motor_suite.py`).

```bash
# aarch64 hosts: point UV_FIND_LINKS at locally built meds_reader/torch_hawk/xformers wheels
uv sync --extra test
echo '{"pretrain": {"n_layers": 2}}' > config.json   # optional overrides of femr_runner's defaults
uv run motor-plus preprocess_data external_meds_dir=<meds> external_predicates_file=<predicates> output_data_dir=run/data config_file=config.json
uv run motor-plus pretrain input_data_dir=run/data output_pretrained_algorithm_dir=run/pretrained config_file=config.json
#   or adopt a femr_runner checkpoint: {"pretrain": {"adopt_motor_model_dir": ..., "adopt_checkpoint_dir": ...}}
uv run motor-plus predict_zero_shot_direct input_data_dir=run/data input_pretrained_algorithm_dir=run/pretrained \
  external_index_dir=<index> splits=[held_out] external_task_criteria_file=task.yaml \
  external_predicates_file=<predicates> output_predictions_dir=run/predictions/<task> config_file=config.json
#   add external_evaluation_labels_dir=<labels> to have core attach evaluation labels to the predictions
```

All three steps must use the same configuration: core refuses a pretrained artifact whose recorded
configuration differs from the predicting one.

**GPU (DGX, NVIDIA GB10 / aarch64):** a host-local `.venv-gpu` with `torch 2.10.0+cu130` and a patched
xformers 0.0.35 build; exact recipe and verification in [`docs/GPU_DGX.md`](docs/GPU_DGX.md).

The rest of this README is the template's.

## Python API and named command

The implementation is `src/motor_plus/motor_plus.py`, with configuration in `config.py`.
Both concrete classes are public package exports:

```python
from motor_plus import MOTORPlus, MOTORPlusConfig

algorithm = MOTORPlus(MOTORPlusConfig())
```

Run typed requests through `meds_algorithm.StepRunner.run(...)` so validation, measurements and
publication apply. Calling an implementation method directly bypasses that execution contract.
After installation, the algorithm's own `motor-plus` command runs the CLI:

```bash
motor-plus commands --profile zero_shot_direct
```

MOTOR+ (zero-shot MOTOR via aces-to-motor) implemented against the MEDS algorithm contract.

This repository declares the **`zero_shot_direct`** profiles under version 4 of the minimal MEDS algorithm
contract. The contract standardizes MEDS input, command meanings and arguments, artifact envelopes,
final predictions, measurements, MEDS-DEV packaging, and operational interfaces. The algorithm owns every
computational choice and every intermediate payload.

## Algorithm profile commands

- `zero_shot_direct`: `preprocess_data → pretrain → predict_zero_shot_direct`

```bash
motor-plus profiles
motor-plus commands --profile zero_shot_direct
motor-plus <step> --profile <profile> key=value ...
```

Each profile has `algorithms/<profile>/model.yaml`. Multiple profiles share one Python package and one
registry; select one explicitly for each run. `STUB_PROFILES` tracks implementation status separately.
Read [Software contract](SPEC.md) for exact class responsibilities and step inputs.

Intermediate artifacts may be tensors, files, databases, external-system references, or any other
implementation-owned representation. Generic tests inspect only their `manifest.yaml` envelopes. They
must not assume batches, Lightning, PyTorch, Parquet intermediate data, or iteration order.

## Profile runner (prototype)

Install `uv sync --extra orchestration --extra test`, then fill the input paths and new output directory
in `configs/runs/run.yaml`. Algorithm settings belong under `algorithm`; core validates them using
this repository's concrete Config class.

```bash
uv run motor-plus run --dry-run
uv run motor-plus run execution=local
# Use a NEW output_dir and configure your cluster's resources before submission:
uv run motor-plus run execution=slurm output_dir=/runs/new-cluster-run
```

A dry run prints all resolved arguments, paths, configuration and resources without writing files or
submitting jobs. Local execution uses fresh subprocesses; Submitit submits separate dependent SLURM
jobs. See the [shared runner guide](https://meds-algorithm.readthedocs.io/en/latest/running/#profile-runner-prototype)
for stage subsets, artifact reuse, resource configuration and prototype limitations. The existing
per-step CLI and shell launcher remain available for comparison. This prototype does not implement
Hydra multirun, multi-node training or checkpoint/resume.

## Publishing this algorithm

Follow [the release guide](RELEASING.md) for package metadata, one-time PyPI Trusted Publisher setup,
installed-wheel checks, and version-tag publication. All profiles ship in the `meds-algorithm-motor-plus`
distribution. Tests run in CI; publishing is an explicit workflow dispatch after implementation.

## Inputs and predicates

- `external_meds_dir` is the standard MEDS dataset boundary.
- `external_index_dir` supplies only `(subject_id, prediction_time)` to inference and scoring.
- `external_labels_dir` supplies permitted training targets or explicit in-context examples.
- `external_evaluation_labels_dir`, when supplied, is used only to attach truth after scores are fixed.
- `external_predicates_file` supplies dataset-specific predicates when useful. For MIMIC-IV, reuse the
  predicates from MEDS-DEV. This repository decides whether and how to interpret them.

A command that consumes predicates records their absolute path and SHA-256 digest in its manifest.
Predicates do not imply a standard feature representation.

## Implementing the algorithm

Read [AGENTS.md](AGENTS.md), [SPEC.md](SPEC.md), and
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) completely before changing implementation
files. The implementation source recorded when this repository was generated is:

```text
https://github.com/gkondas/femr_runner, https://github.com/McDermottHealthAI/aces-to-motor, https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
```

The algorithm-owned surface is `src/motor_plus/motor_plus.py` (the typed algorithm), `src/motor_plus/config.py`
(its immutable configuration), `algorithms/<profile>/model.yaml`, and
`tests/e2e.py`. Implement the selected profile methods, define exact intermediate compatibility checks in
`validate_inputs`,
finalize MEDS-DEV command strings, and complete the report. Remove a profile from `STUB_PROFILES` only after it runs end to end. Complete every declared profile.

For each generated test and its purpose, read [the test guide](docs/TESTING.md).

## Configuration and execution ownership

Declare typed fields/defaults in `MOTORPlusConfig`, with `validate()` for constraints. Pass
`config_file=/path/config.yaml` to a step for a JSON/YAML values mapping; unknown fields fail. Core saves
the complete resolved config and original typed request as `config.json` and `request.json` in each
published artifact. These JSON envelopes can be reloaded with the corresponding explicit classes.

Algorithm methods receive typed requests, write payloads into `request.output.directory` (staging), and
return `PayloadMetadata`. `create_repository().run(...)` constructs a fresh algorithm and delegates to
core's runner. It owns measurements, prediction validation, optional post-score truth attachment,
metadata and publication. Never publish from inside algorithm methods or write the reserved metadata files.
Reopen fitted artifacts on each step. Test config/request round trips and execution in a fresh process.

## Verification

```bash
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

- The default suite runs the local end-to-end adapter and contract tests.
- `meds_dev` registers `algorithms/<profile>/model.yaml`, installs this repository from `requirements.txt` in an isolated
  environment, and executes MEDS-DEV's real command slots.
- `real_data` runs the full selected algorithm profile on the MEDS-DEV MIMIC-IV demo, the pinned
  `mortality/in_icu/first_24h` task, and MEDS-DEV's
  MIMIC predicates. Set `MEDS_DEMO_DIR` to reuse an existing demo and `MEDS_DEV_DIR` to reuse a checkout.

Automatic provisioning pins MEDS-DEV PR #330's tested commit, which has the `{predicates_path}`
passthrough (PR #325) and the
`{task_criteria_path}` passthrough this zero-shot algorithm needs. Set `MEDS_DEV_REF` to use another
revision containing those capabilities. A checkout supplied through `MEDS_DEV_DIR` is checked and fails
clearly if it cannot populate them.

Both integration tiers explicitly `algorithm_stub`-skip until implementation is complete. A completed port
must have zero `algorithm_stub` skips and must account for every other skip using `-rs` output.

These commands are gates, not an unordered checklist. Follow the canonical staged workflow in
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): local, MEDS-DEV, pre-demo report and human
review, MIMIC-IV demo, demo report and human review, authorized full-data run, then final report and GitHub
synchronization. Full-data cluster jobs run only from a clean, pushed commit and use the reviewed shared
task bundle for the selected dataset (for example, MIMIC-IV or NWICU in MEDS format), built upstream from
clinical ACES tasks or randomly sampled code-by-horizon tasks. The provided `real_data` test remains the MIMIC-IV demo regardless of that choice.

Final predictions must conform to MEDS evaluation, contain unique `(subject_id, prediction_time)` keys,
and exactly cover the requested evaluation index. Tests compare the actual key sets; self-reported manifest
counts are not accepted as evidence. Row order is never an association mechanism.

## Measurements

Every command manifest records monotonic wall time and sampled live process-tree memory. On Linux, peak
PSS from `/proc/*/smaps_rollup` is the primary comparison metric; aggregate RSS is retained as a
diagnostic. The measurement method and sampling interval are explicit. GPU measurements and SLURM
`MaxRSS`, when available, are separate metrics. Missing measurements are `null`; observed zero is `0`.
Time and memory are evidence, not portable test thresholds.

## Cluster execution and GitHub communication

```bash
$EDITOR slurm/config.sh
PROFILE=zero_shot_direct ./slurm/submit.sh --dry-run
PROFILE=zero_shot_direct ./slurm/submit.sh
scripts/github-sync.sh <run-id>
```

SLURM follows the selected algorithm profile and chains stages by successful dependencies. Structured evidence belongs
under `runs/<run-id>/`; raw logs, datasets, checkpoints, and credentials do not. GitHub synchronization
pushes a `runs/motor_plus/<run-id>` branch and optionally opens a draft PR. A failed push leaves the
result committed and recoverable locally.
