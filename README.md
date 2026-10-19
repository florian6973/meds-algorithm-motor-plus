# MOTOR+

MOTOR used **zero-shot**: one pre-trained MOTOR backbone answers an arbitrary future-only ACES task
from its pre-training time-to-event head, through
[aces-to-motor](https://github.com/McDermottHealthAI/aces-to-motor)'s reduction, with no task-specific
training.

| Stage | What runs | Where |
|---|---|---|
| `preprocess_data`, `pretrain` | MOTOR on FEMR, vendored from [meds-model-motor](https://github.com/florian6973/meds-model-motor) @ `ce686d0` | model environment |
| `infer` | aces-to-motor **encode** (task + label-blind index -> query), then the hazards runner (MOTOR's pre-training head -> `hazards.npz`), plus `relaxations.yaml` | translator env, then model env |
| `predict` | semantics-digest check, aces-to-motor **decode** -> MEDS-evaluation predictions | translator env |

**Two environments.** aces-to-motor needs `meds 0.4`, while FEMR and `meds_reader` pin `meds 0.3.3`. So
`motor_plus.translator` provisions aces-to-motor in its own pinned environment
(`src/motor_plus/translator_env/requirements.lock`, built with `uv` on first use, cached under
`~/.cache/motor_plus/`), and the two exchange only files. See `IMPLEMENTATION_REPORT.md`.

```bash
# aarch64 hosts: point UV_FIND_LINKS / MOTOR_WHEELHOUSE at locally built meds_reader/torch_hawk/xformers wheels
uv venv --python 3.12 && uv pip install -e ".[test]"
meds-model infer input_data_dir=... input_pretrained_model_dir=... external_labels_dir=... \
  external_task_criteria_file=task.yaml external_predicates_file=predicates.yaml splits=[held_out] \
  output_inference_subdir=inference/<task>
```

The rest of this README is the template's.

This repository implements the **`zero_shot_materialized`** model profile under version 2 of the minimal MEDS model
contract. The contract standardizes MEDS input, command meanings and arguments, artifact envelopes,
final predictions, measurements, MEDS-DEV packaging, and operational interfaces. The model owns every
computational choice and every intermediate payload.

## Model profile commands

```text
preprocess_data -> pretrain -> infer -> predict
```

```bash
meds-model commands
meds-model <command> key=value ...
```

Intermediate artifacts may be tensors, files, databases, external-system references, or any other
implementation-owned representation. Generic tests inspect only their `manifest.yaml` envelopes. They
must not assume batches, Lightning, PyTorch, Parquet intermediate data, or iteration order.

## Inputs and predicates

- `external_meds_dir` is the standard MEDS dataset boundary.
- `external_labels_dir` supplies task prediction times and training labels where the model profile needs them.
- `external_predicates_file` supplies dataset-specific predicates when useful. For MIMIC-IV, reuse the
  predicates from MEDS-DEV. This repository decides whether and how to interpret them.

A command that consumes predicates records their absolute path and SHA-256 digest in its manifest.
Predicates do not imply a standard feature representation.

## Implementing the model

Read [AGENTS.md](AGENTS.md), [SPEC.md](SPEC.md), and
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md) completely before changing implementation
files. The implementation source recorded when this repository was generated is:

```text
https://github.com/gkondas/femr_runner, https://github.com/McDermottHealthAI/aces-to-motor, https://github.com/florian6973/meds-model-motor (preprocess/pretrain), https://proceedings.iclr.cc/paper_files/paper/2024/hash/b36554b97da741b1c48c9de05c73993e-Abstract-Conference.html
```

The model-owned surface is `src/motor_plus/commands.py`, command configuration, `model.yaml`, and
`tests/e2e.py`. Implement every registered command, define exact intermediate compatibility checks,
finalize MEDS-DEV command strings, and complete the report. Keep `IS_STUB = True` until the actual model profile
runs end to end.

## Verification

```bash
uv run pytest -rs
uv run pytest -m meds_dev -rs
uv run pytest -m real_data -rs
```

- The default suite runs the local end-to-end adapter and contract tests.
- `meds_dev` registers `model.yaml`, installs this repository from `requirements.txt` in an isolated
  environment, and executes MEDS-DEV's real command slots.
- `real_data` runs the full selected model profile on the MEDS-DEV MIMIC-IV demo, the pinned
  `mortality/in_icu/first_24h` task, and MEDS-DEV's
  MIMIC predicates. Set `MEDS_DEMO_DIR` to reuse an existing demo and `MEDS_DEV_DIR` to reuse a checkout.

Automatic provisioning pins MEDS-DEV PR #330's tested commit, which has the `{predicates_path}`
passthrough (PR #325) and the
`{task_criteria_path}` passthrough this zero-shot model needs. Set `MEDS_DEV_REF` to use another
revision containing those capabilities. A checkout supplied through `MEDS_DEV_DIR` is checked and fails
clearly if it cannot populate them.

Both integration tiers explicitly `model_stub`-skip until implementation is complete. A completed port
must have zero `model_stub` skips and must account for every other skip using `-rs` output.

These commands are gates, not an unordered checklist. Follow the canonical staged workflow in
[docs/IMPLEMENTATION_GUIDE.md](docs/IMPLEMENTATION_GUIDE.md): local, MEDS-DEV, pre-demo report and human
review, MIMIC-IV demo, demo report and human review, authorized full-data run, then final report and GitHub
synchronization. Full-data cluster jobs run only from a clean, pushed commit and use the reviewed shared
`work/` task bundle produced by `meds-task-selection` for the selected dataset (for example, MIMIC-IV or
NWICU in MEDS format). The provided `real_data` test remains the MIMIC-IV demo regardless of that choice.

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
./slurm/submit.sh --dry-run
./slurm/submit.sh
scripts/github-sync.sh <run-id>
```

SLURM follows the selected model profile and chains stages by successful dependencies. Structured evidence belongs
under `runs/<run-id>/`; raw logs, datasets, checkpoints, and credentials do not. GitHub synchronization
pushes a `runs/motor_plus/<run-id>` branch and optionally opens a draft PR. A failed push leaves the
result committed and recoverable locally.
