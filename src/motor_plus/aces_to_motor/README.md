# aces-to-motor

[![Python 3.12+](https://img.shields.io/badge/-Python_3.12+-blue?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![PyPI - Version](https://img.shields.io/pypi/v/aces-to-motor)](https://pypi.org/project/aces-to-motor/)
[![Tests](https://github.com/McDermottHealthAI/aces-to-motor/actions/workflows/tests.yaml/badge.svg)](https://github.com/McDermottHealthAI/aces-to-motor/actions/workflows/tests.yaml)
[![Code Quality](https://github.com/McDermottHealthAI/aces-to-motor/actions/workflows/code-quality-main.yaml/badge.svg)](https://github.com/McDermottHealthAI/aces-to-motor/actions/workflows/code-quality-main.yaml)
[![Contributors](https://img.shields.io/github/contributors/McDermottHealthAI/aces-to-motor.svg)](https://github.com/McDermottHealthAI/aces-to-motor/graphs/contributors)
[![Pull Requests](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/McDermottHealthAI/aces-to-motor/pulls)
[![License](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](LICENSE)

Convert future-only [ACES](https://eventstreamaces.readthedocs.io/) task configurations into
[MOTOR](https://arxiv.org/abs/2301.03150) time-to-event queries, and decode MOTOR inference outputs into
[`meds-evaluation`](https://github.com/kamilest/meds-evaluation)-style predictions.

This is one of a family of ACES-to-model converters that share the same input API and rely on
[`aces-relaxations`](https://github.com/McDermottHealthAI/aces-relaxations) to bring an arbitrary
future-only ACES task into each model's reduced query language.

## Quick start

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management. To get set up:

```bash
git clone https://github.com/McDermottHealthAI/aces-to-motor.git
cd aces-to-motor
uv sync
uv run pre-commit install
```

Run the tests:

```bash
uv run pytest -v
```

See [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the full development guide.

## The three-step workflow

```text
encode (this package)  ->  MOTOR inference (your model's environment)  ->  decode (this package)
```

### 1. `encode`: task + model + index → query bundle

```python
from aces.config import TaskExtractorConfig
import polars as pl
from aces_to_motor import ModelSpec, encode

task_cfg = TaskExtractorConfig.load("task.yaml", "predicates.yaml")
model = ModelSpec.from_dir("/path/to/trained/model")
index_df = pl.read_parquet("index.parquet")  # subject_id, prediction_time[, boolean_value]

encoded = encode(task_cfg, model, index_df)
encoded.write("/path/to/bundle")
```

The bundle directory contains:

| File                    | Contents                                                                    |
| ----------------------- | --------------------------------------------------------------------------- |
| `index.parquet`         | The validated index rows.                                                   |
| `query.json`            | The MOTOR query: window form, resolved code-set expressions, needed codes.  |
| `task_tree.txt`         | The normalized task rendered as a window tree.                              |
| `relaxation_report.md`  | The decoded quantity and **every assumption** the reduction made.           |
| `metadata.json`         | Model dir, row count, label flag, required codes, marginal flag.            |
| `inference_command.sh`  | The rendered inference command (from the model's metadata template).        |

### 2. MOTOR inference: bundle → `hazards.npz`

Inference is owned by the model's own environment, not this package. Any runner satisfying the
contract works; it reads `index.parquet` + `query.json` and writes `hazards.npz` into the bundle:

| Array                | Shape      | Meaning                                                                |
| -------------------- | ---------- | ---------------------------------------------------------------------- |
| `subject_id`         | `(N,)`     | Row identity (paired with `prediction_time_us`).                        |
| `prediction_time_us` | `(N,)`     | Microseconds-since-epoch prediction times.                              |
| `bin_edges_s`        | `(B + 1,)` | Time-bin edges in seconds since the prediction time; last may be `inf`. |
| `rates`              | `(N, C, B)`| Per-second base-e hazard rates for the requested codes, in order.       |
| `codes`              | `(C,)`     | The code column order (must cover `query.json`'s `codes`).              |
| `marginal_t_s`       | `(K,)`     | Only when `needs_marginal`: mean-CDF grid times.                        |
| `marginal_mean_F`    | `(N, K)`   | Mean first-occurrence CDF over the model's full task vocabulary.        |
| `marginal_F_inf`     | `(N,)`     | Its `t -> inf` limit.                                                   |

For FEMR-based MOTOR models, MOTOR's `time_dependent_logits` are base-2 log-hazards per second, so
`rates = 2**logits`. A model directory should carry a `metadata.json` with `vocabulary` (the task-head
codes — the only codes with inferable probabilities) and an `inference_command_template` with
`{bundle_dir}` / `{model_dir}` placeholders, so `encode` can render the exact command.

### 3. `decode`: bundle (with `hazards.npz`) → predictions

```python
from aces_to_motor import decode

predictions = decode("/path/to/bundle", index_df, threshold=0.5)
```

Returns the index with `predicted_boolean_probability` / `predicted_boolean_value` appended (the
[`meds-evaluation`](https://github.com/kamilest/meds-evaluation) schema). Every index row must be
scored exactly once.

### CLIs

```bash
ACES_to_MOTOR_encode task.criteria_fp=task.yaml model_dir=/path/to/model \
    index_fp=index.parquet output_dir=/path/to/bundle

ACES_to_MOTOR_decode inference_output_fp=/path/to/bundle \
    index_fp=/path/to/bundle/index.parquet output_fp=predictions.parquet
```

Both are [Hydra](https://hydra.cc/) applications; see [`configs/encode.yaml`](src/aces_to_motor/configs/encode.yaml)
and [`configs/decode.yaml`](src/aces_to_motor/configs/decode.yaml).

## The MOTOR relaxation pipeline

MOTOR predicts, per code in its task vocabulary, a piecewise-exponential distribution over the time
until that code next occurs, conditioned on history up to the prediction time — and nothing else. Its
query language is compositions of those per-code marginals. The encode step therefore applies a
**fixed** sequence of reductions (they are the assumptions MOTOR forces, not options):

0. **Prediction-time rebase** (`rebase.load_task_config`, label-preserving): MEDS-DEV tasks often
   root criteria windows at the trigger (`gap: start: trigger, end: start + 48h`) while predicting at
   `trigger + 24h`, which aces-relaxations rejects as not guaranteeably future-only. Each such window
   is re-anchored on the prediction time with the same end, keeping only its *never* constraints;
   on every row the original task extracts, ACES gives the same label (`tests/test_rebase.py`). Ported
   from the EveryQuery translator; it is model-independent and should move to aces-relaxations.
1. **Vocabulary restriction** (`aces_to_motor.vocabulary.restrict_to_vocabulary`, moved here from aces-relaxations): every plain predicate is rewritten into the
   task-vocabulary codes it matches. A predicate matching none becomes the *marginal* sentinel,
   decoded as "behaves like a uniformly drawn in-vocabulary code" (its CDF is the vocabulary-mean
   CDF).
2. **Normalization** (`normalize`): the task is re-rooted at the prediction time and separated into
   the label branch and condition branches.
3. **Conditional independence** (`label_only`): every condition branch — inclusion/exclusion
   criteria, and the realizability requirements of event-bounded windows — is dropped. MOTOR's
   per-code marginals cannot condition on other codes' outcomes.
4. **TTE stationarity** (`last_link_target`): the label window is promoted to start at the prediction
   time, discarding the intermediate windows of the label branch, on the assumption that the model's
   prediction *now* stands in for the prediction it would make at the label window's true start. The
   label window keeps its own extent (a 29-day window formerly anchored at discharge becomes a 29-day
   window anchored now; the discarded windows' time is gone).

The result is a single target window — fixed-duration, event-bounded, or to-record-end — over a label
expression, translated into `query.json`. Everything probabilistic happens at **decode**:

- a leaf over code set `S`: `F_S(t) = 1 - exp(-sum of cumulative hazards)` (summed hazards — an `or`
  over codes stays piecewise-exponential);
- `or` / `and` over sub-expressions: `1 - prod(1 - F_j)` / `prod(F_j)` under independence (ACES `and`
  matches single *timestamps* satisfying every part; the decode weakens this to "every part occurs
  somewhere in the window");
- a fixed-duration window evaluates the label CDF at the duration; a to-record-end window takes the
  `t -> inf` limit;
- an event-bounded window evaluates `E[F_label(T_bound)]` over the bound's first-occurrence time —
  by deterministic quantile averaging when the bound is a single code set (or single marginal), and
  by recursive min/max Monte Carlo for structurally mixed bounds. Rows whose bound never occurs (which
  ACES would drop) are decoded with the window extended to infinity.

Every reduction the encode step performs is recorded in the bundle's `relaxation_report.md`.

> [!IMPORTANT]
> The event-bounded expectation is computed exactly (to quadrature / MC precision), but exactness here
> is *relative to the independence-approximated quantity*: the true joint law of the label and bound
> times is not expressible from MOTOR's marginals, so both the closed-form and sampled decodes are
> approximations of the original ACES task.

## What the relaxation changes — and when it is provably wrong

[`docs/relaxation_examples.md`](docs/relaxation_examples.md) constructs synthetic patients that the
original and relaxed tasks label differently, one per assumption (verified against ACES itself in the
doctests). Two structural facts deserve emphasis:

- **A constraint sharing codes with the label cannot be independent of it.** A task whose gap window
  *forbids* the label code, or whose inclusion criterion *requires* it, is distorted by step 3 for
  every possible data distribution (in the inclusion case the true conditional label is
  deterministically 1 while the decode returns the unconditional probability). The
  `relaxation_report.md` shows the dropped branch; inspect it before trusting such a task.
- **Same-timestamp conjunctions weaken to within-window conjunctions.** For `and` predicates over
  codes that never co-occur at a timestamp, the original prevalence is ~0 while the decoded
  probability can be large.

Known sharper alternatives deliberately not taken here (roadmap): a label-coupled *exclusion*
constraint ("no label code in the gap") composed with a fixed-horizon label window is exactly
expressible from first-occurrence CDFs as the difference `F(gap + window) - F(gap)`; honoring it
would require breaking the fixed pipeline's "drop all branches" rule with a special case.

## Repository management

This repository lives within the
[McDermottHealthAI](https://github.com/McDermottHealthAI) GitHub organization, which sets default
issue labels that propagate to new repos. All changes to `main` go through pull requests; see the
"Pull Request Workflow" section of [`CONTRIBUTORS.md`](CONTRIBUTORS.md) for the expected flow.
Versioning follows semantic versioning, managed through `git` tags (e.g., `git tag 0.0.1`) —
`setuptools-scm` reads the tag and stamps the package version automatically.
