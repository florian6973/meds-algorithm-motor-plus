"""A small MEDS cohort and ACES tasks that zero-shot MOTOR can actually be asked about.

FEMR imposes structural requirements a generic MEDS fixture does not have to meet, and each is a
silent failure rather than an error when missing:

* **A birth event per subject** (`femr.pat_utils.get_subject_birthdate` raises without one).
* **One event per day.** Batching deduplicates codes within a day and the MOTOR prefit skips any
  event dated the same day as the next one; a cohort that piles events onto one day produces an empty
  prefit.
* **Codes that recur within a subject**, or the prefit's time bins have nothing to take percentiles of.
* **No code in every subject.** A universal code has zero entropy and leaves the vocabulary.

What changes is the signal. A zero-shot model is never fitted to a label, so the signal has to be
something MOTOR's *pre-training* objective -- time to the next occurrence of each code -- can learn:

* `SIGNAL//POS` recurs every 2-6 days through the *whole* timeline of half the subjects, before and
  after the prediction time, and never occurs in the other half. Whether it occurs in the 30 days after
  the prediction time is therefore predictable from whether it occurred before. The signal task asks
  exactly that.
* `NOISE//EVENT` occurs on each odd day with the same probability in every subject, so its future is
  independent of its past. The noise task asks whether it occurs in the next 30 days; no model can rank
  that, which makes it the negative control. No label is used to construct either result.

Signal and noise days are disjoint (even vs odd day offsets), so the noise rate is identical in both
groups -- a positive subject does not have fewer noise days because its signal days took them.

Labels are computed here, by the task's definition, standing in for the upstream ACES extraction that
builds the cohort in real use (SPEC section 2.2). The model never reads them; the tests do.
"""

from __future__ import annotations

import json
import os
import random
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl

BIRTH_CODE = "MEDS_BIRTH"
SIGNAL_CODE = "SIGNAL//POS"
NOISE_CODE = "NOISE//EVENT"
ANCHOR_CODE = "VISIT//ANCHOR"
BACKGROUND_CODES = [f"BG//{index}" for index in range(10)]

SIGNAL_HORIZON_DAYS = 30
NOISE_HORIZON_DAYS = 30
NOISE_PROBABILITY = 0.02

PREDICATES_YAML = f"""predicates:
  anchor:
    code: {ANCHOR_CODE}
  signal:
    code: {SIGNAL_CODE}
  noise:
    code: {NOISE_CODE}
"""


def task_yaml(label: str, horizon_days: int) -> str:
    """A future-only ACES task: does `label` occur within `horizon_days` after the anchor visit?"""
    return f"""predicates:
  anchor:
    code: {ANCHOR_CODE}
  {label}:
    code: {SIGNAL_CODE if label == "signal" else NOISE_CODE}
trigger: anchor
windows:
  input:
    start: null
    end: trigger
    start_inclusive: true
    end_inclusive: true
    index_timestamp: end
  target:
    start: input.end
    end: start + {horizon_days}d
    start_inclusive: false
    end_inclusive: true
    label: {label}
"""


def build_zero_shot_dataset(
    root: Path,
    *,
    n_train: int = 48,
    n_tuning: int = 12,
    n_held_out: int = 24,
    history_days: tuple[int, int] = (60, 120),
    future_days: int = 60,
    seed: int = 0,
) -> Path:
    """Write the MEDS dataset, both ACES tasks, a predicates file, and both tasks' label indices.

    Layout: `data/<split>/0.parquet`, `metadata/{codes,subject_splits}.parquet`,
    `metadata/dataset.json`, `tasks/{signal,noise}.yaml`, `predicates.yaml`, and
    `task_labels/{signal,noise}/<split>.parquet`.
    """
    root = Path(root)
    rng = random.Random(seed)
    split_sizes = {"train": n_train, "tuning": n_tuning, "held_out": n_held_out}
    epoch = datetime(2010, 1, 1)
    subject_splits: list[dict] = []
    labels: dict[str, dict[str, list[dict]]] = {"signal": {}, "noise": {}}
    subject_id = 1

    for split, size in split_sizes.items():
        events: list[dict] = []
        for name in labels:
            labels[name][split] = []
        for _ in range(size):
            carries_signal = rng.random() < 0.5
            birth = epoch - timedelta(days=rng.randrange(40 * 365, 70 * 365))
            start = epoch + timedelta(days=2 * rng.randrange(100))
            history = 2 * (rng.randint(*history_days) // 2)
            span = history + future_days
            pool = rng.sample(BACKGROUND_CODES, 6)

            signal_days: set[int] = set()
            if carries_signal:
                day = 2 * rng.randrange(3)
                while day < span:
                    signal_days.add(day)
                    day += rng.choice((2, 4, 6))
            noise_days = {day for day in range(1, span, 2) if rng.random() < NOISE_PROBABILITY}

            events.append({"subject_id": subject_id, "time": birth, "code": BIRTH_CODE})
            timeline: list[tuple[datetime, str]] = []
            for day in range(span):
                if day in signal_days:
                    code = SIGNAL_CODE
                elif day in noise_days:
                    code = NOISE_CODE
                elif rng.random() < 0.5:
                    code = rng.choice(pool)
                else:
                    continue
                timeline.append((start + timedelta(days=day), code))
            # The anchor is the prediction time: midday of the last history day, after that day's own
            # event (which sits at midnight).
            prediction_time = start + timedelta(days=history - 1, hours=12)
            timeline.append((prediction_time, ANCHOR_CODE))
            events.extend({"subject_id": subject_id, "time": when, "code": code} for when, code in timeline)

            for name, code, horizon in (
                ("signal", SIGNAL_CODE, SIGNAL_HORIZON_DAYS),
                ("noise", NOISE_CODE, NOISE_HORIZON_DAYS),
            ):
                end = prediction_time + timedelta(days=horizon)
                positive = any(c == code and prediction_time < when <= end for when, c in timeline)
                labels[name][split].append(
                    {"subject_id": subject_id, "prediction_time": prediction_time, "boolean_value": positive}
                )
            subject_splits.append({"subject_id": subject_id, "split": split})
            subject_id += 1

        data_dir = root / "data" / split
        data_dir.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(events).with_columns(
            pl.col("subject_id").cast(pl.Int64),
            pl.col("time").cast(pl.Datetime("us")),
            pl.col("code").cast(pl.String),
            pl.lit(None, dtype=pl.Float32).alias("numeric_value"),
        ).sort("subject_id", "time").write_parquet(data_dir / "0.parquet")

    for name, by_split in labels.items():
        directory = root / "task_labels" / name
        directory.mkdir(parents=True, exist_ok=True)
        for split, rows in by_split.items():
            pl.DataFrame(rows).with_columns(
                pl.col("subject_id").cast(pl.Int64),
                pl.col("prediction_time").cast(pl.Datetime("us")),
                pl.col("boolean_value").cast(pl.Boolean),
            ).write_parquet(directory / f"{split}.parquet")

    tasks = root / "tasks"
    tasks.mkdir(parents=True, exist_ok=True)
    (tasks / "signal.yaml").write_text(task_yaml("signal", SIGNAL_HORIZON_DAYS))
    (tasks / "noise.yaml").write_text(task_yaml("noise", NOISE_HORIZON_DAYS))
    (root / "predicates.yaml").write_text(PREDICATES_YAML)

    metadata = root / "metadata"
    metadata.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"code": [BIRTH_CODE, SIGNAL_CODE, NOISE_CODE, ANCHOR_CODE, *BACKGROUND_CODES]}).write_parquet(
        metadata / "codes.parquet"
    )
    pl.DataFrame(subject_splits).with_columns(pl.col("subject_id").cast(pl.Int64)).write_parquet(
        metadata / "subject_splits.parquet"
    )
    (metadata / "dataset.json").write_text(
        json.dumps({"dataset_name": "motor_plus_signal", "dataset_version": "1", "meds_version": "0.3.3"})
    )
    return root


def tiny_settings() -> dict[str, object]:
    """Explicit test-scale overrides of femr_runner's configuration (its values stay the defaults).

    Only sizes shrink: vocabulary, task head, window, architecture, steps. The window is 512 // 8 = 64
    events in both `pretrain` and `predict` (which enforces parity). `num_proc` stays at 4: femr 0.2.4's
    `convert_dataset` hands `num_proc // 4` to `datasets`, and anything below 4 becomes
    `multiprocess.Pool(0)`. CPU throughout, so the suite exercises nothing CUDA-specific.
    """
    return {
        "preprocess.convert_num_threads": 1,
        "pretrain.vocab_size": 64,
        "pretrain.num_tasks": 16,
        "pretrain.num_bins": 4,
        "pretrain.final_layer_size": 8,
        "pretrain.task_min_fraction": 1e-6,
        "pretrain.tokens_per_batch": 512,
        "pretrain.min_subjects_per_batch": 8,
        "pretrain.num_proc": 4,
        "pretrain.db_num_threads": 1,
        "pretrain.n_layers": 2,
        "pretrain.hidden_size": 32,
        "pretrain.intermediate_size": 64,
        "pretrain.n_heads": 2,
        "pretrain.attention_width": 16,
        "pretrain.num_train_epochs": 1.0,
        "pretrain.eval_steps": 5,
        "pretrain.save_steps": 5,
        "pretrain.logging_steps": 5,
        "pretrain.early_stopping_patience": 3,
        "pretrain.dataloader_num_workers": 0,
        "pretrain.device": "cpu",
        "predict.tokens_per_batch": 512,
        "predict.min_subjects_per_batch": 8,
        "predict.num_proc": 4,
        "predict.device": "cpu",
    }


def demo_settings() -> dict[str, object]:
    """MEDS-DEV MIMIC-IV demo: femr_runner's batching (16384 / 64, a 256-event window) and tokenizer
    and task-head sizes, with a small architecture and a step budget, so it stays a smoke test."""
    settings = dict(tiny_settings())
    for key in list(settings):
        if key.startswith(("pretrain.vocab_size", "pretrain.num_tasks", "pretrain.num_bins", "pretrain.final_layer_size", "pretrain.task_min_fraction", "pretrain.tokens_per_batch", "pretrain.min_subjects_per_batch", "predict.tokens_per_batch", "predict.min_subjects_per_batch")):
            del settings[key]
    # A smoke-test step budget on CPU (this host's torch is CPU-only): with femr_runner's 8,192-task head,
    # one evaluation pass over the demo's tuning split took ~410 s [measured], so the tiny fixture's
    # eval_steps=5 over a full epoch (918 steps) cannot finish. 5% of an epoch (~46 steps), evaluated
    # and saved every 20 steps, exercises the same code path. Workers stay at femr_runner's 16: at 8,
    # batch building hung in a forked `datasets` pool for 3.9 h [measured] -- femr 0.2.4 hands
    # `num_proc // 4` to `datasets`, which forks from a multi-threaded process.
    settings.update(
        {
            "preprocess.convert_num_threads": 16,
            "pretrain.num_proc": 16,
            "pretrain.db_num_threads": 16,
            "pretrain.num_train_epochs": 0.05,
            "pretrain.eval_steps": 20,
            "pretrain.save_steps": 20,
            "predict.num_proc": 16,
        }
    )
    return settings


def demo_subset_settings() -> dict[str, object]:
    """The MIMIC-IV demo gate's default: femr_runner's sizes and code paths on a 2-subject pretraining set.

    The demo gate checks execution on real data -- conversion; tokenizer, MOTOR prefit and exact
    windowing on dense MIMIC; batching; training with one evaluation; LabeledSubjectTask scoring of the
    full held-out split; the aces-to-motor round trip; key coverage -- not performance. femr_runner's
    tokenizer (12,000), task head (8,192 tasks, 8 bins, final layer 512) and 256-event window are kept,
    with a small architecture. Pretraining uses the first 2 train and 1 tuning subjects (by id) for 5
    steps: 1 train subject is degenerate in femr 0.2.4 (every code is in 100% of subjects, so the
    hierarchical tokenizer keeps 1 code and the MOTOR prefit has no samples). Batch building is
    quadratic per subject (one window per label, each re-featurizing the whole timeline), so the 80
    train subjects take ~1-2 h on this host [measured, IMPLEMENTATION_REPORT.md "MIMIC-IV demo"].
    """
    settings = dict(demo_settings())
    settings.update(
        {
            # MOTOR_PLUS_DEMO_{TRAIN,TUNING}_SUBJECTS override the caps (the 1-2 subject execution check).
            "pretrain.max_train_subjects": int(os.environ.get("MOTOR_PLUS_DEMO_TRAIN_SUBJECTS", 2)),
            "pretrain.max_tuning_subjects": int(os.environ.get("MOTOR_PLUS_DEMO_TUNING_SUBJECTS", 1)),
            "pretrain.max_steps": 5,
            "pretrain.eval_steps": 5,
            "pretrain.save_steps": 5,
            "pretrain.logging_steps": 1,
            # femr_runner's devices (the Trainer's choice; eval.py's cuda), each falling back to CPU
            # without CUDA. On the DGX this runs in the GPU environment (docs/GPU_DGX.md).
            "pretrain.device": "auto",
            "predict.device": "cuda",
        }
    )
    return settings
