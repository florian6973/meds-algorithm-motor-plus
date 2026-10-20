"""Multi-task bundles: one inference pass shared by many ACES tasks over the same MEDS dataset.

Different tasks routinely score the same (subject, prediction_time) rows — several tasks predicting
"24h after admission", say. Running the model once per task duplicates that inference. A multi-task
bundle instead carries:

- ``index.parquet`` — the **union** of every task's unique ``(subject_id, prediction_time)`` rows;
- ``request.json`` — the union of every task's required codes (and the marginal flag), so one
  ``hazards.npz`` serves every task;
- ``tasks/<name>/`` — each task's own ``query.json``, labeled index, tree, and relaxation report.

Note one runner-side caveat: FEMR-style batch builders cut a subject's context windows based on ALL
the labels the subject carries, so a row's representation (and its probability) can shift slightly
when tasks are batched together versus alone (observed: median |dp| = 0, ~6-10% of rows moving more
than 0.01, task AUROC stable within 0.01). The inference runner scores the union once and records its cost (``inference_stats.json``:
GPU-seconds, a parallelism-invariant metric — wall time of the scoring process times the number of
GPUs it occupied). Decoding a task selects its rows from the shared hazards and attributes cost
fairly: the *standalone* cost of a task is ``gpu_seconds_per_row x its own row count`` — what it
would have cost to run alone — while the shared run's actual total is reported once for the bundle.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
from aces.config import TaskExtractorConfig

from .decode import attach_predictions
from .encode import (
    INDEX_FILENAME,
    METADATA_FILENAME,
    EncodedQuery,
    EncodeOptions,
    encode,
    write_payload,
)
from .evaluate import DecodeOptions, score
from .hazards import HazardBundle
from .model import MODEL_NAME, ModelSpec
from .query import MotorQuery
from .schema import INDEX_COLUMNS, PREDICTED_BOOLEAN_PROBABILITY, PREDICTION_TIME, SUBJECT_ID

REQUEST_FILENAME = "request.json"
TASKS_DIRNAME = "tasks"
INFERENCE_STATS_FILENAME = "inference_stats.json"
COSTS_FILENAME = "costs.json"


@dataclass
class MultiTaskBundle:
    """Everything needed to drive ONE inference pass for many tasks over one dataset.

    Attributes:
        tasks: The per-task encoded queries, by task name.
        model: The model the queries were encoded for.
        index: The union index: every unique ``(subject_id, prediction_time)`` any task needs.
    """

    tasks: dict[str, EncodedQuery]
    model: ModelSpec
    index: pl.DataFrame = field(init=False)

    def __post_init__(self):
        """Builds the union index across tasks."""
        if not self.tasks:
            raise ValueError("A multi-task bundle needs at least one task.")
        self.index = (
            pl.concat([e.index.select(INDEX_COLUMNS) for e in self.tasks.values()])
            .unique(maintain_order=True)
            .sort(INDEX_COLUMNS)
        )

    @property
    def codes(self) -> list[str]:
        """The union of every task's required codes (the inference contract)."""
        out: set[str] = set()
        for e in self.tasks.values():
            out |= set(e.payload.codes)
        return sorted(out)

    @property
    def needs_marginal(self) -> bool:
        """Whether any task needs the vocabulary-mean CDF grid."""
        return any(e.payload.needs_marginal for e in self.tasks.values())

    def write(self, output_dir: str | Path) -> Path:
        """Writes the shared index/request plus each task's sub-bundle; returns the directory.

        Examples:
            >>> import polars as pl
            >>> index = pl.DataFrame({
            ...     "subject_id": [1, 2], "prediction_time": [datetime(2020, 1, 1)] * 2,
            ...     "boolean_value": [True, False],
            ... })
            >>> bundle = encode_tasks(
            ...     {"a": sample_ACES_cfg, "b": sample_ACES_cfg}, sample_model, {"a": index, "b": index}
            ... )
            >>> len(bundle.index)
            2
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     out = bundle.write(tmp)
            ...     print_directory(out)
            ├── index.parquet
            ├── metadata.json
            ├── request.json
            └── tasks
                ├── a
                │   ├── index.parquet
                │   ├── metadata.json
                │   ├── query.json
                │   ├── relaxation_report.md
                │   └── task_tree.txt
                └── b
                    ├── index.parquet
                    ├── metadata.json
                    ├── query.json
                    ├── relaxation_report.md
                    └── task_tree.txt
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.index.write_parquet(output_dir / INDEX_FILENAME)
        request = {
            "codes": self.codes,
            "needs_marginal": self.needs_marginal,
            "tasks": sorted(self.tasks),
            "n_index_rows": len(self.index),
        }
        (output_dir / REQUEST_FILENAME).write_text(json.dumps(request, indent=2))
        (output_dir / METADATA_FILENAME).write_text(
            json.dumps({"model": MODEL_NAME, "model_dir": str(self.model.model_dir), **request}, indent=2)
        )

        for name, encoded in self.tasks.items():
            encoded.write(output_dir / TASKS_DIRNAME / name)

        # one inference command for the whole bundle
        write_payload(next(iter(self.tasks.values())).payload, output_dir, self.model)
        (output_dir / "query.json").unlink()  # the shared request supersedes the single-task payload

        return output_dir


def encode_tasks(
    task_cfgs: Mapping[str, TaskExtractorConfig],
    model: ModelSpec,
    index_dfs: Mapping[str, pl.DataFrame],
    options: EncodeOptions | Mapping[str, Any] | None = None,
    prepass_notes: Mapping[str, list[str]] | None = None,
) -> MultiTaskBundle:
    """Encodes many future-only ACES tasks over one dataset into a shared-inference bundle.

    Args:
        task_cfgs: The (raw) ACES task configurations, by task name.
        model: The model to encode for.
        index_dfs: Each task's ``(subject_id, prediction_time[, boolean_value])`` rows, by task name.
        options: Encode options, shared by every task.
        prepass_notes: Per task, records of rewrites applied to the raw criteria before loading (see
            :func:`aces_to_motor.rebase.load_task_config`).

    Returns:
        The multi-task bundle.

    Raises:
        ValueError: If the task names do not match between configs and indexes, or any single-task
            encode fails.

    Examples:
        >>> import polars as pl
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> bundle = encode_tasks({"t": sample_ACES_cfg}, sample_model, {"t": index})
        >>> bundle.codes
        ['ICU_DISCHARGE', 'MEDS_DEATH']
        >>> encode_tasks({"t": sample_ACES_cfg}, sample_model, {})
        Traceback (most recent call last):
            ...
        ValueError: Task names differ between configs and indexes: ['t'] vs [].
    """
    if sorted(task_cfgs) != sorted(index_dfs):
        raise ValueError(
            f"Task names differ between configs and indexes: {sorted(task_cfgs)} vs {sorted(index_dfs)}."
        )
    notes = prepass_notes or {}
    tasks = {
        name: encode(task_cfgs[name], model, index_dfs[name], options, notes.get(name))
        for name in sorted(task_cfgs)
    }
    return MultiTaskBundle(tasks=tasks, model=model)


def read_inference_stats(bundle_dir: str | Path) -> dict | None:
    """Reads the runner-written ``inference_stats.json``, if present."""
    fp = Path(bundle_dir) / INFERENCE_STATS_FILENAME
    return json.loads(fp.read_text()) if fp.is_file() else None


def task_costs(bundle_dir: str | Path) -> dict[str, Any] | None:
    """Fair per-task cost attribution for a completed bundle.

    The shared run's actual cost is reported once; each task additionally gets a *standalone* cost —
    ``gpu_seconds_per_row x its own row count`` — the fair "if you had run only this task" figure
    (tasks sharing rows do not each pay for the shared rows twice, but the standalone figure prices
    every row the task uses).

    Returns ``None`` when the runner recorded no stats.
    """
    bundle_dir = Path(bundle_dir)
    stats = read_inference_stats(bundle_dir)
    if stats is None:
        return None
    per_row = stats["gpu_seconds"] / max(stats["n_rows_scored"], 1)
    out = {
        "shared_run": {**stats, "gpu_hours": stats["gpu_seconds"] / 3600.0},
        "gpu_seconds_per_row": per_row,
        "tasks": {},
    }
    tasks_dir = bundle_dir / TASKS_DIRNAME
    task_dirs = sorted(d for d in tasks_dir.iterdir() if d.is_dir()) if tasks_dir.is_dir() else [bundle_dir]
    for d in task_dirs:
        n = pl.read_parquet(d / INDEX_FILENAME).height
        out["tasks"][d.name if d != bundle_dir else "task"] = {
            "n_rows": n,
            "standalone_gpu_seconds": per_row * n,
            "standalone_gpu_hours": per_row * n / 3600.0,
        }
    return out


def decode_task(
    bundle_dir: str | Path,
    task: str,
    threshold: float = 0.5,
    options: DecodeOptions | None = None,
) -> pl.DataFrame:
    """Decodes one task of a multi-task bundle against the shared ``hazards.npz``.

    Args:
        bundle_dir: The bundle directory, after inference.
        task: The task name (a subdirectory of ``tasks/``).
        threshold: Scores at or above this value are predicted ``True``.
        options: Numerical options for the event-bound integration.

    Returns:
        The task's index with ``predicted_boolean_probability`` / ``predicted_boolean_value``.

    Raises:
        ValueError: If the shared hazards do not cover every task row.
    """
    bundle_dir = Path(bundle_dir)
    task_dir = bundle_dir / TASKS_DIRNAME / task
    query = MotorQuery.read(task_dir)
    task_index = pl.read_parquet(task_dir / INDEX_FILENAME)
    bundle = HazardBundle.read(bundle_dir)

    probs = score(query, bundle, options)
    scores = pl.DataFrame(
        {
            SUBJECT_ID: bundle.subject_id,
            PREDICTION_TIME: bundle.prediction_time,
            PREDICTED_BOOLEAN_PROBABILITY: probs,
        }
    ).join(task_index.select(INDEX_COLUMNS), on=INDEX_COLUMNS, how="semi")

    return attach_predictions(task_index, scores, threshold)
