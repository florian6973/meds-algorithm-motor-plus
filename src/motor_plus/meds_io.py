"""MEDS input and MEDS-evaluation output, with no FEMR or torch dependency.

Three jobs, all of which the contract has opinions about and none of which FEMR does:

* reading the dataset's `train`/`tuning`/`held_out` assignment, because SPEC section 2.1 makes every
  population fit train-only and the split file is the only thing that says which subjects those are;
* reading a task index as `(subject_id, prediction_time)` plus, for training, `boolean_value` and --
  when the task carries one -- a per-row `duration_days` horizon;
* writing predictions that cover the requested index exactly, in MEDS-evaluation's schema.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl

KEY_COLUMNS = ("subject_id", "prediction_time")
SUBJECT_SPLITS_RELATIVE = Path("metadata") / "subject_splits.parquet"
SUBJECT_SPLITS_FILE = "subject_splits.parquet"
TRAIN_SPLIT = "train"
TUNING_SPLIT = "tuning"
HELD_OUT_SPLIT = "held_out"


@dataclass(frozen=True)
class LabelSet:
    """A task index, with labels when they exist and always with a horizon per row."""

    frame: pl.DataFrame
    splits: tuple[str, ...]
    has_labels: bool
    horizon_source: str

    def __len__(self) -> int:
        return self.frame.height

    @property
    def subject_ids(self) -> list[int]:
        return self.frame["subject_id"].unique().sort().to_list()


def read_subject_splits(meds_dir: Path | str) -> pl.DataFrame:
    """The dataset's own subject -> split map.

    MEDS puts it at `metadata/subject_splits.parquet`. It is read from the *dataset*, never inferred
    from directory names under `data/`, because the split assignment is an input the model must not
    reinterpret (SPEC section 2.1) and a resharded dataset can have data shards that do not name
    splits at all.
    """
    path = Path(meds_dir) / SUBJECT_SPLITS_RELATIVE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist; a valid split-sharded MEDS dataset carries its subject/split map "
            "there, and every population statistic this model fits depends on it"
        )
    frame = pl.read_parquet(path).select(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("split").cast(pl.String),
    )
    if frame.is_empty():
        raise ValueError(f"{path} is empty")
    return frame


def read_subject_splits_file(path: Path | str) -> pl.DataFrame:
    """The split map an artifact carries, rather than the dataset's own copy.

    Downstream commands read this instead of `external_meds_dir`, because a run must use the split
    assignment its cohort was *fitted* against. Re-reading the dataset would let a later re-split
    silently change which subjects a checkpoint's population statistics had already seen.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path} does not exist; re-run preprocess_data to produce it")
    return pl.read_parquet(path).select(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("split").cast(pl.String),
    )


def read_dataset_codes(meds_dir: Path | str) -> list[str]:
    """Every code that actually occurs in the dataset, scanned from the data shards.

    Read so a predicate check can tell "the ETL does not produce this code" apart from "the fitted
    vocabulary truncated it" -- opposite problems with opposite remedies.

    It scans `data/` rather than reading `metadata/codes.parquet`, and that distinction is not
    pedantic: an earlier version of this function trusted the metadata table and was wrong. On the
    MEDS-DEV MIMIC-IV demo that table lists **3,148** codes while the shards contain **7,523**
    **[measured]** -- 4,375 codes occur in the data and are absent from it. MEDS defines
    `metadata/codes.parquet` as a table *about* codes (descriptions, parent codes), with no guarantee
    that it enumerates the code space, so using it made real codes look like an ETL mismatch.

    The scan touches one column and is projected and streamed, but it is still a pass over every
    shard. `preprocess.measure_code_coverage=false` does not disable it; it runs only when a
    predicates file is supplied.
    """
    shards = sorted((Path(meds_dir) / "data").rglob("*.parquet"))
    if not shards:
        return []
    frames = [pl.scan_parquet(path).select("code").unique() for path in shards]
    return pl.concat(frames).unique().collect()["code"].to_list()


def split_subject_ids(splits: pl.DataFrame, name: str) -> list[int]:
    return splits.filter(pl.col("split") == name)["subject_id"].cast(pl.Int64).to_list()


def split_summary(splits: pl.DataFrame) -> dict[str, int]:
    counts = splits.group_by("split").len().sort("split")
    return {row[0]: int(row[1]) for row in counts.iter_rows()}


def _label_files(labels_dir: Path, splits: Sequence[str] | None) -> list[Path]:
    """Parquet files under a labels directory, optionally restricted to named splits.

    MEDS-DEV writes `<labels_dir>/<split>.parquet`; other producers nest a split directory. Both are
    matched, and an unrecognised layout falls back to every parquet file rather than silently
    selecting none -- an empty selection here would look like an empty cohort much later.
    """
    files = sorted(Path(labels_dir).rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"no parquet files under {labels_dir}")
    if not splits:
        return files
    wanted = set(splits)
    matching = [
        path
        for path in files
        if path.stem in wanted or any(part in wanted for part in path.relative_to(labels_dir).parts)
    ]
    return matching or files


def read_labels(
    labels_dir: Path | str,
    *,
    splits: Sequence[str] | None = None,
    default_horizon_days: float,
    require_labels: bool = False,
) -> LabelSet:
    """Read a task index, resolving each row's horizon.

    The horizon is what the piecewise-exponential cumulative hazard is integrated to, so every row
    needs one. Two sources, in order:

    1. a `duration_days` column, which the pilot's task-instance schema
       `[subject_id, prediction_time, query, duration_days, boolean_value]` carries per row;
    2. otherwise the configured default, recorded in the manifest.

    MEDS-DEV's binary tasks have no horizon column at all, which is why the default exists rather
    than being an error. Which source was used is returned, not left to be inferred.
    """
    labels_dir = Path(labels_dir)
    files = _label_files(labels_dir, splits)
    frames = []
    for path in files:
        schema = pl.read_parquet_schema(path)
        if not all(column in schema for column in KEY_COLUMNS):
            continue
        columns = list(KEY_COLUMNS)
        for optional in ("boolean_value", "duration_days"):
            if optional in schema:
                columns.append(optional)
        frames.append(pl.read_parquet(path, columns=columns))
    if not frames:
        raise ValueError(f"no parquet file under {labels_dir} has columns {list(KEY_COLUMNS)}")

    frame = pl.concat(frames, how="diagonal")
    frame = frame.with_columns(
        pl.col("subject_id").cast(pl.Int64),
        pl.col("prediction_time").cast(pl.Datetime("us")),
    )
    duplicates = frame.height - frame.select(*KEY_COLUMNS).unique().height
    if duplicates:
        raise ValueError(
            f"{labels_dir} contains {duplicates} duplicate (subject_id, prediction_time) keys; the "
            "contract requires a unique evaluation index"
        )

    has_labels = "boolean_value" in frame.columns and frame["boolean_value"].null_count() < frame.height
    if require_labels and not has_labels:
        raise ValueError(f"{labels_dir} has no usable boolean_value column, which training requires")
    if has_labels:
        frame = frame.with_columns(pl.col("boolean_value").cast(pl.Boolean))

    if "duration_days" in frame.columns and frame["duration_days"].null_count() < frame.height:
        horizon_source = "labels.duration_days"
        frame = frame.with_columns(
            pl.col("duration_days").cast(pl.Float64).fill_null(float(default_horizon_days)).alias("horizon_days")
        )
    else:
        horizon_source = "config.supervised.horizon_days"
        frame = frame.with_columns(pl.lit(float(default_horizon_days), dtype=pl.Float64).alias("horizon_days"))
    if frame["horizon_days"].min() is not None and float(frame["horizon_days"].min()) <= 0:
        raise ValueError("every horizon must be positive; a zero-length horizon has no cumulative hazard")

    return LabelSet(
        frame=frame.sort(*KEY_COLUMNS),
        splits=tuple(splits or ()),
        has_labels=has_labels,
        horizon_source=horizon_source,
    )


def exclude_other_splits(labels: LabelSet, splits: pl.DataFrame, names: Sequence[str]) -> LabelSet:
    """Drop rows the split map positively assigns to a split outside `names`.

    This is the evaluation-side counterpart to `restrict_to_split`, and it is deliberately an
    **anti**-join rather than a semi-join. The difference is a subject the split map does not mention
    at all -- a cohort stranger, present in the task index but not in the data this model was fitted
    on. `predict` must still emit a prediction for such a row under its declared fallback policy,
    because SPEC section 5 requires the prediction set to cover the requested keys exactly;
    `tests/test_prediction_coverage.py` pins that with a deliberate stranger. A semi-join would drop
    it and silently under-cover.

    What must go is the other case: a row the map assigns to `train` or `tuning` when `held_out` was
    requested. `_label_files` selects label files by *filename*, and falls back to every file when no
    filename matches -- a reasonable loading rule, but not a safety boundary. On a layout whose paths
    do not carry split names, that fallback would otherwise hand `predict` the whole task index,
    including the rows `supervised_train` just fitted on, while the manifest still recorded
    `evaluated_splits: [held_out]`. Filenames choose what to *load*; the split map decides what is
    in-split.
    """
    excluded = splits.filter(~pl.col("split").is_in(list(set(names)))).select("subject_id")
    return LabelSet(
        frame=labels.frame.join(excluded, on="subject_id", how="anti"),
        splits=tuple(names),
        has_labels=labels.has_labels,
        horizon_source=labels.horizon_source,
    )


def restrict_to_split(labels: LabelSet, splits: pl.DataFrame, names: Sequence[str]) -> LabelSet:
    """Keep only rows whose subject belongs to one of `names`.

    Used to build the training and validation label sets from a single task index: a MEDS-DEV task
    directory holds every split, and fitting on all of it would be label leakage of the plainest kind.
    """
    wanted = set(names)
    keep = splits.filter(pl.col("split").is_in(list(wanted))).select("subject_id")
    frame = labels.frame.join(keep, on="subject_id", how="semi")
    return LabelSet(
        frame=frame,
        splits=tuple(names),
        has_labels=labels.has_labels,
        horizon_source=labels.horizon_source,
    )


def write_predictions(
    destination: Path | str,
    *,
    index: pl.DataFrame,
    probabilities,
    boolean_threshold: float = 0.5,
) -> dict[str, int]:
    """Write `predictions.parquet` in MEDS-evaluation's schema, one row per requested key.

    `index` is the *requested* index, not whatever the model happened to score, and `probabilities`
    is aligned to it positionally by the caller. The keys are written from `index` itself, so an
    association can never be made by row order downstream.
    """
    import numpy as np

    destination = Path(destination)
    values = np.asarray(probabilities, dtype=np.float64)
    if values.shape != (index.height,):
        raise ValueError(f"got {values.shape[0] if values.ndim else 0} probabilities for {index.height} keys")
    if np.any(~np.isfinite(values)) or np.any(values < 0) or np.any(values > 1):
        raise ValueError("predicted probabilities must be finite and within [0, 1]")

    frame = index.select(*KEY_COLUMNS).with_columns(
        pl.Series("predicted_boolean_probability", values, dtype=pl.Float64),
        pl.Series("predicted_boolean_value", values >= boolean_threshold, dtype=pl.Boolean),
    )
    if "boolean_value" in index.columns:
        frame = frame.with_columns(index["boolean_value"].cast(pl.Boolean).alias("boolean_value"))
    destination.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(destination / "predictions.parquet")
    return {"rows": frame.height, "subjects": int(frame["subject_id"].n_unique())}
