"""Decode model inference outputs into MEDS-style predictions over the index.

The generic pipeline is: parse the model-specific inference output into per-index-row scores, then attach them
to the validated index and threshold them into predicted labels. Only the parsing is model-specific.
"""

from pathlib import Path

import polars as pl

from .evaluate import DecodeOptions, score
from .hazards import HAZARDS_FILENAME, HazardBundle
from .query import QUERY_FILENAME, MotorQuery
from .schema import (
    INDEX_COLUMNS,
    PREDICTED_BOOLEAN_PROBABILITY,
    PREDICTED_BOOLEAN_VALUE,
    PREDICTION_TIME,
    SUBJECT_ID,
    validate_index,
)


def parse_inference_output(
    inference_output: str | Path, options: DecodeOptions | None = None
) -> pl.DataFrame:
    """Scores a completed inference bundle: the query evaluated against the hazard bundle, per row.

    Args:
        inference_output: The bundle directory after inference — it must contain the ``query.json`` the
            encode step wrote and the ``hazards.npz`` the inference command produced.
        options: Numerical options for the event-bound integration.

    Returns:
        A dataframe with ``subject_id``, ``prediction_time``, and ``predicted_boolean_probability``
        columns, one row per hazard-bundle row.

    Examples:
        >>> import numpy as np
        >>> from aces_to_motor.hazards import HazardBundle
        >>> from aces_to_motor.query import MotorQuery, ResolvedExpr
        >>> bundle = HazardBundle.constant_rate(
        ...     np.array([1, 2]), np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[us]"),
        ...     ["MEDS_DEATH"], {"MEDS_DEATH": [0.1, 0.5]},
        ... )
        >>> query = MotorQuery(
        ...     kind="temporal", label=ResolvedExpr.leaf(["MEDS_DEATH"]), duration_days=7.0
        ... )
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = query.write(tmp)
        ...     _ = bundle.write(tmp)
        ...     scores = parse_inference_output(tmp)
        >>> scores["predicted_boolean_probability"].round(3).to_list()
        [0.503, 0.97]
    """
    inference_output = Path(inference_output)
    if not inference_output.is_dir():
        raise FileNotFoundError(
            f"Expected a bundle directory containing {QUERY_FILENAME} and {HAZARDS_FILENAME}; got "
            f"{inference_output}."
        )
    query = MotorQuery.read(inference_output)
    bundle = HazardBundle.read(inference_output)

    missing = [c for c in query.codes if c not in bundle._code_idx]
    if missing:
        raise ValueError(f"The hazard bundle is missing {len(missing)} required code(s): {missing[:5]}.")
    if query.needs_marginal and bundle.marginal_t_s is None:
        raise ValueError("The query needs the marginal CDF grid but the hazard bundle carries none.")

    probs = score(query, bundle, options)
    return pl.DataFrame(
        {
            SUBJECT_ID: bundle.subject_id,
            PREDICTION_TIME: bundle.prediction_time,
            PREDICTED_BOOLEAN_PROBABILITY: probs,
        }
    )


def attach_predictions(index_df: pl.DataFrame, scores: pl.DataFrame, threshold: float = 0.5) -> pl.DataFrame:
    """Joins per-row scores onto the index and thresholds them into predicted labels.

    Args:
        index_df: The validated index dataframe.
        scores: A dataframe with the index columns and ``predicted_boolean_probability``.
        threshold: Scores at or above this value are predicted ``True``.

    Returns:
        The index with ``predicted_boolean_probability`` and ``predicted_boolean_value`` columns appended.

    Raises:
        ValueError: If ``scores`` is missing columns, has rows not in the index, or does not cover every index
            row exactly once.

    Examples:
        >>> index = pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ...     "boolean_value": [True, False],
        ... })
        >>> scores = pl.DataFrame({
        ...     "subject_id": [2, 1],
        ...     "prediction_time": [datetime(2020, 1, 2), datetime(2020, 1, 1)],
        ...     "predicted_boolean_probability": [0.2, 0.9],
        ... })
        >>> predictions = attach_predictions(index, scores)
        >>> predictions.columns
        ['subject_id', 'prediction_time', 'boolean_value', 'predicted_boolean_probability',
         'predicted_boolean_value']
        >>> predictions.select("subject_id", "boolean_value", "predicted_boolean_probability")
        shape: (2, 3)
        ┌────────────┬───────────────┬───────────────────────────────┐
        │ subject_id ┆ boolean_value ┆ predicted_boolean_probability │
        │ ---        ┆ ---           ┆ ---                           │
        │ i64        ┆ bool          ┆ f64                           │
        ╞════════════╪═══════════════╪═══════════════════════════════╡
        │ 1          ┆ true          ┆ 0.9                           │
        │ 2          ┆ false         ┆ 0.2                           │
        └────────────┴───────────────┴───────────────────────────────┘
        >>> predictions["predicted_boolean_value"].to_list()
        [True, False]
        >>> attach_predictions(index, scores, threshold=0.95)["predicted_boolean_value"].to_list()
        [False, False]
        >>> attach_predictions(index, scores.drop("predicted_boolean_probability"))
        Traceback (most recent call last):
            ...
        ValueError: Scores are missing required columns: ['predicted_boolean_probability'].
        >>> attach_predictions(index, scores.head(1))
        Traceback (most recent call last):
            ...
        ValueError: 1 index row(s) have no score.
        >>> attach_predictions(index, pl.concat([scores, scores.head(1)]))
        Traceback (most recent call last):
            ...
        ValueError: Scores have 1 duplicate (subject_id, prediction_time) row(s).
        >>> extra = pl.DataFrame({
        ...     "subject_id": [3],
        ...     "prediction_time": [datetime(2020, 1, 3)],
        ...     "predicted_boolean_probability": [0.5],
        ... })
        >>> attach_predictions(index, pl.concat([scores, extra]))
        Traceback (most recent call last):
            ...
        ValueError: 1 score row(s) are not in the index.
    """
    required = [*INDEX_COLUMNS, PREDICTED_BOOLEAN_PROBABILITY]
    missing = [c for c in required if c not in scores.columns]
    if missing:
        raise ValueError(f"Scores are missing required columns: {missing}.")

    n_duplicates = len(scores) - scores.select(INDEX_COLUMNS).n_unique()
    if n_duplicates:
        raise ValueError(f"Scores have {n_duplicates} duplicate ({', '.join(INDEX_COLUMNS)}) row(s).")

    scores = scores.select(required)

    n_extra = len(scores.join(index_df, on=INDEX_COLUMNS, how="anti"))
    if n_extra:
        raise ValueError(f"{n_extra} score row(s) are not in the index.")

    joined = index_df.join(scores, on=INDEX_COLUMNS, how="left", maintain_order="left")

    n_unscored = joined[PREDICTED_BOOLEAN_PROBABILITY].null_count()
    if n_unscored:
        raise ValueError(f"{n_unscored} index row(s) have no score.")

    return joined.with_columns(
        (pl.col(PREDICTED_BOOLEAN_PROBABILITY) >= threshold).alias(PREDICTED_BOOLEAN_VALUE)
    )


def decode(
    inference_output: str | Path,
    index_df: pl.DataFrame,
    threshold: float = 0.5,
    options: DecodeOptions | None = None,
) -> pl.DataFrame:
    """Decodes a completed inference bundle into MEDS-style predictions over the index.

    Args:
        inference_output: The bundle directory after inference (``query.json`` + ``hazards.npz``).
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows inference was run over.
        threshold: Scores at or above this value are predicted ``True``.
        options: Numerical options for the event-bound integration.

    Returns:
        The index with ``predicted_boolean_probability`` and ``predicted_boolean_value`` columns appended.

    Raises:
        ValueError: If the index is malformed or the scores do not cover it.

    Examples:
        >>> import numpy as np
        >>> from aces_to_motor.hazards import HazardBundle
        >>> from aces_to_motor.query import MotorQuery, ResolvedExpr
        >>> index = pl.DataFrame({
        ...     "subject_id": [1, 2],
        ...     "prediction_time": [datetime(2020, 1, 1), datetime(2020, 1, 2)],
        ...     "boolean_value": [True, False],
        ... })
        >>> bundle = HazardBundle.constant_rate(
        ...     np.array([1, 2]), np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[us]"),
        ...     ["MEDS_DEATH"], {"MEDS_DEATH": [0.1, 0.5]},
        ... )
        >>> query = MotorQuery(
        ...     kind="temporal", label=ResolvedExpr.leaf(["MEDS_DEATH"]), duration_days=7.0
        ... )
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = query.write(tmp)
        ...     _ = bundle.write(tmp)
        ...     predictions = decode(tmp, index)
        >>> predictions.select(
        ...     "subject_id", "boolean_value",
        ...     pl.col("predicted_boolean_probability").round(3), "predicted_boolean_value",
        ... )
        shape: (2, 4)
        ┌────────────┬───────────────┬───────────────────────────────┬─────────────────────────┐
        │ subject_id ┆ boolean_value ┆ predicted_boolean_probability ┆ predicted_boolean_value │
        │ ---        ┆ ---           ┆ ---                           ┆ ---                     │
        │ i64        ┆ bool          ┆ f64                           ┆ bool                    │
        ╞════════════╪═══════════════╪═══════════════════════════════╪═════════════════════════╡
        │ 1          ┆ true          ┆ 0.503                         ┆ true                    │
        │ 2          ┆ false         ┆ 0.97                          ┆ true                    │
        └────────────┴───────────────┴───────────────────────────────┴─────────────────────────┘
    """
    index_df = validate_index(index_df)
    scores = parse_inference_output(inference_output, options)
    return attach_predictions(index_df, scores, threshold)
