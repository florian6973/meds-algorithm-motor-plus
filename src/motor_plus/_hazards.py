"""The MOTOR hazards runner: aces-to-motor bundle in, `hazards.npz` out.

This is the piece aces-to-motor leaves to "the model's own environment". For every row of the bundle's
`index.parquet` it reads MOTOR's *pre-training* head -- not an adapted one; this is the zero-shot
readout -- at the last event at or before the prediction time, and writes, per requested code, the
piecewise-constant hazard over MOTOR's time bins in the layout aces-to-motor's `HazardBundle` reads:

| array                | shape        | meaning                                                          |
| -------------------- | ------------ | ---------------------------------------------------------------- |
| `subject_id`         | `(N,)`       | row identity, with `prediction_time_us`                          |
| `prediction_time_us` | `(N,)`       | microseconds since the epoch                                     |
| `bin_edges_s`        | `(B + 1,)`   | MOTOR's time bins in seconds; the last edge is `inf`             |
| `rates`              | `(N, C, B)`  | per-second hazard rates, `2 ** logit` (base-2 log hazards)       |
| `codes`              | `(C,)`       | the code order of `rates`                                        |
| `marginal_*`         | `(K,)`, ...  | only when the query needs it: the vocabulary-mean CDF on a grid  |

The forward pass is gkondas/femr_runner's `scripts/eval.py`, unchanged (`femr_runner.run_inference`:
LabeledSubjectTask batches at the 256-event training window, per-subject segment ids, bf16 autocast on
CUDA, `head_logits`; then `match_logits_to_rows`). The arithmetic after the forward pass is pure numpy
so the fidelity-critical part -- the base-2 convention and the bin integration -- is tested without FEMR.

**Coverage.** A key can have no representation: its subject is absent from the database, or has no
event at or before the prediction time. aces-to-motor's decode requires a hazard for every row, and
SPEC section 5 requires a prediction for every key, so such rows receive the *population-mean hazard*
over the scored rows -- a label-free quantity taken from the model itself. The manifest reports how
many rows that was.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

HAZARDS_FILENAME = "hazards.npz"
SECONDS_PER_YEAR = 365.25 * 86400.0
# aces-to-motor treats every horizon beyond ~200 years as "ever" (`hazards.T_CAP_S`); the marginal
# grid spans up to there so `marginal_cdf` never has to extrapolate.
GRID_MAX_SECONDS = 200 * SECONDS_PER_YEAR
GRID_MIN_SECONDS = 3600.0


# ---------------------------------------------------------------------------------------------
# Pure arithmetic
# ---------------------------------------------------------------------------------------------


def rates_from_logits(logits: np.ndarray) -> np.ndarray:
    """`(N, B, T)` base-2 log hazards per second -> `(N, T, B)` per-second rates.

    MOTOR's head emits `log2` hazards (femr's `MOTORTaskHead` computes its likelihood with `exp2`);
    aces-to-motor's bundle wants the rate itself, with code before bin.
    """
    logits = np.asarray(logits, dtype=np.float64)
    if logits.ndim != 3:
        raise ValueError(f"expected (rows, bins, tasks) logits, got shape {logits.shape}")
    return np.exp2(logits).transpose(0, 2, 1)


def marginal_grid(points: int) -> np.ndarray:
    if points < 3:
        raise ValueError("the marginal grid needs at least three points")
    return np.concatenate(([0.0], np.geomspace(GRID_MIN_SECONDS, GRID_MAX_SECONDS, points - 1)))


def bin_exposure(bin_edges_s: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Seconds spent in each bin between 0 and each time in `t_s`: shape `(len(t_s), B)`."""
    lower = bin_edges_s[:-1][None, :]
    width = (bin_edges_s[1:] - bin_edges_s[:-1])[None, :]
    return np.clip(np.asarray(t_s, dtype=np.float64)[:, None] - lower, 0.0, width)


def mean_cdf(rates: np.ndarray, bin_edges_s: np.ndarray, grid_s: np.ndarray, *, chunk: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """The vocabulary-mean first-occurrence CDF of each row, on `grid_s` and at infinity.

    `rates` is `(N, T, B)` over the *whole* task vocabulary. aces-to-motor decodes a predicate the
    vocabulary cannot express as "a uniformly drawn in-vocabulary code", whose CDF is this mean.
    Chunked over tasks because `N * T * K` does not fit in memory at MOTOR's 8,192 tasks.
    """
    rates = np.asarray(rates, dtype=np.float64)
    n, t, _ = rates.shape
    exposure = bin_exposure(bin_edges_s, grid_s)  # (K, B)
    total = np.zeros((n, len(grid_s)), dtype=np.float64)
    for start in range(0, t, chunk):
        block = rates[:, start : start + chunk, :]
        cumulative = np.einsum("ntb,kb->ntk", block, exposure)
        total += (-np.expm1(-cumulative)).sum(axis=1)
    on_grid = total / t
    # The last bin is unbounded, so a code whose last-bin rate is positive occurs eventually with
    # probability one; one whose rate is exactly zero keeps its finite cumulative hazard.
    finite_edges = bin_exposure(bin_edges_s, [bin_edges_s[-2]])[0]
    finite_part = np.einsum("ntb,b->nt", rates, finite_edges)
    at_infinity = np.where(rates[:, :, -1] > 0, 1.0, -np.expm1(-finite_part)).mean(axis=1)
    return on_grid, at_infinity


def check_bin_edges(bin_edges_s) -> np.ndarray:
    edges = np.asarray(bin_edges_s, dtype=np.float64)
    if edges.ndim != 1 or edges.size < 2 or edges[0] != 0.0 or not np.all(np.diff(edges) > 0) or not np.isinf(edges[-1]):
        raise ValueError(f"MOTOR time bins must be strictly increasing from 0 to inf, got {edges}")
    return edges


def write_bundle(
    directory: Path,
    *,
    subject_id: np.ndarray,
    prediction_time: np.ndarray,
    bin_edges_s: np.ndarray,
    rates: np.ndarray,
    codes: list[str],
    marginal: tuple[np.ndarray, np.ndarray, np.ndarray] | None,
) -> Path:
    """Write `hazards.npz` exactly as aces-to-motor's `HazardBundle.write` would."""
    arrays: dict[str, Any] = {
        "subject_id": np.asarray(subject_id, dtype=np.int64),
        "prediction_time_us": np.asarray(prediction_time).astype("datetime64[us]").astype(np.int64),
        "bin_edges_s": check_bin_edges(bin_edges_s),
        "rates": np.asarray(rates, dtype=np.float32),
        "codes": np.asarray(codes, dtype=object),
    }
    if arrays["rates"].shape != (len(arrays["subject_id"]), len(codes), len(arrays["bin_edges_s"]) - 1):
        raise ValueError(f"rates shape {arrays['rates'].shape} does not match rows, codes and bins")
    if marginal is not None:
        grid, on_grid, at_infinity = marginal
        arrays["marginal_t_s"] = np.asarray(grid, dtype=np.float64)
        arrays["marginal_mean_F"] = np.asarray(on_grid, dtype=np.float32)
        arrays["marginal_F_inf"] = np.asarray(at_infinity, dtype=np.float32)
    path = Path(directory) / HAZARDS_FILENAME
    np.savez_compressed(path, **arrays)
    return path


# ---------------------------------------------------------------------------------------------
# The forward pass
# ---------------------------------------------------------------------------------------------


def compute(
    *,
    model,
    motor_task,
    tokenizer,
    database,
    index,
    codes: list[str],
    needs_marginal: bool,
    grid_points: int,
    settings,
    device,
) -> dict[str, Any]:
    """Score `index` exactly as femr_runner's eval.py, then assemble the hazard arrays.

    `index` is the bundle's keys-only frame; rows are returned in its order, and association with keys
    downstream is by `subject_id` / `prediction_time`, never by position.
    """
    from . import _femr_runner as femr_runner

    task_index = motor_task.task_to_index_map
    missing = [code for code in codes if code not in task_index]
    if missing:
        raise ValueError(
            f"the query needs {len(missing)} code(s) MOTOR's task head does not carry: {missing[:5]}. "
            "encode restricts predicates to the head's vocabulary, so the pretrained artifact's "
            "metadata.json and its motor_task.pkl disagree"
        )
    bin_edges = check_bin_edges([float(value) for value in motor_task.time_bins])
    num_bins = len(bin_edges) - 1
    if int(model.task_model.num_time_bins) != num_bins:
        raise ValueError(f"the task head has {model.task_model.num_time_bins} bins but motor_task.pkl defines {num_bins}")
    num_tasks = len(task_index)
    # The marginal needs every head column; otherwise only the query's (eval.py keeps only eval codes').
    head_indices = list(range(num_tasks)) if needs_marginal else [int(task_index[code]) for code in codes]
    local = {head: position for position, head in enumerate(head_indices)}
    code_columns = [local[int(task_index[code])] for code in codes]

    _, processor = femr_runner.build_label_processor(index, tokenizer)
    label_subjects = set(int(value) for value in index["subject_id"].to_list())
    sids, times, logits = femr_runner.run_inference(
        database,
        model,
        processor,
        label_subjects,
        head_indices,
        settings.tokens_per_batch,
        settings.min_subjects_per_batch,
        settings.num_proc,
        device,
    )
    row_idx = femr_runner.match_logits_to_rows(index, sids, times)
    scored = row_idx >= 0
    if not scored.any():
        raise ValueError("no requested key has a representation; nothing to fall back from")

    rows = index.height
    all_rates = rates_from_logits(logits)  # (S, columns, B)
    rates = np.empty((rows, len(codes), num_bins), dtype=np.float64)
    rates[scored] = all_rates[row_idx[scored]][:, code_columns, :]
    marginal = None
    if needs_marginal:
        grid = marginal_grid(grid_points)
        on_grid_scored, inf_scored = mean_cdf(all_rates, bin_edges, grid)
        on_grid = np.empty((rows, grid_points))
        at_inf = np.empty(rows)
        on_grid[scored] = on_grid_scored[row_idx[scored]]
        at_inf[scored] = inf_scored[row_idx[scored]]
    fallback_rows = int((~scored).sum())
    if fallback_rows:
        rates[~scored] = rates[scored].mean(axis=0)
        if needs_marginal:
            on_grid[~scored] = on_grid[scored].mean(axis=0)
            at_inf[~scored] = at_inf[scored].mean()
    if needs_marginal:
        marginal = (grid, on_grid, at_inf)

    pred_epoch = index["prediction_time"].dt.epoch("s").to_numpy()
    gaps = (pred_epoch[scored] - times[row_idx[scored]]) / 86400.0
    return {
        "rates": rates,
        "bin_edges_s": bin_edges,
        "marginal": marginal,
        "stats": {
            "rows": rows,
            "scored_by_model": int(scored.sum()),
            "fallback_rows": fallback_rows,
            "fallback_policy": "population_mean_hazard_over_scored_rows",
            "subjects_absent_from_database": len(label_subjects - set(database)),
            "codes": list(codes),
            "head_columns": [int(task_index[code]) for code in codes],
            "num_time_bins": num_bins,
            "needs_marginal": bool(needs_marginal),
            "marginal_grid_points": grid_points if needs_marginal else None,
            "representation_gap_days": {
                "median": float(np.median(gaps)) if gaps.size else None,
                "p99": float(np.percentile(gaps, 99)) if gaps.size else None,
                "max": float(gaps.max()) if gaps.size else None,
            },
        },
    }
