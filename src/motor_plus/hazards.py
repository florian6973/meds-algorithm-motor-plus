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

The forward pass is femr_runner's `scripts/eval.py` (`head_logits`, and `match_logits_to_rows` via
`femr_backend.assign_positions`), on the batching and position-alignment machinery that
florian6973/meds-model-motor validated. The arithmetic below the forward pass is pure numpy so the
fidelity-critical part -- the base-2 convention and the bin integration -- is tested without FEMR.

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


def head_logits(head, features):
    """`MOTORTaskHead.forward`'s logit path without its loss, as in femr_runner's `scripts/eval.py`.

    Returns `(N, num_time_bins, num_tasks)` base-2 log hazards per second.
    """
    tif = head.final_layer(features).reshape(features.shape[0], head.num_time_bins, head.final_layer_size)
    return head.task_layer(head.norm(tif)) + head.task_time_bias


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
    """Run the backbone and pre-training head over `index` and assemble the hazard arrays.

    `index` is the bundle's keys-only frame. Rows are returned in `index` order; association with
    keys is by `subject_id` / `prediction_time`, never by position, downstream.
    """
    import torch

    from . import femr_backend

    task_index = motor_task.task_to_index_map
    missing = [code for code in codes if code not in task_index]
    if missing:
        raise ValueError(
            f"the query needs {len(missing)} code(s) MOTOR's task head does not carry: {missing[:5]}. "
            "encode restricts predicates to the head's vocabulary, so this means the pretrained "
            "artifact's metadata.json and its motor_task.pkl disagree"
        )
    columns = [int(task_index[code]) for code in codes]
    bin_edges = check_bin_edges([float(value) for value in motor_task.time_bins])
    num_bins = len(bin_edges) - 1
    grid = marginal_grid(grid_points) if needs_marginal else None

    rows = index.height
    rates = np.full((rows, len(codes), num_bins), np.nan, dtype=np.float64)
    marginal_on_grid = np.full((rows, grid_points), np.nan) if needs_marginal else None
    marginal_inf = np.full(rows, np.nan) if needs_marginal else None

    processor, batches, dropped = femr_backend.build_label_batches(
        database,
        tokenizer,
        index,
        tokens_per_batch=settings.tokens_per_batch,
        min_subjects_per_batch=settings.min_subjects_per_batch,
        num_proc=settings.num_proc,
    )
    positions = femr_backend.scan_positions(batches)
    assignment, gap_days = femr_backend.assign_positions(index, positions)
    grouped = femr_backend.group_by_batch(assignment, positions)
    batches.set_format("pt")

    head = model.task_model
    if int(head.num_time_bins) != num_bins:
        raise ValueError(f"the task head has {head.num_time_bins} bins but motor_task.pkl defines {num_bins}")
    selected_columns = torch.as_tensor(columns, dtype=torch.long, device=device)

    with torch.no_grad():
        for ordinal, collated in femr_backend.iterate_batches(processor, batches, sorted(grouped)):
            features = femr_backend.transformer_only_forward(model, collated, device)
            position_indices, row_ids = grouped[ordinal]
            chosen = features[torch.as_tensor(position_indices, dtype=torch.long, device=device)]
            logits = head_logits(head, chosen).float()
            row_index = np.asarray(row_ids)
            rates[row_index] = rates_from_logits(logits.index_select(2, selected_columns).cpu().numpy())
            if needs_marginal:
                on_grid, at_inf = mean_cdf(rates_from_logits(logits.cpu().numpy()), bin_edges, grid)
                marginal_on_grid[row_index] = on_grid
                marginal_inf[row_index] = at_inf

    # Every assigned row's batch was run above, so assignment is the scored set. (Not a NaN probe on
    # `rates`: a query whose every predicate fell outside the vocabulary carries no code columns.)
    scored = assignment >= 0
    if not scored.any():
        raise ValueError("no requested key has a representation; nothing to fall back from")
    fallback_rows = int((~scored).sum())
    if fallback_rows:
        rates[~scored] = rates[scored].mean(axis=0)
        if needs_marginal:
            marginal_on_grid[~scored] = marginal_on_grid[scored].mean(axis=0)
            marginal_inf[~scored] = marginal_inf[scored].mean()

    finite_gaps = gap_days[np.isfinite(gap_days)]
    return {
        "rates": rates,
        "bin_edges_s": bin_edges,
        "marginal": None if not needs_marginal else (grid, marginal_on_grid, marginal_inf),
        "stats": {
            "rows": rows,
            "scored_by_model": int(scored.sum()),
            "fallback_rows": fallback_rows,
            "fallback_policy": "population_mean_hazard_over_scored_rows",
            "subjects_absent_from_database": len(dropped),
            "codes": list(codes),
            "head_columns": columns,
            "num_time_bins": num_bins,
            "needs_marginal": bool(needs_marginal),
            "marginal_grid_points": grid_points if needs_marginal else None,
            "representation_gap_days": {
                "median": float(np.median(finite_gaps)) if finite_gaps.size else None,
                "p99": float(np.percentile(finite_gaps, 99)) if finite_gaps.size else None,
                "max": float(finite_gaps.max()) if finite_gaps.size else None,
            },
        },
    }
