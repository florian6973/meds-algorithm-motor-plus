"""The piecewise-exponential survival arithmetic, with no FEMR, torch or MEDS dependency.

MOTOR's head does not emit a probability. It emits, per time bin, a **base-2 logarithm of a hazard
rate per second**: `lambda = 2 ** logit`. That convention is not documented in the paper; it is
visible in femr 0.2.4, where `MOTORTaskHead.forward` computes its likelihood with `torch.exp2` and
`MOTORTask.cleanup` prepares its targets with `torch.log2`. Reading the head with `exp` instead of
`exp2` is a silent, plausible-looking error -- probabilities stay in [0,1] and rankings even survive
a monotone reparameterisation -- so the convention is isolated here and tested directly.

Everything in this module is pure and array-shaped so that the fidelity-critical arithmetic can be
verified on any machine, including one where the FEMR stack cannot be installed.
"""

from __future__ import annotations

import math

import numpy as np

SECONDS_PER_DAY = 86400.0

# `1 - exp(-cum)` loses all precision once `exp(-cum)` underflows, and the cloglog loss needs
# `log(1 - exp(-cum))` to stay finite for a positive label. Clamping the cumulative hazard away from
# 0 and infinity keeps both computable.
#
# The upper clamp is NOT inert, and an earlier version of this comment claimed it was ("without
# changing any value a real model produces"). It is not a guard on a log: for a *negative* label the
# interval-censored loss **is** `Lambda(H)`, so the clamp is the returned value. An untrained or
# badly-fit survival head reaches `Lambda(30d) > 60` routinely -- reproduced at up to 9.3e10 -- and
# every such row then reports exactly 60.0. The effect on `probability_within` is genuinely nil
# (`1 - exp(-60)` is 1.0 to double precision, and so is `1 - exp(-9.3e10)`), so predictions are
# unaffected; what the clamp compresses is the *reported* loss, which `commands` records as the
# supervised artifact's `tuning.loss` and the probe's `final_loss`.
#
# It is kept, because the alternative -- an unbounded loss dominated by a handful of runaway rows --
# is worse for both optimisation and reading. But a `tuning.loss` at or near 60 means "saturated",
# not "converged to 60", and the default `head=binary` path does not go through here at all.
MIN_CUMULATIVE_HAZARD = 1e-12
MAX_CUMULATIVE_HAZARD = 60.0


def check_time_bins(time_bins) -> np.ndarray:
    """Validate a MOTOR time-bin boundary vector and return it as float64 seconds.

    `MOTORTask.fit_pretraining_task_info` builds these as percentiles of sampled event times, then
    overwrites the ends with `0` and `inf`. A vector that does not start at zero would leave the
    interval before the first boundary unmodelled, and one that is not increasing would produce
    negative exposure, so both are refused rather than propagated into a hazard.
    """
    bins = np.asarray(time_bins, dtype=np.float64)
    if bins.ndim != 1 or bins.size < 2:
        raise ValueError(f"time_bins must be a 1-D vector of at least two boundaries, got shape {bins.shape}")
    if bins[0] != 0.0:
        raise ValueError(f"time_bins must start at 0 seconds, got {bins[0]}")
    if not np.all(np.diff(bins) > 0):
        raise ValueError("time_bins must be strictly increasing")
    if not math.isinf(bins[-1]):
        raise ValueError(f"time_bins must end at infinity, got {bins[-1]}")
    return bins


def bin_exposure(time_bins, horizon_seconds) -> np.ndarray:
    """Seconds spent in each bin between 0 and each horizon.

    Returns shape `(len(horizon_seconds), len(time_bins) - 1)`. A horizon inside bin `p` gives that
    bin a partial width and every later bin zero; a horizon beyond the last finite boundary gives the
    unbounded final bin its own finite exposure, which is why the last bin is clipped against an
    infinite width rather than skipped.
    """
    bins = check_time_bins(time_bins)
    horizons = np.atleast_1d(np.asarray(horizon_seconds, dtype=np.float64))
    if np.any(~np.isfinite(horizons)) or np.any(horizons < 0):
        raise ValueError("horizons must be finite and non-negative")
    lower = bins[:-1][None, :]
    width = (bins[1:] - bins[:-1])[None, :]
    return np.clip(horizons[:, None] - lower, 0.0, width)


def cumulative_hazard(log2_hazard_logits, time_bins, horizon_seconds) -> np.ndarray:
    """Integrate the piecewise-exponential hazard from 0 to each horizon.

    `log2_hazard_logits` is `(n_rows, n_bins)` of base-2 log hazard per second, exactly what
    `MOTORTaskHead`'s `time_dependent_logits` holds for one task column. The integral of a hazard
    that is constant within each bin is the sum of rate times time-in-bin.
    """
    logits = np.asarray(log2_hazard_logits, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"log2_hazard_logits must be 2-D (rows, bins), got shape {logits.shape}")
    exposure = bin_exposure(time_bins, horizon_seconds)
    if exposure.shape[0] == 1 and logits.shape[0] != 1:
        exposure = np.repeat(exposure, logits.shape[0], axis=0)
    if exposure.shape != logits.shape:
        raise ValueError(f"exposure shape {exposure.shape} does not match logits shape {logits.shape}")
    return (np.exp2(logits) * exposure).sum(axis=1)


def probability_within(log2_hazard_logits, time_bins, horizon_seconds) -> np.ndarray:
    """`P(event occurs before the horizon)` under the piecewise-exponential model.

    This is both the zero-shot readout over a pre-training head and the fine-tuned model's own
    output, because MOTOR-Finetune keeps the same parameterisation and only learns a new task vector.
    """
    cum = cumulative_hazard(log2_hazard_logits, time_bins, horizon_seconds)
    return -np.expm1(-cum)


def horizon_seconds(days) -> np.ndarray:
    return np.atleast_1d(np.asarray(days, dtype=np.float64)) * SECONDS_PER_DAY


def interval_censored_nll(cumulative, labels) -> np.ndarray:
    """Per-row negative log-likelihood of a binary "event by the horizon" label.

    The released MOTOR loss needs an event *time*: femr's `MOTORTask.cleanup` produces per-bin
    `log_time` and `is_event` tensors, and the head's loss is
    `exp2(logit + log_time).mean() - log(2) * where(is_event, logit, 0).mean()`. A MEDS task index
    supplies no event time -- only whether the event happened before the task's horizon -- so the
    likelihood specialises to its interval-censored form over the same cumulative hazard:

        label 0 (no event by H):   -log P = Lambda(H)
        label 1 (event before H):  -log P = -log(1 - exp(-Lambda(H)))

    which is a complementary-log-log link over `Lambda`. Nothing about the model changes; only the
    observation model does, because the observation is coarser. Using a logit link here instead would
    quietly abandon the piecewise-exponential parameterisation the paper adapts.
    """
    cum = np.clip(np.asarray(cumulative, dtype=np.float64), MIN_CUMULATIVE_HAZARD, MAX_CUMULATIVE_HAZARD)
    y = np.asarray(labels, dtype=np.float64)
    if cum.shape != y.shape:
        raise ValueError(f"cumulative shape {cum.shape} does not match labels shape {y.shape}")
    positive = -np.log(-np.expm1(-cum))
    return np.where(y > 0.5, positive, cum)
