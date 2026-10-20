"""Turns a :class:`~aces_to_motor.query.MotorQuery` plus a hazard bundle into per-row probabilities.

The label expression is evaluated as a CDF composition at a time ``t`` (`expr_cdf`); the window supplies
the ``t``:

- ``temporal``: ``t`` is the fixed duration;
- ``record_end``: the ``t -> inf`` limit;
- ``event_bound``: ``E[expr_cdf(T_B)]`` over the bound's first-occurrence time ``T_B``. When the bound is a
  single code set (or a single marginal leaf), the expectation is computed by deterministic quantile
  averaging — evaluating the label CDF at ``K`` equal-probability quantiles of ``T_B`` — which converges
  like a midpoint rule with no sampling noise. A structurally mixed bound (``and``, or ``or`` mixing
  concrete and marginal leaves) falls back to Monte Carlo over the bound's occurrence time, built
  recursively: ``or`` is the min of its children's samples, ``and`` the max.

When a code appears in more than one leaf (an ``and`` whose children overlap, or a label sharing codes
with its bound — e.g. "death before discharge-or-death"), the closed-form compositions would treat one
stochastic process as two independent ones, so those queries are decoded by *shared-draw* Monte Carlo
instead: each code's occurrence time is sampled once per scenario and the label/bound expressions are
evaluated literally on the shared samples.

The expectation itself is exact (to quadrature / MC precision) *for the independence-approximated
quantity*; it does not make the underlying MOTOR approximation of the ACES task any less approximate.
"""

from dataclasses import dataclass

import numpy as np

from .hazards import HazardBundle
from .query import MotorQuery, ResolvedExpr, shared_codes


def expr_cdf(expr: ResolvedExpr, bundle: HazardBundle, t_s: np.ndarray) -> np.ndarray:
    """P(the expression occurs within ``(pt, pt + t]``), per row, under code independence.

    Args:
        expr: The resolved expression.
        bundle: The hazard bundle.
        t_s: ``(N,)`` or ``(N, Q)`` times in seconds (``inf`` allowed).

    Examples:
        >>> b = HazardBundle.constant_rate(
        ...     np.array([1]), np.array(["2020-01-01"], dtype="datetime64[us]"),
        ...     ["A", "B"], {"A": [0.5], "B": [0.5]},
        ... )
        >>> day = 86400.0
        >>> both = ResolvedExpr.and_(ResolvedExpr.leaf(["A"]), ResolvedExpr.leaf(["B"]))
        >>> f = 1 - np.exp(-0.5)
        >>> bool(np.allclose(expr_cdf(both, b, np.array([day])), f * f))
        True
        >>> either = ResolvedExpr.leaf(["A", "B"])
        >>> bool(np.allclose(expr_cdf(either, b, np.array([day])), 1 - np.exp(-1.0)))
        True
    """
    match expr.op:
        case "leaf" if expr.marginal:
            return bundle.marginal_cdf(t_s)
        case "leaf":
            idxs = [bundle._code_idx[c] for c in expr.codes]
            return bundle.cdf(idxs, t_s)
        case "or":
            surv = 1.0
            for child in expr.children:
                surv = surv * (1.0 - expr_cdf(child, bundle, t_s))
            return 1.0 - surv
        case "and":
            prob = 1.0
            for child in expr.children:
                prob = prob * expr_cdf(child, bundle, t_s)
            return prob
        case _:
            raise ValueError(f"Unknown expression op {expr.op!r}.")


def _marginal_quantile(bundle: HazardBundle, u: np.ndarray) -> np.ndarray:
    """Inverts the marginal mean CDF grid at probabilities ``u`` (``(N, Q)``), row by row.

    Probability mass between the grid's last value and the ``t -> inf`` limit (occurrences beyond the shipped
    grid) is clamped to the grid's last time — a conservative reading; only ``u`` at or beyond the ``inf``
    limit maps to ``inf`` (the mixture never occurs).
    """
    out = np.full_like(u, np.inf)
    for i in range(u.shape[0]):
        cdf_vals = bundle.marginal_cdf_grid[i]
        occurs = u[i] < bundle.marginal_cdf_inf[i]
        beyond_grid = occurs & (u[i] >= cdf_vals[-1])
        within = occurs & ~beyond_grid
        out[i, within] = np.interp(u[i, within], cdf_vals, bundle.marginal_t_s)
        out[i, beyond_grid] = bundle.marginal_t_s[-1]
    return out


def sample_occurrence_times(
    expr: ResolvedExpr, bundle: HazardBundle, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Samples the expression's occurrence time: ``or`` = min of children, ``and`` = max of children.

    Returns ``(N, n_samples)`` times in seconds (``inf`` where the expression never occurs).

    Examples:
        >>> b = HazardBundle.constant_rate(
        ...     np.array([1]), np.array(["2020-01-01"], dtype="datetime64[us]"),
        ...     ["A", "B"], {"A": [0.7], "B": [0.7]},
        ... )
        >>> rng = np.random.default_rng(0)
        >>> both = ResolvedExpr.and_(ResolvedExpr.leaf(["A"]), ResolvedExpr.leaf(["B"]))
        >>> t = sample_occurrence_times(both, b, 4000, rng)
        >>> t.shape
        (1, 4000)

        The max of two iid Exp(0.7/day) draws has mean 1.5 / 0.7 days:

        >>> bool(abs(t.mean() / 86400 - 1.5 / 0.7) < 0.1)
        True
    """
    match expr.op:
        case "leaf" if expr.marginal:
            u = rng.random((len(bundle.subject_id), n_samples))
            return _marginal_quantile(bundle, u)
        case "leaf":
            idxs = [bundle._code_idx[c] for c in expr.codes]
            u = rng.random((len(bundle.subject_id), n_samples))
            return bundle.quantile(idxs, u)
        case "or":
            times = [sample_occurrence_times(c, bundle, n_samples, rng) for c in expr.children]
            return np.minimum.reduce(times)
        case "and":
            times = [sample_occurrence_times(c, bundle, n_samples, rng) for c in expr.children]
            return np.maximum.reduce(times)
        case _:
            raise ValueError(f"Unknown expression op {expr.op!r}.")


@dataclass(frozen=True)
class DecodeOptions:
    """Numerical knobs for the decode step.

    Attributes:
        n_quantiles: Deterministic quantile-averaging nodes for single-set (or single-marginal) bounds.
        n_mc_samples: Monte Carlo samples for structurally mixed bounds.
        seed: Monte Carlo seed.
    """

    n_quantiles: int = 128
    n_mc_samples: int = 512
    seed: int = 0


def score(query: MotorQuery, bundle: HazardBundle, options: DecodeOptions | None = None) -> np.ndarray:
    """Evaluates the query against the bundle: one probability per bundle row.

    Examples:
        >>> b = HazardBundle.constant_rate(
        ...     np.array([1, 2]), np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[us]"),
        ...     ["DEATH", "DISCHARGE"], {"DEATH": [0.1, 0.4], "DISCHARGE": [0.4, 0.1]},
        ... )
        >>> death = ResolvedExpr.leaf(["DEATH"])
        >>> discharge = ResolvedExpr.leaf(["DISCHARGE"])

        A fixed 30-day window is the label CDF at 30 days:

        >>> q = MotorQuery(kind="temporal", label=death, duration_days=30.0)
        >>> bool(np.allclose(score(q, b), 1 - np.exp(-np.array([0.1, 0.4]) * 30)))
        True

        "Death before the next discharge" with constant competing rates a (death) and c (discharge) is
        a / (a + c):

        >>> q = MotorQuery(kind="event_bound", label=death, bound=discharge)
        >>> score(q, b).round(3)
        array([0.2, 0.8])

        And "ever":

        >>> q = MotorQuery(kind="record_end", label=death)
        >>> score(q, b).round(3)
        array([1., 1.])
    """
    options = options or DecodeOptions()
    n = len(bundle.subject_id)

    if shared_codes(query.label, query.bound):
        return _score_shared_draws(query, bundle, options)

    match query.kind:
        case "temporal":
            t = np.full(n, query.duration_days * 86400.0)
            return np.asarray(expr_cdf(query.label, bundle, t), dtype=np.float64)
        case "record_end":
            t = np.full(n, np.inf)
            return np.asarray(expr_cdf(query.label, bundle, t), dtype=np.float64)
        case "event_bound":
            bound = query.bound
            if bound.is_single_set:
                u = (np.arange(options.n_quantiles) + 0.5) / options.n_quantiles
                t = bundle.quantile([bundle._code_idx[c] for c in bound.codes], np.tile(u, (n, 1)))
            elif bound.op == "leaf" and bound.marginal:
                u = (np.arange(options.n_quantiles) + 0.5) / options.n_quantiles
                t = _marginal_quantile(bundle, np.tile(u, (n, 1)))
            else:
                rng = np.random.default_rng(options.seed)
                t = sample_occurrence_times(bound, bundle, options.n_mc_samples, rng)
            return np.asarray(expr_cdf(query.label, bundle, t).mean(axis=1), dtype=np.float64)
        case _:
            raise ValueError(f"Unknown query kind {query.kind!r}.")


def _expr_times_shared(
    expr: ResolvedExpr, code_times: dict[str, np.ndarray], bundle: HazardBundle, rng: np.random.Generator
) -> np.ndarray:
    """The expression's occurrence time from per-code shared samples.

    Leaves take the min over their codes' shared draws; ``or`` = min of children, ``and`` = max of
    children; marginal leaves draw independently.
    """
    match expr.op:
        case "leaf" if expr.marginal:
            u = rng.random(next(iter(code_times.values())).shape)
            return _marginal_quantile(bundle, u)
        case "leaf":
            return np.minimum.reduce([code_times[c] for c in expr.codes])
        case "or":
            return np.minimum.reduce([_expr_times_shared(c, code_times, bundle, rng) for c in expr.children])
        case "and":
            return np.maximum.reduce([_expr_times_shared(c, code_times, bundle, rng) for c in expr.children])
        case _:
            raise ValueError(f"Unknown expression op {expr.op!r}.")


def _score_shared_draws(query: MotorQuery, bundle: HazardBundle, options: DecodeOptions) -> np.ndarray:
    """Monte Carlo with one occurrence-time draw per code per scenario, shared across every leaf.

    Used whenever a code appears in more than one leaf, where the closed-form compositions would treat one
    process as several independent ones. The window semantics are evaluated literally: the label occurs iff
    its expression's occurrence time is at or before the window's end (fixed duration, the bound expression's
    occurrence time — ties count, matching the inclusive window end — or infinity for a record-end window).
    """
    n = len(bundle.subject_id)
    rng = np.random.default_rng(options.seed)
    code_times = {
        c: bundle.quantile([bundle._code_idx[c]], rng.random((n, options.n_mc_samples))) for c in query.codes
    }
    t_label = _expr_times_shared(query.label, code_times, bundle, rng)
    match query.kind:
        case "temporal":
            end = query.duration_days * 86400.0
        case "record_end":
            end = np.inf
        case "event_bound":
            end = _expr_times_shared(query.bound, code_times, bundle, rng)
    return np.asarray((t_label <= end).mean(axis=1), dtype=np.float64)
