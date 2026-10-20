"""Decode correctness against a synthetic world where the model's assumptions hold exactly.

The decode step evaluates compositions of per-code first-occurrence distributions under code independence. In
a synthetic world whose codes truly ARE independent piecewise-exponential processes, those compositions are
exact, so the decoded probabilities must match Monte-Carlo ground truth computed by sampling first-occurrence
times and applying the window semantics literally.
"""

import numpy as np
import pytest

from aces_to_motor.evaluate import DecodeOptions, score
from aces_to_motor.hazards import HazardBundle
from aces_to_motor.query import MotorQuery, ResolvedExpr

N_ROWS = 40
N_MC = 60_000
DAY_S = 86400.0
CODES = ["A", "B", "C", "D"]


@pytest.fixture(scope="module")
def world():
    """Per-row two-bin rates for four codes, the wrapping bundle, and two independent time samples."""
    rng = np.random.default_rng(7)
    bin_edges_s = np.array([0.0, 30 * DAY_S, np.inf])
    # per-day rates in the two bins, varied across rows; C is rare, D is common
    scale = np.array([0.05, 0.03, 0.005, 0.2])
    rates_day = rng.uniform(0.2, 1.8, size=(N_ROWS, len(CODES), 2)) * scale[None, :, None]
    bundle = HazardBundle(
        subject_id=np.arange(N_ROWS),
        prediction_time=np.full(N_ROWS, np.datetime64("2020-01-01", "us")),
        bin_edges_s=bin_edges_s,
        rates=rates_day / DAY_S,
        codes=CODES,
    )

    # first-occurrence samples per (row, code, mc): invert the two-bin piecewise-exponential CDF
    def sample_times():
        u = rng.random((N_ROWS, len(CODES), N_MC))
        target = -np.log1p(-u)  # cumulative hazard to reach
        r1 = rates_day[..., 0][..., None] / DAY_S
        r2 = rates_day[..., 1][..., None] / DAY_S
        haz_bin1 = r1 * 30 * DAY_S
        return np.where(target <= haz_bin1, target / r1, 30 * DAY_S + (target - haz_bin1) / r2)

    # t2 is an independent copy: the marginal predicate is an independent process that merely
    # *distributes* like a uniformly drawn code, so its empirical simulation must not reuse t
    return bundle, sample_times(), sample_times()


def check(query, bundle, t_samples, label_fn, options=None, tol_sigma=5.0, extra_tol=0.0):
    """Decoded probabilities must match the MC ground truth within MC noise (plus stated slack)."""
    p = score(query, bundle, options)
    emp = label_fn(t_samples).mean(axis=-1)
    sigma = np.sqrt(np.maximum(emp * (1 - emp), 1e-4) / N_MC)
    err = np.abs(p - emp)
    assert (err < tol_sigma * sigma + extra_tol).all(), (
        f"max |decoded - empirical| = {err.max():.5f} at row {err.argmax()} "
        f"(decoded {p[err.argmax()]:.5f}, empirical {emp[err.argmax()]:.5f})"
    )


def test_temporal_single_set(world):
    """A union label in a fixed window is the summed-hazard CDF."""
    bundle, t, _ = world
    q = MotorQuery(kind="temporal", label=ResolvedExpr.leaf(["A", "B"]), duration_days=45.0)
    check(q, bundle, t, lambda t: np.minimum(t[:, 0], t[:, 1]) <= 45 * DAY_S)


def test_temporal_conjunction(world):
    """A disjoint conjunction label in a fixed window is the product of CDFs."""
    bundle, t, _ = world
    q = MotorQuery(
        kind="temporal",
        label=ResolvedExpr.and_(ResolvedExpr.leaf(["A"]), ResolvedExpr.leaf(["D"])),
        duration_days=20.0,
    )
    check(q, bundle, t, lambda t: (t[:, 0] <= 20 * DAY_S) & (t[:, 3] <= 20 * DAY_S))


def test_event_bound_single_set(world):
    """A single-code bound integrates the label CDF over the bound TTE."""
    bundle, t, _ = world
    q = MotorQuery(kind="event_bound", label=ResolvedExpr.leaf(["A"]), bound=ResolvedExpr.leaf(["D"]))
    check(q, bundle, t, lambda t: t[:, 0] < t[:, 3], options=DecodeOptions(n_quantiles=512))


def test_event_bound_union_bound(world):
    """A union bound is the min of its codes' first occurrences."""
    bundle, t, _ = world
    q = MotorQuery(kind="event_bound", label=ResolvedExpr.leaf(["A"]), bound=ResolvedExpr.leaf(["B", "D"]))
    check(
        q,
        bundle,
        t,
        lambda t: t[:, 0] < np.minimum(t[:, 1], t[:, 3]),
        options=DecodeOptions(n_quantiles=512),
    )


def test_event_bound_conjunction_bound_uses_mc(world):
    """A conjunction bound (max of TTEs) falls back to Monte Carlo."""
    bundle, t, _ = world
    q = MotorQuery(
        kind="event_bound",
        label=ResolvedExpr.leaf(["A"]),
        bound=ResolvedExpr.and_(ResolvedExpr.leaf(["B"]), ResolvedExpr.leaf(["D"])),
    )
    check(
        q,
        bundle,
        t,
        lambda t: t[:, 0] < np.maximum(t[:, 1], t[:, 3]),
        options=DecodeOptions(n_mc_samples=8192, seed=3),
        extra_tol=0.01,  # the decode-side MC has its own noise at 8192 samples
    )


def test_record_end_is_ever(world):
    """A record-end window decodes as the t -> inf limit."""
    bundle, _, _ = world
    q = MotorQuery(kind="record_end", label=ResolvedExpr.leaf(["C"]))
    # every code has positive last-bin hazard, so "ever" is 1 exactly
    assert np.allclose(score(q, bundle), 1.0)


def test_marginal_leaf_is_uniform_code_mixture(world):
    """A marginal leaf behaves as an independent uniformly-drawn-code mixture."""
    bundle, t, t2 = world
    # the marginal grid is the mean CDF over the four world codes; the empirical marginal label draws
    # a uniformly random code per MC sample
    grid = np.geomspace(0.1 * DAY_S, 3000 * DAY_S, 200)
    cdfs = np.stack([bundle.cdf([j], np.tile(grid, (N_ROWS, 1))) for j in range(len(CODES))], axis=0)
    bundle.marginal_t_s = np.concatenate([[0.0], grid])
    bundle.marginal_cdf_grid = np.concatenate([np.zeros((N_ROWS, 1)), cdfs.mean(axis=0)], axis=1)
    bundle.marginal_cdf_inf = np.ones(N_ROWS)

    rng = np.random.default_rng(11)
    drawn = rng.integers(0, len(CODES), size=(N_ROWS, N_MC))
    t_marginal = np.take_along_axis(t2, drawn[:, None, :], axis=1)[:, 0, :]

    q = MotorQuery(kind="temporal", label=ResolvedExpr.marginal_leaf(), duration_days=60.0)
    p = score(q, bundle)
    emp = (t_marginal <= 60 * DAY_S).mean(axis=1)
    assert np.abs(p - emp).max() < 0.01

    # and as a bound: P(A before the first occurrence of a uniformly drawn code)
    q = MotorQuery(kind="event_bound", label=ResolvedExpr.leaf(["A"]), bound=ResolvedExpr.marginal_leaf())
    p = score(q, bundle, DecodeOptions(n_quantiles=512))
    emp = (t[:, 0] < t_marginal).mean(axis=1)
    assert np.abs(p - emp).max() < 0.015  # grid interpolation adds a little bias


def test_shared_codes_between_label_and_bound_use_one_draw_per_code(world):
    """"Death before discharge-or-death": the shared code must not be sampled twice.

    With constant rates a (label A) and c (D), the true model-consistent value of P(A occurs by the first
    occurrence of {A, D}) is the competing-risks ratio a / (a + c); treating the label's A as independent of
    the bound's A would give a / (2a + c) instead.
    """
    bundle, t, _ = world
    q = MotorQuery(kind="event_bound", label=ResolvedExpr.leaf(["A"]), bound=ResolvedExpr.leaf(["A", "D"]))
    check(
        q,
        bundle,
        t,
        lambda t: t[:, 0] <= np.minimum(t[:, 0], t[:, 3]),
        options=DecodeOptions(n_mc_samples=8192, seed=5),
        extra_tol=0.012,
    )


def test_shared_codes_within_conjunction_use_one_draw_per_code(world):
    """And(leaf(A), leaf(A, B)) equals leaf(A)'s CDF under the model's own semantics."""
    bundle, t, _ = world
    q = MotorQuery(
        kind="temporal",
        label=ResolvedExpr.and_(ResolvedExpr.leaf(["A"]), ResolvedExpr.leaf(["A", "B"])),
        duration_days=25.0,
    )
    check(
        q,
        bundle,
        t,
        lambda t: t[:, 0] <= 25 * DAY_S,
        options=DecodeOptions(n_mc_samples=8192, seed=6),
        extra_tol=0.012,
    )


def test_marginal_bound_mass_beyond_grid_is_clamped_not_infinite(world):
    """Bound-TTE mass past the marginal grid's end must not decode as "bound never occurs"."""
    bundle, _, _ = world
    # a short grid: the mixture CDF reaches only 0.6 by the grid end, but 1.0 in the limit
    bundle.marginal_t_s = np.array([0.0, 10 * DAY_S])
    bundle.marginal_cdf_grid = np.tile(np.array([[0.0, 0.6]]), (N_ROWS, 1))
    bundle.marginal_cdf_inf = np.ones(N_ROWS)
    q = MotorQuery(kind="event_bound", label=ResolvedExpr.leaf(["C"]), bound=ResolvedExpr.marginal_leaf())
    p = score(q, bundle, DecodeOptions(n_quantiles=512))
    # every quantile of the bound is finite (<= the grid end for the clamped 40% tail), so the result
    # must stay near the label CDF at <= 10 days, far below the label's "ever occurs" value of ~1
    upper = bundle.cdf([2], np.full((N_ROWS, 1), 10 * DAY_S))[:, 0]
    assert (p <= upper + 1e-9).all()
    assert p.max() < 0.2
