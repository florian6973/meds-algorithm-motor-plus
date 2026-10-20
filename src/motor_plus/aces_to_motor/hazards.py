"""The MOTOR-side probability engine: piecewise-exponential hazards in, window probabilities out.

MOTOR emits, per (subject, prediction time) row and per task-vocabulary code, a piecewise-constant hazard
rate over a fixed set of time bins. Everything this package decodes reduces to compositions of the induced
first-occurrence CDFs under the assumption that codes are independent:

- a *leaf* over a code set ``S`` first occurs with summed hazard, so ``F_S(t) = 1 - exp(-sum_c L_c(t))``;
- an ``or`` over independent sub-expressions occurs iff any occurs: ``1 - prod_j (1 - F_j(t))``;
- an ``and`` occurs (in the window sense; see below) iff all occur: ``prod_j F_j(t)``;
- a *marginal* leaf (a predicate outside the model's vocabulary) behaves like a uniformly drawn
  in-vocabulary code: its CDF is the mean CDF over the vocabulary, shipped on a fixed time grid;
- an *event-bounded* window ``(pt, T_B)`` is decoded as ``E[g(T_B)]`` where ``g`` is the label
  expression's CDF composition and ``T_B`` the bound expression's first-occurrence time.

Every one of these is an approximation of the original ACES semantics, inherited from the independence
assumption and (for ``and``) from reading ACES's same-event conjunction as within-window conjunction; the
event-bounded integral is evaluated exactly to quadrature precision (deterministic quantile averaging) or
by Monte Carlo, but neither makes the underlying quantity less approximate.

Hazard bundle conventions (see :class:`HazardBundle`): rates are per-second, base-e (a rate ``r`` over a
bin of length ``d`` seconds contributes ``r * d`` cumulative hazard); the last bin extends to infinity.
"""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HAZARDS_FILENAME = "hazards.npz"

# Beyond this many seconds (~200 years) every survival question is treated as "ever".
T_CAP_S = 200 * 365.25 * 86400.0


@dataclass
class HazardBundle:
    """Per-row, per-code piecewise-constant hazards, row-aligned with an index.

    Attributes:
        subject_id: ``(N,)`` int64.
        prediction_time: ``(N,)`` datetime64[us], paired with ``subject_id`` to identify index rows.
        bin_edges_s: ``(B + 1,)`` float64 seconds since the prediction time; ``bin_edges_s[0] == 0`` and
            ``bin_edges_s[-1]`` may be ``inf``.
        rates: ``(N, C, B)`` float64 per-second hazard rates.
        codes: The ``C`` code strings, in ``rates`` column order.
        marginal_t_s: ``(K,)`` float64 grid times (seconds), present when a marginal CDF was requested.
        marginal_cdf_grid: ``(N, K)`` mean first-occurrence CDF over the model's full task vocabulary at the
            grid times.
        marginal_cdf_inf: ``(N,)`` the same mean CDF in the ``t -> inf`` limit.

    Examples:
        >>> bundle = HazardBundle.constant_rate(
        ...     subject_id=np.array([1, 2]),
        ...     prediction_time=np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[us]"),
        ...     codes=["A", "B"],
        ...     rates_per_day={"A": [0.1, 0.2], "B": [0.0, 0.5]},
        ... )
        >>> bundle.rates.shape
        (2, 2, 1)
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     fp = bundle.write(tmp)
        ...     HazardBundle.read(tmp).rates.shape
        (2, 2, 1)
    """

    subject_id: np.ndarray
    prediction_time: np.ndarray
    bin_edges_s: np.ndarray
    rates: np.ndarray
    codes: list[str]
    marginal_t_s: np.ndarray | None = None
    marginal_cdf_grid: np.ndarray | None = None
    marginal_cdf_inf: np.ndarray | None = None
    _code_idx: dict[str, int] = field(init=False, repr=False)

    def __post_init__(self):
        """Validates array shapes and builds the code-column index."""
        self.bin_edges_s = np.asarray(self.bin_edges_s, dtype=np.float64)
        self.rates = np.asarray(self.rates, dtype=np.float64)
        _, c, b = self.rates.shape
        if len(self.codes) != c:
            raise ValueError(f"rates has {c} code columns but {len(self.codes)} codes were given.")
        if self.bin_edges_s.shape != (b + 1,):
            raise ValueError(f"rates has {b} bins but bin_edges_s has shape {self.bin_edges_s.shape}.")
        if self.bin_edges_s[0] != 0:
            raise ValueError("bin_edges_s must start at 0 (seconds since the prediction time).")
        self._code_idx = {c_: i for i, c_ in enumerate(self.codes)}

    @classmethod
    def constant_rate(
        cls,
        subject_id: np.ndarray,
        prediction_time: np.ndarray,
        codes: list[str],
        rates_per_day: dict[str, list[float]],
    ) -> "HazardBundle":
        """A single-bin (constant-rate) bundle, mostly for tests: one rate per code per row, in /day."""
        n = len(subject_id)
        rates = np.zeros((n, len(codes), 1))
        for j, code in enumerate(codes):
            rates[:, j, 0] = np.asarray(rates_per_day[code]) / 86400.0
        return cls(
            subject_id=np.asarray(subject_id),
            prediction_time=np.asarray(prediction_time),
            bin_edges_s=np.array([0.0, np.inf]),
            rates=rates,
            codes=list(codes),
        )

    def write(self, output_dir: str | Path) -> Path:
        """Writes the bundle as ``hazards.npz`` in ``output_dir`` and returns the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fp = output_dir / HAZARDS_FILENAME
        arrays = {
            "subject_id": self.subject_id,
            "prediction_time_us": self.prediction_time.astype("datetime64[us]").astype(np.int64),
            "bin_edges_s": self.bin_edges_s,
            "rates": self.rates.astype(np.float32),
            "codes": np.asarray(self.codes, dtype=object),
        }
        if self.marginal_t_s is not None:
            arrays["marginal_t_s"] = self.marginal_t_s
            arrays["marginal_mean_F"] = self.marginal_cdf_grid.astype(np.float32)
            arrays["marginal_F_inf"] = self.marginal_cdf_inf.astype(np.float32)
        np.savez_compressed(fp, **{k: np.asarray(v) for k, v in arrays.items()})
        return fp

    @classmethod
    def read(cls, path: str | Path) -> "HazardBundle":
        """Reads a bundle from ``hazards.npz`` (or a directory containing it)."""
        path = Path(path)
        if path.is_dir():
            path = path / HAZARDS_FILENAME
        with np.load(path, allow_pickle=True) as z:
            return cls(
                subject_id=z["subject_id"],
                prediction_time=z["prediction_time_us"].astype("datetime64[us]"),
                bin_edges_s=z["bin_edges_s"],
                rates=z["rates"].astype(np.float64),
                codes=[str(c) for c in z["codes"]],
                marginal_t_s=z.get("marginal_t_s"),
                marginal_cdf_grid=(
                    z["marginal_mean_F"].astype(np.float64) if "marginal_mean_F" in z else None
                ),
                marginal_cdf_inf=(z["marginal_F_inf"].astype(np.float64) if "marginal_F_inf" in z else None),
            )

    # ---------------------------------------------------------------- cumulative hazards and CDFs

    def _finite_edges(self) -> tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` bin edges with the infinite last edge capped at ``T_CAP_S``."""
        lo, hi = self.bin_edges_s[:-1], self.bin_edges_s[1:]
        return lo, np.where(np.isinf(hi), np.maximum(lo, T_CAP_S), hi)

    def cumhaz(self, code_idxs: list[int], t_s: np.ndarray) -> np.ndarray:
        """Summed cumulative hazard of a code set at times ``t_s``.

        Args:
            code_idxs: Column indices of the codes whose hazards add (independent first occurrence of any).
            t_s: ``(N, Q)`` (or broadcastable) times in seconds since the prediction time; ``inf`` allowed.

        Returns:
            ``(N, Q)`` cumulative hazards (``inf`` where the last-bin rate is positive and ``t`` is inf).

        Examples:
            >>> b = HazardBundle.constant_rate(
            ...     np.array([1]), np.array(["2020-01-01"], dtype="datetime64[us]"),
            ...     ["A", "B"], {"A": [0.5], "B": [0.25]},
            ... )
            >>> day = 86400.0
            >>> b.cumhaz([0], np.array([[day, 2 * day]]))
            array([[0.5, 1. ]])
            >>> b.cumhaz([0, 1], np.array([[day, np.inf]]))
            array([[0.75,  inf]])
        """
        t_s = np.asarray(t_s, dtype=np.float64)
        squeeze = t_s.ndim == 1
        if squeeze:
            t_s = t_s[:, None]
        rate = self.rates[:, code_idxs, :].sum(axis=1)  # (N, B)
        lo, finite_hi = self._finite_edges()

        # per-row cumulative hazard at each bin's left edge, then O(N*Q) evaluation via searchsorted
        seg = rate * (finite_hi - lo)[None, :]
        cum_lo = np.concatenate([np.zeros((rate.shape[0], 1)), np.cumsum(seg, axis=1)[:, :-1]], axis=1)
        t_clip = np.minimum(t_s, finite_hi[-1])
        idx = np.clip(np.searchsorted(lo, t_clip, side="right") - 1, 0, len(lo) - 1)
        out = np.take_along_axis(cum_lo, idx, axis=1) + np.take_along_axis(rate, idx, axis=1) * (
            t_clip - lo[idx]
        )
        if np.isinf(self.bin_edges_s[-1]):
            inf_t = np.isinf(t_s)
            if inf_t.any():
                last_rate = np.broadcast_to(rate[:, -1][:, None], out.shape)
                out = np.where(inf_t & (last_rate > 0), np.inf, out)
        return out[:, 0] if squeeze else out

    def cdf(self, code_idxs: list[int], t_s: np.ndarray) -> np.ndarray:
        """First-occurrence CDF of a code set: ``1 - exp(-cumhaz)``."""
        return -np.expm1(-self.cumhaz(code_idxs, t_s))

    def marginal_cdf(self, t_s: np.ndarray) -> np.ndarray:
        """The mean CDF over the model's full task vocabulary, interpolated from the shipped grid.

        Examples:
            >>> b = HazardBundle.constant_rate(
            ...     np.array([1]), np.array(["2020-01-01"], dtype="datetime64[us]"), ["A"], {"A": [0.1]}
            ... )
            >>> b.marginal_t_s = np.array([0.0, 100.0])
            >>> b.marginal_cdf_grid = np.array([[0.0, 0.5]])
            >>> b.marginal_cdf_inf = np.array([0.9])
            >>> b.marginal_cdf(np.array([[50.0, 200.0, np.inf]])).round(2)
            array([[0.25, 0.5 , 0.9 ]])
        """
        if self.marginal_t_s is None:
            raise ValueError("This bundle carries no marginal CDF grid, but the query needs one.")
        t_s = np.asarray(t_s, dtype=np.float64)
        squeeze = t_s.ndim == 1
        if squeeze:
            t_s = t_s[:, None]
        grid = self.marginal_t_s
        t_clip = np.clip(t_s, grid[0], grid[-1])
        idx = np.clip(np.searchsorted(grid, t_clip, side="right") - 1, 0, len(grid) - 2)
        g0, g1 = grid[idx], grid[idx + 1]
        with np.errstate(invalid="ignore", divide="ignore"):
            frac = np.where(g1 > g0, (t_clip - g0) / (g1 - g0), 0.0)
        v0 = np.take_along_axis(self.marginal_cdf_grid, idx, axis=1)
        v1 = np.take_along_axis(self.marginal_cdf_grid, idx + 1, axis=1)
        out = v0 + frac * (v1 - v0)
        out = np.where(np.isinf(t_s), self.marginal_cdf_inf[:, None], out)
        return out[:, 0] if squeeze else out

    # ---------------------------------------------------------------- first-occurrence sampling

    def quantile(self, code_idxs: list[int], u: np.ndarray) -> np.ndarray:
        """The first-occurrence time quantile function of a code set, vectorized over rows.

        Args:
            code_idxs: Column indices of the code set.
            u: ``(N, Q)`` (or broadcastable) probabilities in ``[0, 1)``.

        Returns:
            ``(N, Q)`` times in seconds; ``inf`` where the set's total hazard never reaches ``-log(1-u)``.

        Examples:
            >>> b = HazardBundle.constant_rate(
            ...     np.array([1]), np.array(["2020-01-01"], dtype="datetime64[us]"), ["A"], {"A": [0.5]}
            ... )
            >>> t = b.quantile([0], np.array([[0.393469]]))  # 1 - exp(-0.5): the 1-day point
            >>> (t / 86400).round(3)
            array([[1.]])
        """
        u = np.asarray(u, dtype=np.float64)
        target = -np.log1p(-u)  # (N, Q) cumulative hazard to reach

        rate = self.rates[:, code_idxs, :].sum(axis=1)  # (N, B)
        lo, finite_hi = self._finite_edges()
        seg = rate * (finite_hi - lo)[None, :]  # (N, B) hazard accrued per bin
        cum = np.concatenate([np.zeros((rate.shape[0], 1)), np.cumsum(seg, axis=1)], axis=1)  # (N, B+1)

        t = np.full_like(target, np.inf)
        for b in range(rate.shape[1]):
            r = rate[:, b][:, None]
            in_bin = (target > cum[:, b][:, None]) & (target <= cum[:, b + 1][:, None]) & (r > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cand = lo[b] + (target - cum[:, b][:, None]) / r
            t = np.where(in_bin, cand, t)
        # inside the (truly) infinite last bin, positive rate reaches any target eventually
        if np.isinf(self.bin_edges_s[-1]):
            r = rate[:, -1][:, None]
            beyond = (target > cum[:, -1][:, None]) & (r > 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                cand = finite_hi[-1] + (target - cum[:, -1][:, None]) / r
            t = np.where(beyond, cand, t)
        return t
