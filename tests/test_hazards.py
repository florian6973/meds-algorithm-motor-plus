"""The hazards runner's arithmetic, and its agreement with femr_runner and aces-to-motor.

The fidelity-critical claims are tested where they can fail:

* MOTOR's head emits base-2 log hazards, so the bundle's rate is `2 ** logit` (not `e ** logit`).
* For a single code over a fixed horizon -- the one aces-to-motor reduction that is exact -- the
  probability aces-to-motor's real decode returns from a bundle this runner wrote equals femr_runner's
  own readout, `scripts/eval.py:p_within`, on the same logits. That ties the two halves of the
  pipeline to the reference implementation through the actual file boundary.
* The vocabulary-mean CDF used for out-of-vocabulary predicates equals its brute-force definition.
"""

import json
from datetime import datetime

import numpy as np
import polars as pl
import pytest

from motor_plus import _hazards as hazards, _translator as translator


def femr_runner_p_within(rates: np.ndarray, time_bins, horizon_days: float) -> np.ndarray:
    """femr_runner @ 0890ff2 `scripts/eval.py:p_within`, verbatim except for its name."""
    H = horizon_days * 86400.0
    lo = np.asarray(time_bins[:-1], dtype=np.float64)
    width = np.asarray(time_bins[1:], dtype=np.float64) - lo
    dt = np.clip(H - lo, 0.0, width)
    cum = (rates * dt).sum(axis=1)
    return 1.0 - np.exp(-cum)


TIME_BINS = np.array([0.0, 2 * 86400.0, 10 * 86400.0, 45 * 86400.0, np.inf])


def test_rates_are_base_two_and_code_major():
    logits = np.array([[[0.0, 1.0], [-1.0, 2.0], [3.0, -2.0], [1.5, 0.5]]])  # (N=1, B=4, T=2)
    rates = hazards.rates_from_logits(logits)
    assert rates.shape == (1, 2, 4)
    np.testing.assert_allclose(rates[0, 0], 2.0 ** logits[0, :, 0])
    np.testing.assert_allclose(rates[0, 1], 2.0 ** logits[0, :, 1])


def test_bundle_decodes_to_femr_runners_readout(tmp_path):
    """Single code, fixed horizon: aces-to-motor's decode must equal eval.py's p_within exactly."""
    rng = np.random.default_rng(0)
    rows = 50
    logits = rng.normal(-21.0, 1.5, size=(rows, len(TIME_BINS) - 1, 3))  # ~1e-6/s base rates
    rates = hazards.rates_from_logits(logits)
    code_column = 1
    horizon_days = 30.0

    subjects = np.arange(1, rows + 1)
    times = np.array([datetime(2020, 1, 1)] * rows, dtype="datetime64[us]")
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    hazards.write_bundle(
        bundle,
        subject_id=subjects,
        prediction_time=times,
        bin_edges_s=TIME_BINS,
        rates=rates[:, [code_column], :],
        codes=["CODE//B"],
        marginal=None,
    )
    query = {
        "kind": "temporal",
        "label": {"op": "leaf", "codes": ["CODE//B"], "marginal": False},
        "duration_days": horizon_days,
        "bound": None,
        "codes": ["CODE//B"],
        "needs_marginal": False,
        "notes": [],
    }
    (bundle / "query.json").write_text(json.dumps(query))
    pl.DataFrame({"subject_id": subjects, "prediction_time": times}).write_parquet(bundle / "index.parquet")

    out = tmp_path / "decoded.parquet"
    translator.call(
        "decode",
        {
            "bundle_dir": str(bundle),
            "index_file": str(bundle / "index.parquet"),
            "output_file": str(out),
            "threshold": 0.5,
            "options": {},
        },
        workdir=tmp_path / "logs",
    )
    decoded = pl.read_parquet(out).sort("subject_id")["predicted_boolean_probability"].to_numpy()
    reference = femr_runner_p_within(np.exp2(logits[:, :, code_column]), TIME_BINS, horizon_days)
    # The bundle stores rates as float32 (aces-to-motor's own `HazardBundle.write` does too).
    np.testing.assert_allclose(decoded, reference, rtol=1e-5, atol=1e-7)
    assert reference.std() > 0.01, "the comparison must not be between two constants"


def test_mean_cdf_matches_its_definition():
    rng = np.random.default_rng(1)
    rates = np.exp2(rng.normal(-21.0, 1.0, size=(4, 7, len(TIME_BINS) - 1)))
    grid = hazards.marginal_grid(9)
    on_grid, at_infinity = hazards.mean_cdf(rates, TIME_BINS, grid, chunk=3)
    exposure = hazards.bin_exposure(TIME_BINS, grid)
    brute = np.array([[np.mean([1 - np.exp(-(rates[n, t] * exposure[k]).sum()) for t in range(7)]) for k in range(9)] for n in range(4)])
    np.testing.assert_allclose(on_grid, brute, rtol=1e-10)
    np.testing.assert_allclose(at_infinity, 1.0)  # every last-bin rate is positive


def test_malformed_bins_are_refused(tmp_path):
    with pytest.raises(ValueError, match="strictly increasing"):
        hazards.write_bundle(
            tmp_path,
            subject_id=np.array([1]),
            prediction_time=np.array(["2020-01-01"], dtype="datetime64[us]"),
            bin_edges_s=np.array([0.0, 10.0, 5.0, np.inf]),
            rates=np.zeros((1, 1, 3)),
            codes=["A"],
            marginal=None,
        )
