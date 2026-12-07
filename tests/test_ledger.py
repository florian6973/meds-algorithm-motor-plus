"""`relaxations.yaml` is built from what aces-to-motor did, and never claims more exactness than that."""

from motor_plus import _ledger as ledger

EXACT_SINGLE_CODE = {
    "decoded_quantity": "P(leaf(SIGNAL//POS) within 30.0 days of the prediction time)",
    "label": "leaf(SIGNAL//POS)",
    "label_is_single_set": True,
    "referenced_predicates": ["signal"],
    "vocabulary_restriction": {"signal": {"matched": ["SIGNAL//POS"], "requested": ["SIGNAL//POS"], "dropped": []}},
    "notes": [
        # The trigger only selected the cohort upstream; normalisation discards it.
        "vocabulary: predicate 'anchor' matches no model code; decoded as a uniformly drawn in-vocabulary code (marginal)",
    ],
}


def test_a_single_code_fixed_horizon_task_is_exact():
    built = ledger.build(EXACT_SINGLE_CODE)
    assert built.exact
    assert [step["name"] for step in built.steps] == ["normalize", "restrict_to_vocabulary"]


def test_an_out_of_vocabulary_label_predicate_is_a_relaxation():
    result = {
        **EXACT_SINGLE_CODE,
        "referenced_predicates": ["signal", "anchor"],
        "label_is_single_set": False,
    }
    built = ledger.build(result)
    assert not built.exact
    assert "out_of_vocabulary_predicate" in [step["name"] for step in built.steps]


def test_motor_reductions_map_to_their_kinds():
    result = {
        **EXACT_SINGLE_CODE,
        "notes": [
            "conditional independence: dropped condition branch 'gap: start + 1 day (death: (None, 0))'",
            "TTE stationarity: label window 'target' promoted to the prediction time, discarding 'gap'",
            "conjunction: ACES 'and' predicates match single events ...",
            "something a newer aces-to-motor says",
        ],
    }
    steps = {step["name"]: step for step in ledger.build(result).steps}
    assert steps["label_only"]["kind"] == "model_assumption"
    assert steps["tte_stationarity"]["direction"] == "unknown"
    assert steps["within_window_conjunction"]["direction"] == "weakening"
    # An unrecognised note is still recorded, and as unknown -- never silently dropped as exact.
    assert steps["unrecognised_note"]["direction"] == "unknown"


def test_a_narrowed_predicate_makes_the_restriction_inexact():
    result = {
        **EXACT_SINGLE_CODE,
        "vocabulary_restriction": {"signal": {"matched": ["A"], "requested": ["A", "B"], "dropped": ["B"]}},
    }
    built = ledger.build(result)
    assert not built.exact
    assert next(step for step in built.steps if step["name"] == "restrict_to_vocabulary")["direction"] == "unknown"


def test_dropped_value_bounds_are_a_directed_approximation():
    """`abnormally_low_sodium` (< 135) read as "any sodium" admits more positives: a weakening."""
    result = {
        **EXACT_SINGLE_CODE,
        "value_constrained_predicates": {"label": ["abnormally_low_sodium_1"], "bound": ["low_map"], "criteria": ["x"]},
    }
    built = ledger.build(result)
    steps = {step["name"]: step for step in built.steps}
    assert steps["drop_value_constraints_label"]["direction"] == "weakening"
    assert steps["drop_value_constraints_bound"]["direction"] == "strengthening"
    assert "drop_value_constraints_criteria" not in steps
    assert not built.exact


def test_the_prediction_time_rebase_is_a_leading_exact_step():
    """MEDS-DEV's trigger-rooted gap windows are rebased before normalization, preserving every label."""
    note = "rebase_on_prediction_time: gap: (trigger, trigger + 2 days] -> (input.end, input.end + 1 day] (label-preserving)"
    built = ledger.build({**EXACT_SINGLE_CODE, "notes": [note, *EXACT_SINGLE_CODE["notes"]]})
    assert built.steps[0] == {"name": "rebase_on_prediction_time", "kind": "label_preserving", "direction": "exact", "detail": note}
    assert built.steps[1]["name"] == "normalize"
    assert built.exact
