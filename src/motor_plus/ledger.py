"""`relaxations.yaml` for a MOTOR+ query, built from what aces-to-motor actually did.

aces-to-motor records every reduction it applies as a prose note on its query (and in
`relaxation_report.md`). This module turns those notes, plus the vocabulary restriction measured by
the translator driver, into the contract's ledger, using the step vocabulary recommended by the
implementation guide:

| step                                   | kind               | direction                      |
| -------------------------------------- | ------------------ | ------------------------------ |
| rebase_on_prediction_time (pre-pass)   | label_preserving   | exact                          |
| require_bounding_events + normalize    | label_preserving   | exact                          |
| vocabulary restriction                 | model_assumption   | exact / unknown (see below)    |
| value bounds dropped (label / bound)   | approximation      | weakening / strengthening      |
| out-of-vocabulary predicate (marginal) | model_assumption   | unknown                        |
| conditional independence (label_only)  | model_assumption   | unknown                        |
| TTE stationarity                       | model_assumption   | unknown                        |
| last_link_target, when not exact       | approximation      | unknown                        |
| event-bounded window never closing     | model_assumption   | unknown                        |
| shared codes across leaves             | model_assumption   | unknown                        |
| `and` as within-window conjunction     | model_assumption   | weakening                      |
| record-end window                      | model_assumption   | unknown                        |
| independence across label leaves       | model_assumption   | unknown                        |

A note this module does not recognise is still recorded, as `unknown`, so a newer aces-to-motor can
never produce a ledger that claims more exactness than it has.
"""

from __future__ import annotations

from typing import Any

from meds_model_contract import RelaxationLedger

QUERY_LANGUAGE = (
    "MOTOR first-occurrence time-to-event: per task-head code, a piecewise-exponential hazard over "
    "MOTOR's time bins from the prediction time, composed under code independence (aces-to-motor)"
)

_NOTE_RULES: tuple[tuple[str, str, str, str], ...] = (
    # (note prefix, step name, kind, direction)
    ("rebase_on_prediction_time:", "rebase_on_prediction_time", "label_preserving", "exact"),
    ("vocabulary:", "out_of_vocabulary_predicate", "model_assumption", "unknown"),
    ("conditional independence:", "label_only", "model_assumption", "unknown"),
    ("TTE stationarity:", "tte_stationarity", "model_assumption", "unknown"),
    ("target window:", "last_link_target", "approximation", "unknown"),
    ("event-bounded window:", "unbounded_when_bound_never_occurs", "model_assumption", "unknown"),
    ("shared codes:", "shared_occurrence_draws", "model_assumption", "unknown"),
    ("conjunction:", "within_window_conjunction", "model_assumption", "weakening"),
    ("the window runs to the end of the record", "record_end_as_infinity", "model_assumption", "unknown"),
)


def _unmatched_predicate(note: str) -> str | None:
    """The predicate named by aces-to-motor's "vocabulary: predicate 'x' matches no model code" note."""
    prefix = "vocabulary: predicate '"
    if not note.startswith(prefix):
        return None
    return note[len(prefix) :].split("'", 1)[0]


def _vocabulary_step(restriction: dict[str, Any]) -> dict[str, Any] | None:
    """The restriction is exact when every predicate kept every literal code it named."""
    if not restriction:
        return None
    narrowed = {name: entry["dropped"] for name, entry in restriction.items() if entry["dropped"]}
    patterns = sorted(name for name, entry in restriction.items() if entry["requested"] is None)
    if not narrowed and not patterns:
        return {
            "name": "restrict_to_vocabulary",
            "kind": "model_assumption",
            "direction": "exact",
            "detail": "every predicate code is a task-head code",
        }
    parts = []
    if narrowed:
        parts.append(f"codes outside the task head dropped from {sorted(narrowed)}")
    if patterns:
        parts.append(f"pattern predicates {patterns} resolved to the task-head codes they match")
    return {"name": "restrict_to_vocabulary", "kind": "model_assumption", "direction": "unknown", "detail": "; ".join(parts)}


def build(encode_result: dict[str, Any]) -> RelaxationLedger:
    # The prediction-time rebase rewrites the raw criteria before normalization, so its steps lead.
    notes = list(encode_result.get("notes") or [])
    rebase_notes = [note for note in notes if note.startswith("rebase_on_prediction_time:")]
    encode_result = {**encode_result, "notes": [note for note in notes if note not in rebase_notes]}
    steps: list[dict[str, Any]] = [
        {"name": "rebase_on_prediction_time", "kind": "label_preserving", "direction": "exact", "detail": note}
        for note in rebase_notes
    ]
    steps += [
        {
            "name": "normalize",
            "kind": "label_preserving",
            "direction": "exact",
            "detail": "require_bounding_events + normalize: re-rooted at the prediction time",
        }
    ]
    vocabulary = _vocabulary_step(encode_result.get("vocabulary_restriction") or {})
    if vocabulary is not None:
        steps.append(vocabulary)
    # Value bounds the task head cannot express. Dropping one widens the predicate's event set: on the
    # label that admits more positives (a weakening); on a window's bounding event the bound fires
    # earlier, shortening the window (a strengthening). Criteria predicates are omitted: `label_only`
    # already drops their branches.
    constrained = encode_result.get("value_constrained_predicates") or {}
    for role, direction in (("label", "weakening"), ("bound", "strengthening")):
        if constrained.get(role):
            steps.append(
                {
                    "name": f"drop_value_constraints_{role}",
                    "kind": "approximation",
                    "direction": direction,
                    "detail": f"value bounds of {constrained[role]} dropped: MOTOR's task head has codes, not value bins",
                }
            )
    referenced = set(encode_result.get("referenced_predicates") or [])
    for note in encode_result.get("notes") or []:
        # aces-to-motor notes every unmatched predicate, including ones that only selected the cohort
        # upstream (the trigger). Those cannot change the answered quantity, so they are not steps.
        unmatched = _unmatched_predicate(note)
        if unmatched is not None and referenced and unmatched not in referenced:
            continue
        rule = next((rule for rule in _NOTE_RULES if note.startswith(rule[0])), None)
        if rule is None:
            steps.append({"name": "unrecognised_note", "kind": "model_assumption", "direction": "unknown", "detail": note})
        else:
            steps.append({"name": rule[1], "kind": rule[2], "direction": rule[3], "detail": note})
    if not encode_result.get("label_is_single_set", True):
        steps.append(
            {
                "name": "independent_label_leaves",
                "kind": "model_assumption",
                "direction": "unknown",
                "detail": f"label {encode_result.get('label')} composed from per-leaf CDFs under independence",
            }
        )
    exact = all(step["direction"] == "exact" for step in steps)
    return RelaxationLedger(
        query_language=QUERY_LANGUAGE,
        decoded_quantity=str(encode_result["decoded_quantity"]),
        exact=exact,
        steps=tuple(steps),
    )
