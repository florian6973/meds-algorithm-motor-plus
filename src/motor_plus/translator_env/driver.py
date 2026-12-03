"""aces-to-motor, driven from the translator environment.

This file runs under the *translator* interpreter (`motor_plus._translator` provisions it), never in
the model environment: it imports aces-to-motor, ACES and `meds 0.4`, none of which the FEMR
environment may carry. Its only interface is files: a JSON request in, a JSON result and the
aces-to-motor bundle out.

Usage: `python driver.py encode|decode <request.json> <result.json>`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def _plain_code_set(code) -> set[str] | None:
    """The literal codes a plain predicate names, or None when it names a pattern (regex, values)."""
    if isinstance(code, str):
        return {code}
    if isinstance(code, dict) and set(code) == {"any"}:
        return {str(item) for item in code["any"]}
    return None


def _predicate_roles(normalized) -> dict[str, set[str]]:
    """Plain predicates the normalized task uses, by role: `label`, `bound` (event endpoints), `criteria`.

    Normalisation discards everything before the prediction time, including the trigger, which is
    replaced by a synthetic `index_event`. Predicates that only selected the cohort upstream -- the
    trigger, input-window criteria -- stay in the predicate table but cannot change the answered
    quantity, so their vocabulary restriction is not a relaxation of it.
    """
    import re

    from aces_relaxations import predicate_expr

    roles: dict[str, set[str]] = {"label": set(), "bound": set(), "criteria": set()}
    for window in normalized.windows.values():
        if window.label:
            roles["label"].add(window.label)
        roles["criteria"].update((window.has or {}).keys())
        for endpoint in (window.start, window.end):
            roles["bound"].update(re.findall(r"(?:->|<-)\s*([A-Za-z_][\w]*)", str(endpoint or "")))
    return {
        role: set().union(*(set(predicate_expr(normalized, name).leaves) for name in names - {"index_event"}))
        for role, names in roles.items()
    }


def encode(request: dict) -> dict:
    import polars as pl
    from aces_relaxations import normalize

    from aces_to_motor import ModelSpec, encode as encode_task
    from aces_to_motor.rebase import load_task_config
    from aces_to_motor.vocabulary import vocabulary_matches

    # Trigger-rooted criteria windows are re-anchored on the prediction time first (label-preserving),
    # which is what makes MEDS-DEV tasks such as mortality/in_icu/first_24h posable.
    task_cfg, prepass_notes = load_task_config(request["criteria_file"], request.get("predicates_file"))
    model = ModelSpec.from_dir(request["model_dir"])
    index = pl.read_parquet(request["index_file"])
    if set(index.columns) != {"subject_id", "prediction_time"}:
        raise ValueError(f"the encode index must carry keys only, got columns {index.columns}")
    options = request.get("options") or {}
    roles = _predicate_roles(normalize(task_cfg, allow_end_rooted=options.get("allow_end_rooted", True)))
    referenced = set().union(*roles.values())
    # `restrict_to_vocabulary` drops `value_min` / `value_max` (its default, a documented weakening),
    # and aces-to-motor does not note it: a MOTOR task head carries codes, not value bins. Recorded
    # here, by role, so the ledger can state its direction.
    value_constrained = {
        role: sorted(
            name
            for name in names
            if task_cfg.plain_predicates[name].value_min is not None
            or task_cfg.plain_predicates[name].value_max is not None
        )
        for role, names in roles.items()
    }

    # What the vocabulary restriction did to each predicate the answered quantity depends on,
    # recorded before `encode` rewrites the configuration. A literal code set that loses members is a
    # narrowed predicate; a pattern's requested set is unknown here, so it is reported as such rather
    # than as exact.
    restriction = {}
    if model.vocabulary is not None:
        matches = vocabulary_matches(task_cfg, model.vocabulary)
        for name, matched in sorted(matches.items()):
            if name not in referenced:
                continue
            requested = _plain_code_set(task_cfg.plain_predicates[name].code)
            restriction[name] = {
                "matched": sorted(matched),
                "requested": None if requested is None else sorted(requested),
                "dropped": None if requested is None else sorted(requested - set(matched)),
            }

    encoded = encode_task(task_cfg, model, index, options, prepass_notes)
    encoded.write(request["output_dir"])
    payload = encoded.payload
    return {
        "referenced_predicates": sorted(referenced),
        "value_constrained_predicates": value_constrained,
        "decoded_quantity": payload.describe(),
        "kind": payload.kind,
        "label": str(payload.label),
        "label_is_single_set": payload.label.is_single_set,
        "bound": None if payload.bound is None else str(payload.bound),
        "duration_days": payload.duration_days,
        "codes": list(payload.codes),
        "needs_marginal": bool(payload.needs_marginal),
        "notes": list(payload.notes),
        "criteria_branches": [str(branch) for branch in encoded.task.criteria_branches],
        "vocabulary_restriction": restriction,
    }


def decode(request: dict) -> dict:
    import polars as pl

    from aces_to_motor import decode as decode_bundle
    from aces_to_motor.evaluate import DecodeOptions

    index = pl.read_parquet(request["index_file"])
    options = DecodeOptions(**(request.get("options") or {}))
    predictions = decode_bundle(request["bundle_dir"], index, threshold=request["threshold"], options=options)
    predictions.write_parquet(request["output_file"])
    return {"rows": predictions.height}


def main() -> None:
    action, request_file, result_file = sys.argv[1:4]
    request = json.loads(Path(request_file).read_text())
    result = {"encode": encode, "decode": decode}[action](request)
    Path(result_file).write_text(json.dumps(result, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
