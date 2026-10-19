"""aces-to-motor, driven from the translator environment.

This file runs under the *translator* interpreter (`motor_plus.translator` provisions it), never in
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


def _referenced_plain_predicates(normalized) -> set[str]:
    """Plain predicates the normalized task actually uses: label, criteria, and event-bound endpoints.

    Normalisation discards everything before the prediction time, including the trigger, which is
    replaced by a synthetic `index_event`. Predicates that only selected the cohort upstream -- the
    trigger, input-window criteria -- stay in the predicate table but cannot change the answered
    quantity, so their vocabulary restriction is not a relaxation of it.
    """
    import re

    from aces_relaxations import leaf_predicates

    names: set[str] = set()
    for window in normalized.windows.values():
        if window.label:
            names.add(window.label)
        names.update((window.has or {}).keys())
        for endpoint in (window.start, window.end):
            names.update(re.findall(r"(?:->|<-)\s*([A-Za-z_][\w]*)", str(endpoint or "")))
    plain: set[str] = set()
    for name in names - {"index_event"}:
        plain |= set(leaf_predicates(normalized, name))
    return plain


def encode(request: dict) -> dict:
    import polars as pl
    from aces.config import TaskExtractorConfig
    from aces_relaxations import normalize, vocabulary_matches

    from aces_to_motor import ModelSpec, encode as encode_task

    task_cfg = TaskExtractorConfig.load(request["criteria_file"], request.get("predicates_file"))
    model = ModelSpec.from_dir(request["model_dir"])
    index = pl.read_parquet(request["index_file"])
    if set(index.columns) != {"subject_id", "prediction_time"}:
        raise ValueError(f"the encode index must carry keys only, got columns {index.columns}")
    options = request.get("options") or {}
    referenced = _referenced_plain_predicates(normalize(task_cfg, allow_end_rooted=options.get("allow_end_rooted", True)))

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

    encoded = encode_task(task_cfg, model, index, options)
    encoded.write(request["output_dir"])
    payload = encoded.payload
    return {
        "referenced_predicates": sorted(referenced),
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
