"""Re-anchor trigger-rooted temporal windows on the prediction time, before normalization.

MEDS-DEV tasks anchor criteria windows at the trigger (``gap: start: trigger, end: start + 48h``) while
the prediction time is ``trigger + 24h``. aces-relaxations then rejects the task as not guaranteeably
future-only (the label hangs off such a window), or drops the window as pre-prediction cohort selection
and loses its future half. On every row the original configuration extracts, this rewrite gives the
same label: a window ``(trigger, trigger + L]`` with ``L > Δ`` becomes ``(t₀, t₀ + (L - Δ)]`` with the
same end, keeping only *never* constraints, which hold over every part of the window on a cohort row
(``tests/test_rebase.py`` checks this against ACES).

Ported from florian6973/meds-model-everyquery (``src/everyquery/aces_to_eq/rebase.py``), where the
EveryQuery translator uses it for the same reason. It is model-independent and belongs in
aces-relaxations, shared by both translators; it lives here until it moves there.
"""

from __future__ import annotations

import copy
import re
import tempfile
from datetime import timedelta
from pathlib import Path
from typing import Any

import yaml
from aces.config import TaskExtractorConfig
from aces.utils import parse_timedelta
from aces_relaxations.branches import render_timedelta

STEP = "rebase_on_prediction_time"
_OFFSET = re.compile(r"^\s*(trigger|start)\s*\+\s*(.+?)\s*$")


def _offset(expr: Any, anchor: str) -> timedelta | None:
    if not isinstance(expr, str):
        return None
    match = _OFFSET.match(expr)
    if match is None or match[1] != anchor:
        return None
    return parse_timedelta(match[2])


def _is_trigger(expr: Any) -> bool:
    return isinstance(expr, str) and expr.strip() == "trigger"


def _parse_constraint(value: Any) -> tuple[int | None, int | None]:
    lo, hi = (part.strip() for part in str(value).strip("() ").split(","))
    return (None if lo == "None" else int(lo), None if hi == "None" else int(hi))


def prediction_offset(window: dict[str, Any]) -> timedelta | None:
    """``Δ`` when the prediction time is ``trigger + Δ`` through this (index) window, else ``None``."""
    side = window.get("index_timestamp")
    start, end = window.get("start"), window.get("end")
    if side == "end":
        if (delta := _offset(end, "trigger")) is not None:
            return delta
        if _is_trigger(start):
            return _offset(end, "start")
    if side == "start":
        if _is_trigger(start):
            return timedelta(0)
        return _offset(start, "trigger")
    return None


def rebase_on_prediction_time(criteria: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the rewritten raw criteria and one step per rewritten window.

    Examples:
        >>> criteria = {"trigger": "adm", "windows": {
        ...     "input": {"start": None, "end": "trigger + 24h", "start_inclusive": True,
        ...               "end_inclusive": True, "index_timestamp": "end"},
        ...     "gap": {"start": "trigger", "end": "start + 48h", "start_inclusive": False,
        ...             "end_inclusive": True, "has": {"death": "(None, 0)", "lab": "(1, None)"}},
        ...     "target": {"start": "gap.end", "end": "start + 1d", "start_inclusive": False,
        ...                "end_inclusive": True, "label": "death"}}}
        >>> rebased, steps = rebase_on_prediction_time(criteria)
        >>> for key, value in rebased["windows"]["gap"].items():
        ...     print(f"{key}: {value}")
        start: input.end
        end: start + 1 day
        start_inclusive: False
        end_inclusive: True
        has: {'death': '(None, 0)'}
        >>> steps[0]["direction"], rebased["windows"]["target"]["start"]
        ('exact', 'gap.end')
    """
    windows = criteria.get("windows") or {}
    indexed = [(name, window) for name, window in windows.items() if window.get("index_timestamp")]
    if len(indexed) != 1:
        return criteria, []
    index_name, index_window = indexed[0]
    delta = prediction_offset(index_window)
    if delta is None:
        return criteria, []
    node = f"{index_name}.{index_window['index_timestamp']}"

    rebased = copy.deepcopy(criteria)
    steps = []
    for name, window in rebased["windows"].items():
        if name == index_name or window.get("label") or not _is_trigger(window.get("start")):
            continue
        length = _offset(window.get("end"), "start")
        if length is None or length <= delta:
            continue
        kept, dropped = {}, []
        for predicate, constraint in (window.get("has") or {}).items():
            _, hi = _parse_constraint(constraint)
            (kept.__setitem__(predicate, constraint) if hi == 0 else dropped.append(predicate))
        new_window = {
            "start": node,
            "end": f"start + {render_timedelta(length - delta)}",
            "start_inclusive": False,
            "end_inclusive": window.get("end_inclusive", True),
        }
        if kept:
            new_window["has"] = kept
        rebased["windows"][name] = new_window
        detail = (
            f"{name}: (trigger, trigger + {render_timedelta(length)}] -> "
            f"({node}, {node} + {render_timedelta(length - delta)}]"
        )
        if dropped:
            detail += f"; constraints only checkable over the whole window dropped: {sorted(dropped)}"
        steps.append({"name": STEP, "kind": "label_preserving", "direction": "exact", "detail": detail})
    return rebased, steps


def load_task_config(
    criteria_fp: str | Path, predicates_fp: str | Path | None = None, *, rebase: bool = True
) -> tuple[TaskExtractorConfig, list[str]]:
    """Load an ACES task, first rebasing trigger-rooted windows on the prediction time.

    Returns the configuration and one note per rewritten window (``"rebase_on_prediction_time: ..."``),
    which ``encode`` records ahead of the reductions in the relaxation report.

    Examples:
        >>> cfg, notes = load_task_config(sample_task_criteria_fp)
        >>> notes  # the sample task's windows are already rooted at the prediction time
        []
    """
    if not rebase:
        return TaskExtractorConfig.load(
            Path(criteria_fp), None if predicates_fp is None else Path(predicates_fp)
        ), []
    raw = yaml.safe_load(Path(criteria_fp).read_text())
    rebased, steps = rebase_on_prediction_time(raw)
    if not steps:
        return TaskExtractorConfig.load(
            Path(criteria_fp), None if predicates_fp is None else Path(predicates_fp)
        ), []
    with tempfile.TemporaryDirectory() as tmp:
        rebased_fp = Path(tmp) / Path(criteria_fp).name
        rebased_fp.write_text(yaml.safe_dump(rebased, sort_keys=False))
        cfg = TaskExtractorConfig.load(rebased_fp, None if predicates_fp is None else Path(predicates_fp))
    return cfg, [f"{STEP}: {step['detail']} (label-preserving)" for step in steps]
