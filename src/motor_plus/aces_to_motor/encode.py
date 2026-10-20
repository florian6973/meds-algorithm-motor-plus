"""Encode a future-only ACES task over an index into a MOTOR query bundle.

The MOTOR relaxation pipeline is fixed (its steps are the assumptions MOTOR forces, not options):

1. ``restrict_to_vocabulary`` (when the model declares a vocabulary): every plain predicate is rewritten
   into the task-vocabulary codes it matches; predicates matching none become the *marginal* sentinel,
   decoded as a uniformly drawn in-vocabulary code.
2. ``normalize``: the task is re-rooted at the prediction time and separated into the label branch and
   the condition branches.
3. ``label_only`` (conditional independence): every condition branch is dropped — MOTOR's per-code
   time-to-event distributions cannot condition on other codes' outcomes.
4. ``last_link_target`` (TTE stationarity): the label window is promoted to start at the prediction time,
   discarding the intermediate windows of the label branch, on the assumption that the model's TTE
   prediction now stands in for the prediction it would make at the label window's true start.

The result is a single :class:`~aces_relaxations.TargetWindow`, translated into a
:class:`~aces_to_motor.query.MotorQuery` payload. Every assumption is recorded in the payload's ``notes``
and in the bundle's ``relaxation_report.md``.
"""

import copy
import json
from collections.abc import Mapping
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from io import StringIO
from pathlib import Path
from typing import Any

import polars as pl
from aces.config import TaskExtractorConfig
from aces_relaxations import Branch, NormalizedTaskConfig, last_link_target, normalize, print_ACES

from .model import MODEL_NAME, ModelSpec
from .query import MotorQuery, shared_codes
from .schema import has_labels, validate_index
from .vocabulary import restrict_to_vocabulary, vocabulary_matches

INDEX_FILENAME = "index.parquet"
TASK_TREE_FILENAME = "task_tree.txt"
METADATA_FILENAME = "metadata.json"
REPORT_FILENAME = "relaxation_report.md"
INFERENCE_COMMAND_FILENAME = "inference_command.sh"


def label_only(normalized: NormalizedTaskConfig) -> Branch:
    """Drops every condition branch, keeping the label branch alone.

    Moved here from aces-relaxations @ 8639ddd (`reductions.label_only`); main dropped it because which
    branches a model may ignore is the model's assumption. This assumes the conditions are independent
    of the target, so conditioning on them would not change the target's distribution.

    Examples:
        >>> print(label_only(normalize(sample_ACES_cfg)))
        gap: start + 1 day -> target: start -> discharge_or_death; label=death
    """
    return normalized.label_branch


@dataclass
class EncodeOptions:
    """Options for the encode step.

    Attributes:
        unmatched: What to do with predicates matching no vocabulary code (see
            ``aces_relaxations.restrict_to_vocabulary``): ``"marginal"`` (default), ``"keep"``, or
            ``"error"``.
        allow_end_rooted: Whether normalization may keep guaranteeably-future look-back label windows
            end-rooted (the universal form).
    """

    unmatched: str = "marginal"
    allow_end_rooted: bool = True


def to_model_query(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    options: EncodeOptions | None = None,
    prepass_notes: list[str] | None = None,
) -> tuple[MotorQuery, NormalizedTaskConfig]:
    """Translates a future-only ACES configuration into a MOTOR query.

    Args:
        task_cfg: The (raw) ACES task configuration. It is not modified.
        model: The model the query is being encoded for; its ``vocabulary`` (when declared) restricts the
            predicates.
        options: Encode options.
        prepass_notes: Records of rewrites already applied to the raw criteria before loading (for
            example ``rebase.load_task_config``'s); they lead the query's notes.

    Returns:
        The MOTOR query payload and the normalized configuration it was reduced from.

    Examples:
        >>> query, normalized = to_model_query(sample_ACES_cfg, sample_model)
        >>> print(query.describe())
        P(leaf(MEDS_DEATH) before the first leaf(ICU_DISCHARGE, MEDS_DEATH) after the prediction time)
        >>> for note in query.notes:
        ...     print(f"- {note}")
        - conditional independence: dropped condition branch 'gap: start + 1 day
          (discharge_or_death: (None, 0), icu_admission: (None, 0))'
        - conditional independence: dropped condition branch 'gap: start + 1 day ->
          target_bounding_event: start -> discharge_or_death (discharge_or_death: (1, None))'
        - TTE stationarity: label window 'target' promoted to the prediction time, discarding
          'gap: start + 1 day'
        - event-bounded window: rows where the bound never occurs are decoded with an unbounded window
          (ACES would drop such rows)
        - shared codes: ['MEDS_DEATH'] appear in more than one expression leaf (label/bound or
          conjunction branches); decoded with one occurrence-time draw per code, shared across every
          leaf
        >>> query.codes
        ['ICU_DISCHARGE', 'MEDS_DEATH']

    A predicate matching no vocabulary code becomes marginal:

        >>> restricted = ModelSpec(Path("."), metadata={"vocabulary": ["MEDS_DEATH"]})
        >>> query, _ = to_model_query(sample_ACES_cfg, restricted)
        >>> print(query.describe())
        P(leaf(MEDS_DEATH) before the first or(leaf(MEDS_DEATH), marginal) after the prediction time)
        >>> query.needs_marginal
        True
    """
    options = options or EncodeOptions()
    task_cfg = copy.deepcopy(task_cfg)
    # Rewrites applied to the raw criteria before loading (``rebase.load_task_config``) come first.
    notes: list[str] = list(prepass_notes or [])

    if model.vocabulary is None:
        unresolved = [
            name
            for name, pred in task_cfg.plain_predicates.items()
            if not isinstance(pred.code, str) and set(pred.code or {}) != {"any"}
        ]
        if unresolved:
            raise ValueError(
                f"The model at {model.model_dir} declares no vocabulary (metadata.json with a "
                f"'vocabulary' list), but predicates {unresolved} use regex/value code specs that can "
                "only be resolved against one."
            )

    if model.vocabulary is not None:
        matches = vocabulary_matches(task_cfg, model.vocabulary)
        task_cfg = restrict_to_vocabulary(task_cfg, model.vocabulary, unmatched=options.unmatched)
        for name, codes in sorted(matches.items()):
            if not codes:
                notes.append(
                    f"vocabulary: predicate '{name}' matches no model code; decoded as a uniformly drawn "
                    "in-vocabulary code (marginal)"
                )

    normalized = normalize(task_cfg, allow_end_rooted=options.allow_end_rooted)

    for branch in normalized.criteria_branches:
        notes.append(f"conditional independence: dropped condition branch '{branch}'")

    label_branch = label_only(normalized)
    if len(label_branch.edges) > 1:
        dropped = " -> ".join(str(e) for e in label_branch.edges[:-1])
        notes.append(
            f"TTE stationarity: label window '{label_branch.terminal.name}' promoted to the prediction "
            f"time, discarding '{dropped}'"
        )

    target = last_link_target(normalized)
    if not target.is_temporal and not target.to_record_end:
        notes.append(
            "event-bounded window: rows where the bound never occurs are decoded with an unbounded window "
            "(ACES would drop such rows)"
        )

    query = MotorQuery.from_target_window(task_cfg, target, notes)
    overlap = shared_codes(query.label, query.bound)
    if overlap:
        query.notes.append(
            f"shared codes: {sorted(overlap)[:5]} appear in more than one expression leaf (label/bound "
            "or conjunction branches); decoded with one occurrence-time draw per code, shared across "
            "every leaf"
        )
    if "and(" in f"{query.label}{query.bound or ''}":
        query.notes.append(
            "conjunction: ACES 'and' predicates match single events satisfying every part; under code "
            "independence this is decoded as every part occurring somewhere in the window (a weakening)"
        )
    return query, normalized


def write_payload(payload: MotorQuery, output_dir: Path, model: ModelSpec | None = None) -> None:
    """Writes the MOTOR query payload (and the rendered inference command) into the bundle directory.

    The bundle then contains everything MOTOR-side inference needs: ``index.parquet`` (who and when),
    ``query.json`` (which codes and whether the marginal grid is needed). The inference command is rendered
    from the model's ``inference_command_template`` metadata (with ``{bundle_dir}`` and ``{model_dir}``
    placeholders), when present.
    """
    output_dir = Path(output_dir)
    payload.write(output_dir)
    template = (model.metadata if model else {}).get("inference_command_template")
    if template:
        # plain token replacement, not str.format: shell templates legitimately contain braces
        cmd = template.replace("{bundle_dir}", str(output_dir)).replace("{model_dir}", str(model.model_dir))
        fp = output_dir / INFERENCE_COMMAND_FILENAME
        fp.write_text("#!/usr/bin/env bash\n# Run MOTOR inference for this bundle:\n" + cmd + "\n")


@dataclass
class EncodedQuery:
    """Everything needed to drive model inference for one task over one index.

    Attributes:
        task: The normalized task configuration the query was reduced from.
        index: The validated index dataframe (with labels, if provided).
        model: The model the query was encoded for.
        payload: The MOTOR query payload.
        options: The encode options used.
    """

    task: NormalizedTaskConfig
    index: pl.DataFrame
    model: ModelSpec
    payload: MotorQuery
    options: EncodeOptions = field(default_factory=EncodeOptions)

    @property
    def task_tree(self) -> str:
        """The normalized task configuration rendered as a tree."""
        strio = StringIO()
        with redirect_stdout(strio):
            print_ACES(self.task)
        return strio.getvalue()

    @property
    def report(self) -> str:
        """A human-readable record of the reduction: the decoded quantity and every assumption made."""
        lines = [
            f"# {MODEL_NAME} relaxation report",
            "",
            f"Decoded quantity: **{self.payload.describe()}**",
            "",
            "Normalized task (before the MOTOR reduction):",
            "",
            "```",
            self.task_tree.rstrip(),
            "```",
            "",
            "Assumptions and approximations applied:",
            "",
        ]
        lines.extend(f"- {note}" for note in self.payload.notes)
        if not self.payload.notes:
            lines.append("- none: the task is directly expressible in MOTOR's query language")
        return "\n".join(lines) + "\n"

    def write(self, output_dir: str | Path) -> Path:
        """Writes the index, task tree, metadata, report, and query payload into ``output_dir``.

        Examples:
            >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
            >>> query, normalized = to_model_query(sample_ACES_cfg, sample_model)
            >>> encoded = EncodedQuery(task=normalized, index=index, model=sample_model, payload=query)
            >>> with tempfile.TemporaryDirectory() as tmp:
            ...     out = encoded.write(tmp)
            ...     print_directory(out)
            ...     print(json.loads((out / "metadata.json").read_text())["codes"])
            ├── index.parquet
            ├── metadata.json
            ├── query.json
            ├── relaxation_report.md
            └── task_tree.txt
            ['ICU_DISCHARGE', 'MEDS_DEATH']
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        self.index.write_parquet(output_dir / INDEX_FILENAME)
        (output_dir / TASK_TREE_FILENAME).write_text(self.task_tree)
        (output_dir / REPORT_FILENAME).write_text(self.report)
        metadata = {
            "model": MODEL_NAME,
            "model_dir": str(self.model.model_dir),
            "n_index_rows": len(self.index),
            "has_labels": has_labels(self.index),
            "codes": self.payload.codes,
            "needs_marginal": self.payload.needs_marginal,
        }
        (output_dir / METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))

        write_payload(self.payload, output_dir, self.model)

        return output_dir


def encode(
    task_cfg: TaskExtractorConfig,
    model: ModelSpec,
    index_df: pl.DataFrame,
    options: EncodeOptions | Mapping[str, Any] | None = None,
    prepass_notes: list[str] | None = None,
) -> EncodedQuery:
    """Encodes a future-only ACES task over an index into a MOTOR query bundle.

    Args:
        task_cfg: The (raw) ACES task configuration. It must be guaranteeably future-only.
        model: The model to encode for.
        index_df: The ``(subject_id, prediction_time[, boolean_value])`` rows to run inference over.
        options: Encode options (an :class:`EncodeOptions` or a mapping of its fields).
        prepass_notes: Records of rewrites already applied to the raw criteria before loading (see
            :func:`aces_to_motor.rebase.load_task_config`); they lead the relaxation report.

    Returns:
        The encoded query.

    Raises:
        ValueError: If the index is malformed or the task is not future-only.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> encoded = encode(sample_ACES_cfg, sample_model, index)
        >>> print(encoded.payload.describe())
        P(leaf(MEDS_DEATH) before the first leaf(ICU_DISCHARGE, MEDS_DEATH) after the prediction time)

    Validation runs before translation:

        >>> encode(sample_ACES_cfg, sample_model, pl.DataFrame({"subject_id": [1]}))
        Traceback (most recent call last):
            ...
        ValueError: Index is missing required columns: ['prediction_time'].
    """
    if options is None:
        options = EncodeOptions()
    elif not isinstance(options, EncodeOptions):
        options = EncodeOptions(**dict(options))

    index_df = validate_index(index_df)
    payload, normalized = to_model_query(task_cfg, model, options, prepass_notes)
    return EncodedQuery(normalized, index_df, model, payload, options)
