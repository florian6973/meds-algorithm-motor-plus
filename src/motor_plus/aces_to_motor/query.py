"""The MOTOR query payload: what `encode` writes and `decode` evaluates.

A relaxed, future-only ACES task reduces (via ``aces_relaxations``) to a single
:class:`~aces_relaxations.TargetWindow`: a label predicate counted in one window that starts at the prediction
time and ends either at a fixed offset, at the next occurrence of a bounding predicate, or at the end of the
record. This module resolves the predicate expressions of that window against the model's task vocabulary into
:class:`ResolvedExpr` trees over concrete code sets (with a ``marginal`` sentinel for predicates the
vocabulary cannot express) and packages everything as a JSON-serializable :class:`MotorQuery`.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from aces.config import TaskExtractorConfig
from aces_relaxations import PredicateExpr, TargetWindow

from .vocabulary import MARGINAL_CODE

QUERY_FILENAME = "query.json"


@dataclass(frozen=True)
class ResolvedExpr:
    """A predicate expression whose leaves are concrete code sets (or the marginal sentinel).

    Attributes:
        op: ``"leaf"``, ``"and"``, or ``"or"``.
        codes: The code set (leaves only). Empty for a marginal leaf.
        marginal: Whether this leaf stands for a predicate outside the model's vocabulary, decoded as a
            uniformly drawn in-vocabulary code (leaves only).
        children: The sub-expressions (``and`` / ``or`` only).

    Examples:
        >>> expr = ResolvedExpr.and_(ResolvedExpr.leaf(["A", "B"]), ResolvedExpr.marginal_leaf())
        >>> print(expr)
        and(leaf(A, B), marginal)
        >>> ResolvedExpr.from_dict(expr.to_dict()) == expr
        True
        >>> sorted(expr.all_codes)
        ['A', 'B']
        >>> expr.needs_marginal
        True
    """

    op: Literal["leaf", "and", "or"]
    codes: tuple[str, ...] = ()
    marginal: bool = False
    children: tuple["ResolvedExpr", ...] = ()

    @classmethod
    def leaf(cls, codes: list[str]) -> "ResolvedExpr":
        """A leaf over a concrete code set."""
        return cls("leaf", codes=tuple(sorted(codes)))

    @classmethod
    def marginal_leaf(cls) -> "ResolvedExpr":
        """A leaf standing for a predicate the vocabulary cannot express."""
        return cls("leaf", marginal=True)

    @classmethod
    def and_(cls, *children: "ResolvedExpr") -> "ResolvedExpr":
        """A conjunction (within-window: every sub-expression occurs in the window)."""
        return cls("and", children=tuple(children))

    @classmethod
    def or_(cls, *children: "ResolvedExpr") -> "ResolvedExpr":
        """A disjunction (any sub-expression occurs in the window)."""
        return cls("or", children=tuple(children))

    @property
    def all_codes(self) -> set[str]:
        """Every concrete code referenced anywhere in the expression."""
        out = set(self.codes)
        for child in self.children:
            out |= child.all_codes
        return out

    @property
    def needs_marginal(self) -> bool:
        """Whether any leaf is marginal."""
        return self.marginal or any(c.needs_marginal for c in self.children)

    @property
    def is_single_set(self) -> bool:
        """Whether the expression is one concrete code-set leaf (the closed-form-friendly case)."""
        return self.op == "leaf" and not self.marginal

    def to_dict(self) -> dict:
        """A JSON-serializable representation."""
        if self.op == "leaf":
            return {"op": "leaf", "codes": list(self.codes), "marginal": self.marginal}
        return {"op": self.op, "children": [c.to_dict() for c in self.children]}

    @classmethod
    def from_dict(cls, d: dict) -> "ResolvedExpr":
        """The inverse of ``to_dict``."""
        if d["op"] == "leaf":
            return cls("leaf", codes=tuple(d["codes"]), marginal=d["marginal"])
        return cls(d["op"], children=tuple(cls.from_dict(c) for c in d["children"]))

    def __str__(self) -> str:
        """Renders the expression compactly (``and(leaf(A), marginal)``)."""
        if self.op == "leaf":
            return "marginal" if self.marginal else f"leaf({', '.join(self.codes)})"
        return f"{self.op}({', '.join(str(c) for c in self.children)})"


def _predicate_codes(task_cfg: TaskExtractorConfig, name: str) -> list[str] | None:
    """The concrete codes of a plain predicate, or ``None`` when it carries the marginal sentinel."""
    pred = task_cfg.plain_predicates[name]
    code = pred.code
    match code:
        case str() if code == MARGINAL_CODE:
            return None
        case str():
            return [code]
        case dict() if set(code) == {"any"}:
            return list(code["any"])
        case _:
            raise ValueError(
                f"Predicate '{name}' has unresolved code spec {code!r}; run restrict_to_vocabulary first."
            )


def resolve_expr(task_cfg: TaskExtractorConfig, expr: PredicateExpr) -> ResolvedExpr:
    """Resolves a predicate expression's leaves to code sets, flattening ``or``s over concrete leaves.

    ``or`` branches over concrete leaves merge into a single leaf over the union of their codes (the first
    occurrence of "any of these codes" is itself a summed-hazard piecewise-exponential event, so this keeps
    the expression closed-form-friendly and avoids double counting shared codes). Marginal leaves and
    ``and`` branches are preserved.

    Examples:
        >>> from aces.config import DerivedPredicateConfig, EventConfig, PlainPredicateConfig, WindowConfig
        >>> cfg = TaskExtractorConfig(
        ...     predicates={
        ...         "a": PlainPredicateConfig("A"),
        ...         "bc": PlainPredicateConfig({"any": ["B", "C"]}),
        ...         "abc": DerivedPredicateConfig("or(a, bc)"),
        ...         "both": DerivedPredicateConfig("and(a, bc)"),
        ...     },
        ...     trigger=EventConfig("a"),
        ...     windows={"w": WindowConfig("trigger", "start + 1d", True, True, label="a")},
        ... )
        >>> from aces_relaxations import predicate_expr
        >>> print(resolve_expr(cfg, predicate_expr(cfg, "abc")))
        leaf(A, B, C)
        >>> print(resolve_expr(cfg, predicate_expr(cfg, "both")))
        and(leaf(A), leaf(B, C))
    """
    match expr.op:
        case "leaf":
            codes = _predicate_codes(task_cfg, expr.name)
            return ResolvedExpr.marginal_leaf() if codes is None else ResolvedExpr.leaf(codes)
        case "or":
            resolved = [resolve_expr(task_cfg, c) for c in expr.children]
            flat_codes: set[str] = set()
            others: list[ResolvedExpr] = []
            for r in resolved:
                if r.is_single_set:
                    flat_codes |= set(r.codes)
                else:
                    others.append(r)
            if not others:
                return ResolvedExpr.leaf(sorted(flat_codes))
            if flat_codes:
                others.insert(0, ResolvedExpr.leaf(sorted(flat_codes)))
            return ResolvedExpr.or_(*others)
        case "and":
            return ResolvedExpr.and_(*(resolve_expr(task_cfg, c) for c in expr.children))
        case _:
            raise ValueError(f"Unknown expression op {expr.op!r}.")


def shared_codes(*exprs: "ResolvedExpr | None") -> set[str]:
    """Codes that appear in more than one place across (and within) the given expressions.

    A code is "shared" when it occurs in two different leaves anywhere in the forest — across the
    label and bound, or across the children of an ``and`` — because the decode's closed-form
    compositions would then treat one stochastic process as two independent ones. Codes repeated only
    through ``or`` flattening never reach here (``resolve_expr`` unions them into one leaf).

    Examples:
        >>> a, ab = ResolvedExpr.leaf(["A"]), ResolvedExpr.leaf(["A", "B"])
        >>> sorted(shared_codes(ResolvedExpr.and_(a, ab)))
        ['A']
        >>> sorted(shared_codes(a, ab))
        ['A']
        >>> shared_codes(ResolvedExpr.or_(a, ResolvedExpr.marginal_leaf()), None)
        set()
    """
    from collections import Counter

    counts: Counter[str] = Counter()

    def visit(e: "ResolvedExpr | None") -> None:
        if e is None:
            return
        if e.op == "leaf":
            counts.update(set(e.codes))
        for child in e.children:
            visit(child)

    for expr in exprs:
        visit(expr)
    return {c for c, n in counts.items() if n > 1}


@dataclass
class MotorQuery:
    """Everything the decode step needs to turn a hazard bundle into label probabilities.

    Attributes:
        kind: The window form: ``"temporal"`` (fixed duration), ``"event_bound"`` (until the bound
            expression's first occurrence), or ``"record_end"`` (until the end of the record, decoded as
            the ``t -> inf`` limit).
        label: The label expression.
        duration_days: The window length (``temporal`` only).
        bound: The bounding expression (``event_bound`` only).
        codes: Every concrete code the hazard bundle must carry (sorted; the inference contract).
        needs_marginal: Whether the bundle must also carry the vocabulary-mean CDF grid.
        notes: Human-readable records of every approximation made between the original ACES task and this
            query (dropped branches, promoted windows, vocabulary rewrites, conjunction semantics, ...).

    Examples:
        >>> q = MotorQuery(
        ...     kind="temporal", label=ResolvedExpr.leaf(["MEDS_DEATH"]), duration_days=30.0,
        ...     notes=["example"],
        ... )
        >>> q2 = MotorQuery.from_dict(q.to_dict())
        >>> (q2.kind, q2.duration_days, str(q2.label), q2.codes)
        ('temporal', 30.0, 'leaf(MEDS_DEATH)', ['MEDS_DEATH'])
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = q.write(tmp)
        ...     print(MotorQuery.read(tmp).describe())
        P(leaf(MEDS_DEATH) within 30.0 days of the prediction time)
    """

    kind: Literal["temporal", "event_bound", "record_end"]
    label: ResolvedExpr
    duration_days: float | None = None
    bound: ResolvedExpr | None = None
    notes: list[str] = field(default_factory=list)
    codes: list[str] = field(init=False)
    needs_marginal: bool = field(init=False)

    def __post_init__(self):
        """Validates the window form and derives the code list and marginal flag."""
        if self.kind == "temporal" and self.duration_days is None:
            raise ValueError("A temporal query needs duration_days.")
        if self.kind == "event_bound" and self.bound is None:
            raise ValueError("An event-bound query needs a bound expression.")
        all_codes = self.label.all_codes | (self.bound.all_codes if self.bound else set())
        self.codes = sorted(all_codes)
        self.needs_marginal = self.label.needs_marginal or bool(self.bound and self.bound.needs_marginal)

    @classmethod
    def from_target_window(
        cls, task_cfg: TaskExtractorConfig, target: TargetWindow, notes: list[str] | None = None
    ) -> "MotorQuery":
        """Builds the query from a resolved :class:`~aces_relaxations.TargetWindow`."""
        notes = list(notes or [])
        if target.note != "exact":
            notes.append(f"target window: {target.note}")
        label = resolve_expr(task_cfg, target.label)
        if target.is_temporal:
            return cls(kind="temporal", label=label, duration_days=target.duration_days, notes=notes)
        if target.to_record_end:
            notes.append(
                "the window runs to the end of the record; MOTOR has no censoring notion, so this is "
                "decoded as the probability the label ever occurs (the t -> infinity limit)"
            )
            return cls(kind="record_end", label=label, notes=notes)
        return cls(
            kind="event_bound",
            label=label,
            bound=resolve_expr(task_cfg, target.bounding_event),
            notes=notes,
        )

    def describe(self) -> str:
        """A one-line description of the decoded quantity."""
        match self.kind:
            case "temporal":
                return f"P({self.label} within {self.duration_days} days of the prediction time)"
            case "record_end":
                return f"P({self.label} ever occurs after the prediction time)"
            case "event_bound":
                return f"P({self.label} before the first {self.bound} after the prediction time)"

    def to_dict(self) -> dict[str, Any]:
        """A JSON-serializable representation."""
        return {
            "kind": self.kind,
            "label": self.label.to_dict(),
            "duration_days": self.duration_days,
            "bound": self.bound.to_dict() if self.bound else None,
            "codes": self.codes,
            "needs_marginal": self.needs_marginal,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MotorQuery":
        """The inverse of ``to_dict``."""
        return cls(
            kind=d["kind"],
            label=ResolvedExpr.from_dict(d["label"]),
            duration_days=d["duration_days"],
            bound=ResolvedExpr.from_dict(d["bound"]) if d.get("bound") else None,
            notes=list(d.get("notes", [])),
        )

    def write(self, output_dir: str | Path) -> Path:
        """Writes ``query.json`` into ``output_dir`` and returns the file path."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        fp = output_dir / QUERY_FILENAME
        fp.write_text(json.dumps(self.to_dict(), indent=2))
        return fp

    @classmethod
    def read(cls, path: str | Path) -> "MotorQuery":
        """Reads a query from ``query.json`` (or a directory containing it)."""
        path = Path(path)
        if path.is_dir():
            path = path / QUERY_FILENAME
        return cls.from_dict(json.loads(path.read_text()))
