"""The patients artifact's own record: what was fitted, on which population, and over which codes.

SPEC section 2.1 does not only require population statistics to be fitted on the training split -- it
requires an implementation whose fitting scope is not fully its own to *declare* that scope. MOTOR
fits two such statistics itself (the tokenizer vocabulary and the MOTOR task prefit), so this module
writes the declaration next to the artifact and every downstream manifest repeats it.

The fingerprint is the operational half of the same idea. Token ids and task-head indices only mean
something relative to the vocabulary and task map that produced them, so a checkpoint fine-tuned or
scored against a re-preprocessed cohort is not merely stale, it is wrong in a way that produces
numbers rather than errors.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

COHORT_FILE = "cohort.json"


def fingerprint(*, vocabulary: list[str], task_codes: list[str], time_bins: list[float]) -> str:
    """A digest over the code vocabulary, the task index map, and the time-bin boundaries.

    Order matters and is preserved: the vocabulary's position *is* the token id, and the task list's
    position *is* the head index. Hashing sorted sets would make two incompatible cohorts agree.
    """
    digest = hashlib.sha256()
    digest.update(b"vocab\n")
    for index, code in enumerate(vocabulary):
        digest.update(f"{index}\t{code}\n".encode())
    digest.update(b"tasks\n")
    for index, code in enumerate(task_codes):
        digest.update(f"{index}\t{code}\n".encode())
    digest.update(b"bins\n")
    for boundary in time_bins:
        digest.update(f"{boundary!r}\n".encode())
    return f"sha256:{digest.hexdigest()}"


def write(directory: Path | str, payload: dict[str, Any]) -> Path:
    path = Path(directory) / COHORT_FILE
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return path


def read(directory: Path | str) -> dict[str, Any]:
    path = Path(directory) / COHORT_FILE
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} does not exist; {directory} was not produced by this repository's preprocess_data"
        )
    return json.loads(path.read_text())


def fitting_scope(split_counts: dict[str, int], train_split: str) -> dict[str, Any]:
    """The section 2.1 declaration, in the manifest rather than in prose.

    Every quantity listed here is fitted over subjects, so every one of them is a transductive-leakage
    hazard if it sees more than the training split. Naming them individually is deliberate: a blanket
    "fitted on train" is not checkable, and the list is what a reviewer compares against the code.
    """
    return {
        "population": train_split,
        "subjects_by_split": split_counts,
        "fitted_on_training_split_only": [
            "tokenizer.vocabulary",
            "tokenizer.numeric_quantile_bins",
            "tokenizer.age_statistics",
            "motor_task.pretraining_task_selection",
            "motor_task.per_task_event_rates",
            "motor_task.time_bin_quantiles",
        ],
        "fitted_on_all_splits": [],
        "note": (
            "The MEDS dataset's own metadata/subject_splits.parquet defines the population; no split "
            "assignment is inferred, borrowed, or recomputed here."
        ),
    }


def predicate_codes(predicates_file: Path | str) -> tuple[list[str], list[str]]:
    """Literal codes and code regexes named by a MEDS-DEV predicates file.

    MOTOR derives no features from predicates -- its tokenizer is fitted over every code in the
    cohort, unsupervised -- so these are read for one purpose only: to check that the predicate
    vocabulary and the cohort's vocabulary come from the same ETL. That check is cheap and it catches
    the failure that otherwise shows up as a plausible-looking model trained against the wrong code
    space, which is a real hazard here: MEDS-DEV's MIMIC-IV predicates name codes shaped like
    `LAB//RESULT//50912//mg/dL`, while other MIMIC MEDS extracts in this project's orbit produce
    `LAB//51248//pg`.
    """
    import yaml

    document = yaml.safe_load(Path(predicates_file).read_text()) or {}
    literals: list[str] = []
    patterns: list[str] = []
    for definition in (document.get("predicates") or {}).values():
        if not isinstance(definition, dict):
            continue
        code = definition.get("code")
        if isinstance(code, str):
            literals.append(code)
        elif isinstance(code, dict) and isinstance(code.get("regex"), str):
            patterns.append(code["regex"])
    return sorted(set(literals)), sorted(set(patterns))


def predicate_coverage(
    predicates_file: Path | str, vocabulary: list[str], dataset_codes: list[str] | None = None
) -> dict[str, Any]:
    """How much of the predicate vocabulary the *dataset* has, and how much survives into the model.

    These are two different questions and an earlier version of this function conflated them, which
    made it answer the wrong one. It compared predicate codes against the fitted vocabulary alone, so
    a code the ETL does produce but the vocabulary truncated came back as "absent" -- indistinguishable
    from the ETL genuinely not producing it. Measured on the MEDS-DEV MIMIC-IV demo, 12 of 18 literal
    predicate codes looked absent that way, and **all** of the ones checked were in fact present in
    the data and merely missing from a 4,096-entry vocabulary.

    That distinction is the whole point of the check, because the two have opposite remedies:

    * missing from `dataset` -- the predicates file and the extract disagree about code naming. Task
      definitions built on those predicates will not resolve. Nothing this model can configure fixes
      it.
    * present in `dataset`, missing from `vocabulary` -- the model cannot represent a code the task
      cares about. Raising `preprocess.vocab_size` is the lever.

    Reported, never enforced: a demo extract legitimately lacks codes a full extract has, so a low
    number is evidence for a human rather than grounds for refusing to run.
    """
    import re

    literals, patterns = predicate_codes(predicates_file)
    in_vocabulary = set(vocabulary)
    in_dataset = set(dataset_codes) if dataset_codes is not None else None

    compiled = [(pattern, re.compile(pattern)) for pattern in patterns]
    matched_vocabulary = {code for code in literals if code in in_vocabulary}
    result: dict[str, Any] = {
        "literal_codes": len(literals),
        "literal_codes_in_vocabulary": len(matched_vocabulary),
        "regex_predicates": len(patterns),
        "regex_predicates_matching_vocabulary": sum(
            1 for _, regex in compiled if any(regex.search(code) for code in in_vocabulary)
        ),
        "interpretation": (
            "MOTOR derives no features from predicates. This records whether the predicates file and "
            "the dataset agree about code naming (an ETL question), and separately whether the fitted "
            "vocabulary can represent them (a vocab_size question)."
        ),
    }
    if in_dataset is None:
        result["literal_codes_absent_from_vocabulary"] = sorted(set(literals) - matched_vocabulary)[:25]
        return result

    matched_dataset = {code for code in literals if code in in_dataset}
    result.update(
        {
            "literal_codes_in_dataset": len(matched_dataset),
            "regex_predicates_matching_dataset": sum(
                1 for _, regex in compiled if any(regex.search(code) for code in in_dataset)
            ),
            # The ETL-disagreement signal: the predicates file names these and the extract has none.
            "literal_codes_absent_from_dataset": sorted(set(literals) - matched_dataset)[:25],
            # The vocab_size signal: the extract has these, the model cannot see them.
            "literal_codes_dropped_by_vocabulary": sorted(matched_dataset - matched_vocabulary)[:25],
        }
    )
    return result
