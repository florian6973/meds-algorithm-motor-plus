"""The prediction-time rebase is label-preserving, and makes MEDS-DEV's ICU mortality task posable.

The cohort (`synthetic_icu.py`) and the two task files (`tasks/`) are ported from
florian6973/meds-model-everyquery's tests, where the same rebase is checked the same way: on every row
the original task extracts, ACES must give the rebased task the same label.
"""

from datetime import datetime
from pathlib import Path

import polars as pl
import pytest
import yaml
from aces.config import PlainPredicateConfig, TaskExtractorConfig
from aces_relaxations import extract, is_future_only
from synthetic_icu import build_icu_dataset

from aces_to_motor import ModelSpec, encode
from aces_to_motor.rebase import STEP, load_task_config, rebase_on_prediction_time
from aces_to_motor.vocabulary import MARGINAL_CODE, matching_codes, restrict_to_vocabulary, vocabulary_matches

TASKS = Path(__file__).parent / "tasks"
PREDICATES = TASKS / "predicates.yaml"
MORTALITY = TASKS / "mortality_in_icu_first_24h.yaml"
HYPONATREMIA = TASKS / "hyponatremia_first_24h.yaml"
KEYS = ["subject_id", "prediction_time"]


@pytest.fixture(scope="module")
def raw_events(tmp_path_factory) -> pl.DataFrame:
    """The synthetic ICU cohort's raw MEDS events."""
    meds = build_icu_dataset(tmp_path_factory.mktemp("meds"))
    return pl.concat([pl.read_parquet(p) for p in sorted((meds / "data").rglob("*.parquet"))])


@pytest.mark.parametrize("task", [MORTALITY, HYPONATREMIA], ids=["mortality", "hyponatremia"])
def test_rebase_preserves_every_label_on_the_original_cohort(task, raw_events, tmp_path):
    """ACES gives the rebased task the same rows and labels as the original."""
    rebased, steps = rebase_on_prediction_time(yaml.safe_load(task.read_text()))
    assert steps and all(s["direction"] == "exact" for s in steps)
    rebased_file = tmp_path / "rebased.yaml"
    rebased_file.write_text(yaml.safe_dump(rebased))

    original = extract(TaskExtractorConfig.load(task, PREDICATES), raw_events)
    after = extract(TaskExtractorConfig.load(rebased_file, PREDICATES), raw_events)
    assert original.height > 20 and original["boolean_value"].n_unique() == 2
    joined = original.join(after, on=KEYS, how="left", suffix="_rebased")
    assert joined["boolean_value_rebased"].null_count() == 0, (
        "the rebased task must extract every original row"
    )
    assert (joined["boolean_value"] == joined["boolean_value_rebased"]).all()


def test_mortality_is_posable_only_after_the_rebase(tmp_path):
    """In-ICU mortality is rejected as written and encodes after the rebase, which is recorded first."""
    original = TaskExtractorConfig.load(MORTALITY, PREDICATES)
    assert not is_future_only(original), (
        "MEDS-DEV's in-ICU mortality hangs its label off a trigger-rooted gap"
    )

    cfg, notes = load_task_config(MORTALITY, PREDICATES)
    assert is_future_only(cfg)
    assert notes and notes[0].startswith(f"{STEP}: gap:")

    model = ModelSpec(
        tmp_path, metadata={"vocabulary": ["ICU_DISCHARGE//MICU", "ICU_DISCHARGE//SICU", "MEDS_DEATH"]}
    )
    index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 2)]})
    encoded = encode(cfg, model, index, None, notes)
    assert encoded.payload.notes[0] == notes[0], "the rebase is recorded first in the relaxation report"
    assert "rebase_on_prediction_time" in encoded.report
    assert encoded.payload.codes == ["ICU_DISCHARGE//MICU", "ICU_DISCHARGE//SICU", "MEDS_DEATH"]


def test_a_task_already_rooted_at_the_prediction_time_is_untouched(sample_task_criteria_fp):
    """No trigger-rooted window, no rewrite."""
    raw = yaml.safe_load(Path(sample_task_criteria_fp).read_text())
    assert rebase_on_prediction_time(raw) == (raw, [])


# ---------------------------------------------------------------------------------------------
# The vocabulary functions moved from aces-relaxations @ 8639ddd
# ---------------------------------------------------------------------------------------------


def test_restriction_maps_codes_regexes_and_lists_and_marks_unmatched_predicates_marginal():
    """Every restricted code is a vocabulary code or the marginal sentinel; value bounds are dropped."""
    cfg = TaskExtractorConfig.load(HYPONATREMIA, PREDICATES)
    vocabulary = ["LAB//NA//mEq/L", "MEDS_DEATH", "HOSPITAL_ADMISSION//EMERGENCY"]
    matches = vocabulary_matches(cfg, vocabulary)
    assert set(matches) == set(cfg.plain_predicates)
    assert all(set(codes) <= set(vocabulary) for codes in matches.values())
    restricted = restrict_to_vocabulary(TaskExtractorConfig.load(HYPONATREMIA, PREDICATES), vocabulary)
    for name, predicate in restricted.plain_predicates.items():
        assert predicate.value_min is None and predicate.value_max is None, f"{name} kept a value bound"
        code = predicate.code
        codes = [code] if isinstance(code, str) else code["any"]
        assert all(c == MARGINAL_CODE or c in vocabulary for c in codes), (name, code)


def test_matching_codes_resolves_a_regex_against_the_vocabulary():
    """A regex predicate resolves to the vocabulary codes it matches."""
    predicate = PlainPredicateConfig(code={"regex": "^ICU_DISCHARGE//.*"})
    assert matching_codes(predicate, ["ICU_DISCHARGE//MICU", "ICU_DISCHARGE//SICU", "MEDS_DEATH"]) == [
        "ICU_DISCHARGE//MICU",
        "ICU_DISCHARGE//SICU",
    ]


def test_unmatched_error_policy_raises():
    """`unmatched="error"` refuses a predicate matching no code."""
    cfg = TaskExtractorConfig.load(MORTALITY, PREDICATES)
    with pytest.raises(ValueError, match="match no vocabulary code"):
        restrict_to_vocabulary(cfg, ["UNRELATED"], unmatched="error")
