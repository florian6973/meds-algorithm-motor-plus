"""Import-time femr 0.2.4 patches in motor_plus._femr_runner."""

import collections

import femr.models.tasks
import femr.models.tokenizer.hierarchical_tokenizer as hierarchical_tokenizer
import femr.stat_utils

from motor_plus import _femr_runner as femr_runner


def _shard(**ages):
    stats = {}
    for key, value in ages.items():
        stats[key] = femr.stat_utils.OnlineStatistics()
        stats[key].add(1.0, value)
    return {"age_stats": stats, "code_counts": collections.defaultdict(float), "property_samples": {}}


def test_exact_windowing_is_off_by_default_and_switchable():
    # Off = femr's own MOTORTask.needs_exact (False). Pretrain sets the switch from its settings on
    # every run, so check femr's original rather than whatever an earlier test in this process left.
    assert femr_runner._MOTOR_NEEDS_EXACT(object()) is False
    try:
        femr_runner.set_exact_windowing(True)
        assert femr.models.tasks.MOTORTask.needs_exact(object())
    finally:
        femr_runner.set_exact_windowing(False)
    assert not femr.models.tasks.MOTORTask.needs_exact(object())
    # Scoring is exact in femr itself, independent of the pretraining setting.
    assert femr.models.tasks.LabeledSubjectTask.needs_exact(object())


def test_tokenizer_reducer_keeps_age_stats_when_an_empty_shard_comes_first():
    # A meds_reader shard with none of a filtered subset's subjects reduces first: unpatched, the
    # merge iterates its (empty) keys and drops every other shard's age statistics.
    merged = hierarchical_tokenizer.agg_statistics(_shard(), _shard(age=10.0, delta=2.0))
    merged = hierarchical_tokenizer.agg_statistics(merged, _shard(age=20.0, delta=4.0))
    assert sorted(merged["age_stats"]) == ["age", "delta"]
    assert merged["age_stats"]["age"].mean() == 15.0
    assert merged["age_stats"]["delta"].mean() == 3.0
