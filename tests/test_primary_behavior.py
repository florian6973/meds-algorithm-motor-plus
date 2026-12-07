"""Required model-owned proof that MOTOR+ performs its primary behavior: zero-shot ranking.

MOTOR+'s primary behavior is to answer an ACES task it was never trained on from its pre-training
head alone. The test asks two tasks of **one** pre-trained backbone, on the real command chain:

1. **The signal reaches the model's real featurization.** `SIGNAL//POS` must be in the pre-training
   task head -- the `vocabulary` the pretrain artifact publishes for aces-to-motor, read out of the
   artifact rather than asserted from the fixture. A code outside it would be decoded as aces-to-motor's
   "marginal" and could not carry a signal.
2. **The answered task is the asked one.** For a single code over a fixed horizon the reduction is
   exact, so `relaxations.yaml` must say `exact: true` with the code as the decoded quantity.
3. **Positive control.** `SIGNAL//POS` recurs through the whole timeline of half the subjects, so
   whether it occurs in the next 30 days is predictable from the past; the zero-shot probabilities
   must rank it.
4. **Negative control.** `NOISE//EVENT` has the same rate in every subject, so its future is
   independent of its past; the same backbone must *not* rank it. This is the zero-shot analogue of a
   shuffled-label control: nothing about the model or the fixture can separate the classes, so a
   separation there would indict the evaluation, not credit the model. It is also in the task head
   (checked), so it exercises the same code path as the signal, not the marginal one.

No label is used to fit anything. Labels are read only here, to score the predictions.
"""

import json

import numpy as np
import polars as pl
import pytest
import yaml

from .fixtures import NOISE_CODE, SIGNAL_CODE, build_zero_shot_dataset, tiny_config

pytestmark = pytest.mark.slow

# Enough pre-training for MOTOR's own objective to learn a code's recurrence on a 200-subject cohort.
# Test settings only; the real defaults live in `src/motor_plus/config.py`. Measured on CPU: ~3 minutes.
BEHAVIOR_CONFIG = tiny_config(
    pretrain={
        "final_layer_size": 32,
        "hidden_size": 64,
        "n_heads": 4,
        "intermediate_size": 128,
        "learning_rate": 1e-3,
        "num_train_epochs": 10.0,
    }
)

# With 160 held-out rows the standard error of a chance AUROC is about 0.05. Neither number is a
# portable performance claim about MOTOR.
MIN_SIGNAL_AUROC = 0.90
MAX_CONTROL_DEVIATION = 0.20


def _auroc(labels, scores) -> float:
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores))
    ranks[order] = np.arange(1, len(scores) + 1)
    # Average ranks over ties, so a constant predictor scores exactly 0.5.
    for value in np.unique(scores):
        tied = scores == value
        ranks[tied] = ranks[tied].mean()
    positives, negatives = labels.sum(), (1 - labels).sum()
    return float((ranks[labels == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def _score(artifacts) -> float:
    # The runner joined the evaluation labels after the algorithm wrote its probabilities.
    predictions = pl.read_parquet(artifacts["predict_zero_shot_direct"] / "predictions.parquet")
    labels = predictions["boolean_value"].to_numpy()
    assert 0 < labels.sum() < len(labels), "the fixture must produce both classes"
    return _auroc(labels, predictions["predicted_boolean_probability"].to_numpy())


def test_primary_behavior(profile, tmp_path):
    from .e2e import run_profile

    dataset = build_zero_shot_dataset(tmp_path / "dataset", n_train=200, n_tuning=40, n_held_out=160)

    def ask(task: str, **reuse):
        labels = dataset / "task_labels" / task
        artifacts, _ = run_profile(
            tmp_path / task,
            config=BEHAVIOR_CONFIG,
            external_meds_dir=dataset,
            external_index_dir=labels,
            external_evaluation_labels_dir=labels,
            external_task_criteria_file=dataset / "tasks" / f"{task}.yaml",
            external_predicates_file=dataset / "predicates.yaml",
            profile=profile,
            **reuse,
        )
        return artifacts

    signal = ask("signal")
    noise = ask("noise", data_dir=signal["preprocess_data"], pretrained_dir=signal["pretrain"])

    # 1. Both codes are in the pre-training task head the zero-shot readout uses.
    vocabulary = json.loads((signal["pretrain"] / "metadata.json").read_text())["vocabulary"]
    assert SIGNAL_CODE in vocabulary and NOISE_CODE in vocabulary, vocabulary

    # 2. Both reductions are exact, and decode the asked code.
    for result, code in ((signal, SIGNAL_CODE), (noise, NOISE_CODE)):
        relaxations = yaml.safe_load((result["predict_zero_shot_direct"] / "relaxations.yaml").read_text())
        assert relaxations["exact"] is True, relaxations
        assert f"leaf({code}) within 30.0 days" in relaxations["decoded_quantity"]

    # 3 and 4.
    signal_auroc, noise_auroc = _score(signal), _score(noise)
    assert signal_auroc >= MIN_SIGNAL_AUROC, f"zero-shot MOTOR did not rank the recurring code: {signal_auroc:.3f}"
    assert abs(noise_auroc - 0.5) <= MAX_CONTROL_DEVIATION, f"the unpredictable control separated: {noise_auroc:.3f}"
