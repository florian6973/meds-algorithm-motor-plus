"""A checkpoint femr_runner trained is adoptable as the pretrained artifact.

femr_runner writes `motor_model/{dictionary.msgpack, motor_task.pkl}` and `tmp_trainer/<run>/` (the
`save_pretrained` directory, alongside `checkpoint-*` subdirectories). The test builds that layout
with the ported femr_runner functions -- untrained weights are enough, adoption is about provenance
and compatibility -- adopts it, and scores a task through it end to end.
"""

import json
from pathlib import Path

import pytest

from meds_algorithm.conformance.assertions import assert_prediction_keys

from motor_plus import _femr_runner as femr_runner
from motor_plus.config import MOTORPlusConfig
from motor_plus.motor_plus import create_repository

from .fixtures import build_zero_shot_dataset, tiny_config

pytestmark = pytest.mark.slow


def _femr_runner_layout(root: Path, data_dir: Path, settings) -> tuple[Path, Path]:
    import polars as pl

    femr_runner.setup_multiprocessing()
    motor_model = root / "motor_model"
    run_dir = root / "tmp_trainer" / "some-wandb-run"
    motor_model.mkdir(parents=True)
    ontology = femr_runner.load_ontology(data_dir / femr_runner.ONTOLOGY_FILE)
    splits = pl.read_parquet(data_dir / femr_runner.SUBJECT_SPLITS_FILE)
    with femr_runner.open_database(data_dir / femr_runner.DATABASE_SUBDIR, num_threads=1) as db:
        train_db = db.filter(femr_runner.split_subject_ids(splits, "train", set(db)))
        tokenizer = femr_runner.train_tokenizer(
            train_db, ontology, vocab_size=settings.vocab_size, min_fraction=1e-30, destination=motor_model
        )
        motor_task = femr_runner.fit_motor_task(
            train_db, tokenizer, num_tasks=settings.num_tasks, num_bins=settings.num_bins,
            final_layer_size=settings.final_layer_size, min_fraction=settings.task_min_fraction,
            destination=motor_model / femr_runner.MOTOR_TASK_FILE,
        )
    model = femr_runner.build_model(
        tokenizer, motor_task, n_layers=settings.n_layers, hidden_size=settings.hidden_size,
        intermediate_size=settings.intermediate_size, n_heads=settings.n_heads,
        attention_width=settings.attention_width,
    )
    model.save_pretrained(str(run_dir))
    return motor_model, run_dir


def test_a_femr_runner_checkpoint_is_adopted_and_scores(tmp_path):
    from .e2e import run_profile

    dataset = build_zero_shot_dataset(tmp_path / "dataset", n_train=32, n_tuning=8, n_held_out=12)
    tiny = tiny_config()
    repository = create_repository()
    data_dir = tmp_path / "data"
    repository.run(
        "preprocess_data",
        {"config_file": str(tiny.save(tmp_path / "tiny.json")), "external_meds_dir": str(dataset), "output_data_dir": str(data_dir)},
    )
    motor_model, run_dir = _femr_runner_layout(tmp_path / "femr_runner", data_dir, tiny.pretrain)

    with pytest.raises(ValueError, match="needs both"):
        tiny_config(pretrain={"adopt_motor_model_dir": str(motor_model)})
    missing = tiny_config(pretrain={"adopt_motor_model_dir": str(motor_model), "adopt_checkpoint_dir": str(tmp_path / "nowhere")})
    with pytest.raises(FileNotFoundError, match="femr_runner layout"):
        repository.run(
            "pretrain",
            {
                "config_file": str(missing.save(tmp_path / "missing.json")),
                "input_data_dir": str(data_dir),
                "output_pretrained_algorithm_dir": str(tmp_path / "not-adopted"),
            },
        )

    # Adoption and prediction share one configuration, as core requires of a pretrained artifact's users.
    adopting = tiny_config(pretrain={"adopt_motor_model_dir": str(motor_model), "adopt_checkpoint_dir": str(run_dir)})
    assert isinstance(adopting, MOTORPlusConfig)
    labels = dataset / "task_labels" / "signal"
    artifacts, _ = run_profile(
        tmp_path / "run",
        config=adopting,
        external_meds_dir=dataset,
        external_index_dir=labels,
        external_evaluation_labels_dir=labels,
        external_task_criteria_file=dataset / "tasks" / "signal.yaml",
        external_predicates_file=dataset / "predicates.yaml",
        data_dir=data_dir,
    )
    adopted = artifacts["pretrain"]
    state = json.loads((adopted / "pretrained.json").read_text())
    assert state["mode"] == "adopted_femr_runner"
    assert (adopted / "motor_model" / "motor_task.pkl").is_file() and (adopted / "model" / "config.json").is_file()
    vocabulary = json.loads((adopted / "metadata.json").read_text())["vocabulary"]
    assert vocabulary, "the adopted task head must publish aces-to-motor's vocabulary"
    assert_prediction_keys(artifacts["predict_zero_shot_direct"], labels, ["held_out"])
