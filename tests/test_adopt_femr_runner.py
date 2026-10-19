"""A checkpoint femr_runner trained is adoptable as the pretrained artifact.

femr_runner writes `motor_model/{dictionary.msgpack, motor_task.pkl}` and `tmp_trainer/<run>/` (the
`save_pretrained` directory, alongside `checkpoint-*` subdirectories). The test builds that layout
with the ported femr_runner functions -- untrained weights are enough, adoption is about provenance
and compatibility -- adopts it, and scores a task through it end to end.
"""

import json
from pathlib import Path

import pytest

from meds_model_contract import ModelRepository
from motor_plus import femr_runner
from motor_plus.commands import COMMANDS

from .fixtures import build_zero_shot_dataset, tiny_settings

pytestmark = pytest.mark.slow


def _femr_runner_layout(root: Path, data_dir: Path, settings: dict) -> tuple[Path, Path]:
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
            train_db, ontology, vocab_size=settings["pretrain.vocab_size"], min_fraction=1e-30, destination=motor_model
        )
        motor_task = femr_runner.fit_motor_task(
            train_db, tokenizer, num_tasks=settings["pretrain.num_tasks"], num_bins=settings["pretrain.num_bins"],
            final_layer_size=settings["pretrain.final_layer_size"], min_fraction=settings["pretrain.task_min_fraction"],
            destination=motor_model / femr_runner.MOTOR_TASK_FILE,
        )
    model = femr_runner.build_model(
        tokenizer, motor_task, n_layers=settings["pretrain.n_layers"], hidden_size=settings["pretrain.hidden_size"],
        intermediate_size=settings["pretrain.intermediate_size"], n_heads=settings["pretrain.n_heads"],
        attention_width=settings["pretrain.attention_width"],
    )
    model.save_pretrained(str(run_dir))
    return motor_model, run_dir


def test_a_femr_runner_checkpoint_is_adopted_and_scores(tmp_path):
    from .e2e import run_profile

    dataset = build_zero_shot_dataset(tmp_path / "dataset", n_train=32, n_tuning=8, n_held_out=12)
    settings = tiny_settings()
    repository = ModelRepository("zero_shot_direct", COMMANDS)
    data_dir = repository.run(
        "preprocess_data",
        {"preprocess.convert_num_threads": 1, "external_meds_dir": str(dataset), "output_data_dir": str(tmp_path / "data")},
    )
    motor_model, run_dir = _femr_runner_layout(tmp_path / "femr_runner", data_dir, settings)

    pretrain_args = {
        "input_data_dir": str(data_dir),
        "output_pretrained_model_dir": str(tmp_path / "adopted"),
        "pretrain.tokens_per_batch": settings["pretrain.tokens_per_batch"],
        "pretrain.min_subjects_per_batch": settings["pretrain.min_subjects_per_batch"],
        "pretrain.adopt_motor_model_dir": str(motor_model),
    }
    with pytest.raises(ValueError, match="needs both"):
        repository.run("pretrain", pretrain_args)
    with pytest.raises(FileNotFoundError, match="femr_runner layout"):
        repository.run("pretrain", {**pretrain_args, "pretrain.adopt_checkpoint_dir": str(tmp_path / "nowhere")})

    adopted = repository.run("pretrain", {**pretrain_args, "pretrain.adopt_checkpoint_dir": str(run_dir)})
    state = json.loads((adopted / "pretrained.json").read_text())
    assert state["mode"] == "adopted_femr_runner"
    assert (adopted / "motor_model" / "motor_task.pkl").is_file() and (adopted / "model" / "config.json").is_file()
    vocabulary = json.loads((adopted / "metadata.json").read_text())["vocabulary"]
    assert vocabulary, "the adopted task head must publish aces-to-motor's vocabulary"

    result = run_profile(
        tmp_path / "run",
        external_meds_dir=dataset,
        external_labels_dir=dataset / "task_labels" / "signal",
        external_task_criteria_file=dataset / "tasks" / "signal.yaml",
        external_predicates_file=dataset / "predicates.yaml",
        data_dir=data_dir,
        pretrained_dir=adopted,
    )
    from .integration import assert_prediction_keys

    assert_prediction_keys(result.artifacts["predict"], result.labels_dir, result.splits)
