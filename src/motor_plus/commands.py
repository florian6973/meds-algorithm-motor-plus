"""Model-owned command implementations for the zero_shot_direct model profile.

`preprocess_data -> pretrain -> predict`, for MOTOR used zero-shot ("MOTOR+"). MOTOR answers a query
derived from the task directly (per-code hazards); it generates no futures, so the profile is
`zero_shot_direct` and the whole task-conditioned path lives in `predict`.

MOTOR is pre-trained to predict, at every point of a timeline, the time until each of thousands of
codes next occurs. Read zero-shot, that pre-training head already answers "does code `c` first occur
within `h` of now?" for every code in its task vocabulary. aces-to-motor reduces an arbitrary
future-only ACES task to compositions of exactly those per-code first-occurrence distributions, and
decodes them back into one probability per requested key.

* `preprocess_data` and `pretrain` are gkondas/femr_runner @ 0890ff2 (`femr_runner` maps each of its
  scripts to a function): `meds_reader_convert` + the flat ontology, then `train.py`'s tokenizer,
  MOTOR prefit, batching, model and HF Trainer, with femr_runner's values as every default. The
  pretrained artifact keeps femr_runner's layout (`motor_model/` + the saved model), and a checkpoint
  femr_runner trained can be adopted as one (`pretrain.adopt_motor_model_dir` /
  `pretrain.adopt_checkpoint_dir`).
* `predict` is task-conditioned: aces-to-motor's encode (in the translator environment, see
  `translator`) turns the ACES task and the label-blind index into a query bundle; the hazards runner
  (`hazards`, scoring exactly as femr_runner's `eval.py`) writes `hazards.npz`; aces-to-motor's decode
  turns them into probabilities. The bundle and `relaxations.yaml` (`ledger`) are published inside the
  predictions artifact, next to `predictions.parquet`.

Labels never enter encode, scoring or decode: they read the index through `read_index`. `predict` attaches
`boolean_value` by key only when assembling the output file, because MEDS-evaluation's prediction
schema requires the ground truth to sit next to the prediction.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import polars as pl

from meds_model_contract import (
    ArtifactType,
    Command,
    CommandName,
    RelaxationLedger,
    TaskSpec,
    check_decoded,
    measured_artifact,
    read_index,
    read_manifest,
)

from . import config as model_config
from . import femr_runner, hazards, ledger, translator

IS_STUB = False

PRODUCER = "motor_plus"
PATIENTS_FORMAT = "motor_plus/meds-reader-db/v1"
PRETRAINED_FORMAT = "motor_plus/femr-runner-checkpoint/v1"
PREDICTIONS_FORMAT = "motor_plus/meds-evaluation-predictions/v1"
FORMAT_FAMILIES = {
    ArtifactType.patients: "motor_plus/meds-reader-db/",
    ArtifactType.pretrained_model: "motor_plus/femr-runner-checkpoint/",
}

PRETRAINED_STATE_FILE = "pretrained.json"
MODEL_METADATA_FILE = "metadata.json"
TRAINER_SUBDIR = "trainer"
BUNDLE_SUBDIR = "bundle"
PREDICT_STATE_FILE = "predict.json"
PREDICTIONS_FILE = "predictions.parquet"
LOGS_SUBDIR = "logs"


# ---------------------------------------------------------------------------------------------
# Argument handling and artifact compatibility
# ---------------------------------------------------------------------------------------------


def _require(arguments, name: str) -> Path:
    value = arguments.get(name)
    if value in (None, "", "null"):
        raise ValueError(f"{name}=<path> is required")
    return Path(value)


def _check_output(destination: Path, arguments) -> bool:
    """Refuse an existing output before the work rather than after it."""
    overwrite = bool(arguments.get("do_overwrite", False))
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} already exists; pass do_overwrite=true to replace it")
    return overwrite


def _parse_splits(value: Any) -> list[str]:
    """Accept `splits=held_out`, `splits=[held_out]` (MEDS-DEV's form, not JSON) and a JSON list."""
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value]
    text = str(value).strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return [part.strip().strip("'\"") for part in text.split(",") if part.strip().strip("'\"")]


def _reject_unknown(arguments, sections: tuple[str, ...]) -> None:
    unknown = model_config.unknown_arguments(arguments, sections)
    if unknown:
        raise ValueError(f"Unknown argument(s): {', '.join(unknown)}")


def check_artifact(directory: Path, expected: ArtifactType) -> dict[str, Any]:
    """Reject an incompatible input artifact before any expensive work (SPEC section 4)."""
    manifest = read_manifest(directory)
    if manifest["artifact"]["type"] != expected.value:
        raise ValueError(f"{directory} is a {manifest['artifact']['type']!r} artifact; {expected.value!r} is required")
    if not str(manifest["artifact"]["payload_format"]).startswith(FORMAT_FAMILIES[expected]):
        raise ValueError(f"{directory} has payload format {manifest['artifact']['payload_format']!r}; {FORMAT_FAMILIES[expected]}* is required")
    return manifest


def _read_splits(data_dir: Path) -> pl.DataFrame:
    return pl.read_parquet(data_dir / femr_runner.SUBJECT_SPLITS_FILE)


# ---------------------------------------------------------------------------------------------
# preprocess_data: meds_reader_convert.sh + flat_ont.py
# ---------------------------------------------------------------------------------------------


class PreprocessData(Command):
    """MEDS -> a `meds_reader` database, femr_runner's flat ontology, and the subject/split map.

    Label-free and task-independent. femr_runner's tokenizer and MOTOR prefit live in `train.py`, so
    they are fitted in `pretrain` here too, on the train split.
    """

    name = CommandName.preprocess_data

    def run(self, arguments):
        _reject_unknown(arguments, ("preprocess",))
        settings = model_config.PreprocessConfig.from_arguments(arguments)
        meds_dir = _require(arguments, "external_meds_dir")
        destination = _require(arguments, "output_data_dir")
        predicates_file = arguments.get("external_predicates_file") or None
        overwrite = _check_output(destination, arguments)
        splits_file = meds_dir / "metadata" / "subject_splits.parquet"
        if not splits_file.is_file():
            raise FileNotFoundError(f"{splits_file} is required: the tokenizer and MOTOR prefit are fitted on the train split")

        with measured_artifact(
            destination,
            artifact_type=ArtifactType.patients.value,
            command=self.name.value,
            producer=f"{PRODUCER}.commands.PreprocessData",
            payload_format=PATIENTS_FORMAT,
            config_digest=model_config.config_digest(settings.as_dict()),
            inputs={"external_meds_dir": str(meds_dir.resolve()), "settings": settings.as_dict()},
            external_predicates_file=predicates_file,
            overwrite=overwrite,
        ) as staging:
            femr_runner.convert_meds_to_reader(
                meds_dir, staging / femr_runner.DATABASE_SUBDIR, num_threads=settings.convert_num_threads
            )
            femr_runner.build_flat_ontology(staging / femr_runner.ONTOLOGY_FILE)
            shutil.copy2(splits_file, staging / femr_runner.SUBJECT_SPLITS_FILE)
        return destination


# ---------------------------------------------------------------------------------------------
# pretrain: train.py
# ---------------------------------------------------------------------------------------------


def write_model_metadata(directory: Path, motor_task) -> int:
    """aces-to-motor's `metadata.json`: the codes the pre-training head can answer about, in head order."""
    ordered = sorted(motor_task.task_to_index_map.items(), key=lambda item: item[1])
    vocabulary = [str(code) for code, _ in ordered]
    (directory / MODEL_METADATA_FILE).write_text(
        json.dumps(
            {"model": "MOTOR", "vocabulary": vocabulary, "time_bins_seconds": [float(v) for v in motor_task.time_bins]},
            indent=2,
        )
    )
    return len(vocabulary)


class Pretrain(Command):
    """femr_runner's `train.py`, or adoption of a checkpoint femr_runner trained.

    Artifact layout (femr_runner's own): `motor_model/{dictionary.msgpack, motor_task.pkl}` and
    `model/` (the `save_pretrained` directory), plus aces-to-motor's `metadata.json`.
    """

    name = CommandName.pretrain

    def run(self, arguments):
        _reject_unknown(arguments, ("pretrain",))
        settings = model_config.PretrainConfig.from_arguments(arguments)
        data_dir = _require(arguments, "input_data_dir")
        destination = _require(arguments, "output_pretrained_model_dir")
        overwrite = _check_output(destination, arguments)
        check_artifact(data_dir, ArtifactType.patients)
        adopting = bool(settings.adopt_motor_model_dir or settings.adopt_checkpoint_dir)
        if adopting and not (settings.adopt_motor_model_dir and settings.adopt_checkpoint_dir):
            raise ValueError("adoption needs both pretrain.adopt_motor_model_dir and pretrain.adopt_checkpoint_dir")

        state: dict[str, Any] = {}
        with measured_artifact(
            destination,
            artifact_type=ArtifactType.pretrained_model.value,
            command=self.name.value,
            producer=f"{PRODUCER}.commands.Pretrain",
            payload_format=PRETRAINED_FORMAT,
            config_digest=model_config.config_digest(settings.as_dict()),
            inputs={
                "input_data_dir": str(Path(data_dir).resolve()),
                "settings": settings.as_dict(),
                "settings_differing_from_femr_runner": settings.overrides(),
            },
            overwrite=overwrite,
        ) as staging:
            if adopting:
                state.update(self._adopt(staging, data_dir=Path(data_dir), settings=settings))
            else:
                state.update(self._train(staging, data_dir=Path(data_dir), destination=destination, settings=settings))
            motor_task = femr_runner.load_motor_task(staging / femr_runner.MOTOR_MODEL_SUBDIR / femr_runner.MOTOR_TASK_FILE)
            state["aces_to_motor_vocabulary_size"] = write_model_metadata(staging, motor_task)
            state["settings_differing_from_femr_runner"] = settings.overrides()
            (staging / PRETRAINED_STATE_FILE).write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
        return destination

    @staticmethod
    def _train(staging: Path, *, data_dir: Path, destination: Path, settings) -> dict[str, Any]:
        femr_runner.setup_multiprocessing()
        ontology = femr_runner.load_ontology(data_dir / femr_runner.ONTOLOGY_FILE)
        splits = _read_splits(data_dir)
        motor_model = staging / femr_runner.MOTOR_MODEL_SUBDIR
        motor_model.mkdir()
        db = femr_runner.open_database(data_dir / femr_runner.DATABASE_SUBDIR, num_threads=settings.db_num_threads)
        with db:
            available = set(db)
            train_ids = femr_runner.split_subject_ids(splits, "train", available)
            val_ids = femr_runner.split_subject_ids(splits, "tuning", available)
            # Smoke-run caps (0 = femr_runner's behaviour: every subject). Sorted ids, so the subset is
            # deterministic; the counts are recorded in pretrained.json.
            if settings.max_train_subjects:
                train_ids = sorted(train_ids)[: settings.max_train_subjects]
            if settings.max_tuning_subjects:
                val_ids = sorted(val_ids)[: settings.max_tuning_subjects]
            if not train_ids or not val_ids:
                raise ValueError(f"pretraining needs train and tuning subjects; got {len(train_ids)} and {len(val_ids)}")
            train_db, val_db = db.filter(train_ids), db.filter(val_ids)
            tokenizer = femr_runner.train_tokenizer(
                train_db, ontology, vocab_size=settings.vocab_size, min_fraction=settings.tokenizer_min_fraction,
                destination=motor_model,
            )
            motor_task = femr_runner.fit_motor_task(
                train_db, tokenizer, num_tasks=settings.num_tasks, num_bins=settings.num_bins,
                final_layer_size=settings.final_layer_size, min_fraction=settings.task_min_fraction,
                destination=motor_model / femr_runner.MOTOR_TASK_FILE,
            )
            assert motor_task.needs_exact(), "exact-windowing patch lost"
            processor = femr_runner.femr.models.processor.FEMRBatchProcessor(tokenizer, motor_task)
            train_batches, val_batches = femr_runner.build_batches(
                processor, train_db, val_db, tokens_per_batch=settings.tokens_per_batch,
                min_subjects_per_batch=settings.min_subjects_per_batch, num_proc=settings.num_proc,
            )
            model = femr_runner.build_model(
                tokenizer, motor_task, n_layers=settings.n_layers, hidden_size=settings.hidden_size,
                intermediate_size=settings.intermediate_size, n_heads=settings.n_heads,
                attention_width=settings.attention_width,
            )
            # Trainer state lives next to the artifact, not in it: a requeued job resumes from it, as
            # femr_runner's `tmp_trainer/<run>` does.
            trainer_dir = Path(str(destination) + f".{TRAINER_SUBDIR}")
            training = femr_runner.train_model(model, processor, train_batches, val_batches, output_dir=trainer_dir, settings=settings)
            model.save_pretrained(str(staging / femr_runner.MODEL_SUBDIR))
        return {
            "mode": "trained",
            "trainer_dir": str(trainer_dir.resolve()),
            "parameters": int(sum(p.numel() for p in model.parameters())),
            "train_subjects": len(train_ids),
            "tuning_subjects": len(val_ids),
            "train_batches": len(train_batches),
            "tuning_batches": len(val_batches),
            "window_length": settings.tokens_per_batch // settings.min_subjects_per_batch,
            **training,
        }

    @staticmethod
    def _adopt(staging: Path, *, data_dir: Path, settings) -> dict[str, Any]:
        """Publish a femr_runner checkpoint: its `motor_model/` and a `tmp_trainer/<run>[/checkpoint-*]`.

        Checked before copying: the tokenizer and MOTOR task load, the checkpoint's config agrees with
        them (vocabulary size, task count, time bins), and the weights load into `FEMRModel` with that
        task config. What cannot be checked is recorded: femr_runner fitted its tokenizer and prefit on
        its own train split, which this cohort cannot verify (SPEC 2.1).
        """
        motor_model = Path(settings.adopt_motor_model_dir)
        checkpoint = Path(settings.adopt_checkpoint_dir)
        for path in (motor_model / femr_runner.DICTIONARY_FILE, motor_model / femr_runner.MOTOR_TASK_FILE, checkpoint / "config.json"):
            if not path.is_file():
                raise FileNotFoundError(f"femr_runner layout expected {path}")
        ontology = femr_runner.load_ontology(data_dir / femr_runner.ONTOLOGY_FILE)
        tokenizer = femr_runner.load_tokenizer(motor_model, ontology)
        motor_task = femr_runner.load_motor_task(motor_model / femr_runner.MOTOR_TASK_FILE)
        saved = json.loads((checkpoint / "config.json").read_text())
        transformer = saved.get("transformer_config") or {}
        task = saved.get("task_config") or {}
        if transformer.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError(f"checkpoint vocab_size {transformer.get('vocab_size')} != tokenizer's {tokenizer.vocab_size}")
        expected_task = motor_task.get_task_config()
        if (task.get("task_kwargs") or {}) and task["task_kwargs"].get("pretraining_task_info") is not None:
            if len(task["task_kwargs"]["pretraining_task_info"]) != len(expected_task.task_kwargs["pretraining_task_info"]):
                raise ValueError("checkpoint task head size disagrees with motor_task.pkl")
        femr_runner.load_model(checkpoint, motor_task, device=_cpu())  # loads, or raises
        target = staging / femr_runner.MOTOR_MODEL_SUBDIR
        target.mkdir()
        for name in (femr_runner.DICTIONARY_FILE, femr_runner.MOTOR_TASK_FILE):
            shutil.copy2(motor_model / name, target / name)
        femr_runner.copy_tree(checkpoint, staging / femr_runner.MODEL_SUBDIR)
        return {
            "mode": "adopted_femr_runner",
            "adopted_motor_model_dir": str(motor_model.resolve()),
            "adopted_checkpoint_dir": str(checkpoint.resolve()),
            "window_length": settings.tokens_per_batch // settings.min_subjects_per_batch,
            "fitting_scope": "tokenizer and MOTOR prefit fitted by femr_runner on its own train split; not verifiable here",
        }


def _cpu():
    import torch

    return torch.device("cpu")


# ---------------------------------------------------------------------------------------------
# predict helpers
# ---------------------------------------------------------------------------------------------


def _keys_only_index(labels_dir: Path, splits: list[str], data_dir: Path) -> pl.DataFrame:
    """The requested keys, label-blind, restricted by the cohort's own split map.

    `read_index` selects label files by name and drops every label column. The split map then removes
    rows it positively assigns to another split (an anti-join, so a subject the map does not know still
    gets a prediction under SPEC 5).
    """
    index = read_index(labels_dir, splits or None).sort("subject_id", "prediction_time")
    if splits:
        excluded = _read_splits(data_dir).filter(~pl.col("split").is_in(list(set(splits)))).select("subject_id")
        index = index.join(excluded.with_columns(pl.col("subject_id").cast(index["subject_id"].dtype)), on="subject_id", how="anti")
        if index.height == 0:
            raise ValueError(f"{labels_dir} has no rows in split(s) {splits} according to the cohort's split map")
    return index.with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))


def _resolve_device(requested: str):
    """eval.py: the configured device when CUDA is available (or CPU was asked for), else CPU."""
    import torch

    return torch.device(requested if torch.cuda.is_available() or requested == "cpu" else "cpu")


# ---------------------------------------------------------------------------------------------
# predict: encode -> eval.py scoring -> decode
# ---------------------------------------------------------------------------------------------


class Predict(Command):
    """Answer the ACES task zero-shot for every requested key.

    Task-conditioned (SPEC 2.4): the artifact records the task's provenance and semantics digest. Next
    to `predictions.parquet` it carries `relaxations.yaml` and the aces-to-motor bundle (`bundle/`:
    `query.json`, `hazards.npz`, `relaxation_report.md`, `task_tree.txt`, `metadata.json`, and the
    bundle index as `index.arrow`). Every requested key is predicted: a key with no representation
    gets the population-mean hazard over scored keys (`hazards`).
    """

    name = CommandName.predict

    def run(self, arguments):
        _reject_unknown(arguments, ("predict",))
        settings = model_config.PredictConfig.from_arguments(arguments)
        task = TaskSpec.from_arguments(arguments)
        data_dir = _require(arguments, "input_data_dir")
        pretrained_dir = _require(arguments, "input_pretrained_model_dir")
        labels_dir = _require(arguments, "external_labels_dir")
        destination = _require(arguments, "output_predictions_dir")
        splits = _parse_splits(arguments.get("splits"))
        overwrite = _check_output(destination, arguments)

        check_artifact(data_dir, ArtifactType.patients)
        check_artifact(pretrained_dir, ArtifactType.pretrained_model)
        state = json.loads((pretrained_dir / PRETRAINED_STATE_FILE).read_text())
        window = settings.tokens_per_batch // settings.min_subjects_per_batch
        if window != int(state["window_length"]):
            raise ValueError(
                f"scoring window {window} != the {state['window_length']}-event window the model was trained on; "
                "eval.py scores at the training window (min_subjects_per_batch=64 for 16384 tokens)"
            )
        index = _keys_only_index(labels_dir, splits, data_dir)
        device = _resolve_device(settings.device)

        payload: dict[str, Any] = {}
        with measured_artifact(
            destination,
            artifact_type=ArtifactType.predictions.value,
            command=self.name.value,
            producer=f"{PRODUCER}.commands.Predict",
            payload_format=PREDICTIONS_FORMAT,
            config_digest=model_config.config_digest(settings.as_dict()),
            inputs={
                "task": task.provenance(),
                "input_data_dir": str(data_dir.resolve()),
                "input_pretrained_model_dir": str(pretrained_dir.resolve()),
                "external_labels_dir": str(labels_dir.resolve()),
                "splits": list(splits),
                "translator": translator.identity(),
                "settings": settings.as_dict(),
            },
            semantics_digest=task.semantics_digest(),
            external_predicates_file=task.predicates_file,
            overwrite=overwrite,
        ) as staging, tempfile.TemporaryDirectory(prefix="motor_plus_predict_") as scratch:
            scratch = Path(scratch)
            bundle = staging / BUNDLE_SUBDIR
            request_index = scratch / "requested_index.parquet"
            index.write_parquet(request_index)

            # 1. encode (translator environment)
            encoded = translator.call(
                "encode",
                {
                    "criteria_file": str(task.criteria_file.resolve()),
                    "predicates_file": None if task.predicates_file is None else str(task.predicates_file.resolve()),
                    "model_dir": str(pretrained_dir.resolve()),
                    "index_file": str(request_index),
                    "output_dir": str(bundle),
                    "options": {"unmatched": settings.unmatched, "allow_end_rooted": settings.allow_end_rooted},
                },
                workdir=staging / LOGS_SUBDIR,
            )
            relaxations = ledger.build(encoded)
            relaxations.write(staging)

            # 2. score: femr_runner eval.py -> hazards.npz
            bundle_index = pl.read_parquet(bundle / "index.parquet")
            stats = _hazards(bundle, bundle_index, data_dir=data_dir, pretrained_dir=pretrained_dir, encoded=encoded, settings=settings, device=device)

            # 3. decode (translator environment); its raw output stays out of the artifact
            decoded_file = scratch / "decoded.parquet"
            translator.call(
                "decode",
                {
                    "bundle_dir": str(bundle),
                    "index_file": str(bundle / "index.parquet"),
                    "output_file": str(decoded_file),
                    "threshold": settings.threshold,
                    "options": {"n_quantiles": settings.n_quantiles, "n_mc_samples": settings.n_mc_samples, "seed": settings.seed},
                },
                workdir=staging / LOGS_SUBDIR,
            )
            # `predictions.parquet` must be the artifact's only keyed parquet: the template's key-coverage
            # check reads every `*.parquet` carrying `subject_id`/`prediction_time` under it, and would
            # count the bundle index twice. The same frame is kept, as Arrow IPC.
            bundle_index.write_ipc(bundle / "index.arrow")
            (bundle / "index.parquet").unlink()

            decoded = (
                pl.read_parquet(decoded_file)
                .select("subject_id", "prediction_time", "predicted_boolean_probability")
                .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))
                .join(index, on=["subject_id", "prediction_time"], how="semi")
            )
            check_decoded(index, decoded)
            written = _write_predictions(staging, decoded, labels_dir=labels_dir, threshold=settings.threshold)
            payload.update(
                {
                    **written,
                    "requested_keys": index.height,
                    "decoded_quantity": relaxations.decoded_quantity,
                    "query_kind": encoded["kind"],
                    "exact": relaxations.exact,
                    "hazards": stats,
                    "window_length": window,
                    "device": device.type,
                    "evaluated_splits": list(splits),
                    "settings_differing_from_femr_runner": settings.overrides(),
                }
            )
            (staging / PREDICT_STATE_FILE).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return destination


def _hazards(bundle, bundle_index, *, data_dir, pretrained_dir, encoded, settings, device):
    femr_runner.setup_multiprocessing()
    ontology = femr_runner.load_ontology(data_dir / femr_runner.ONTOLOGY_FILE)
    motor_model = pretrained_dir / femr_runner.MOTOR_MODEL_SUBDIR
    tokenizer = femr_runner.load_tokenizer(motor_model, ontology)
    motor_task = femr_runner.load_motor_task(motor_model / femr_runner.MOTOR_TASK_FILE)
    model = femr_runner.load_model(pretrained_dir / femr_runner.MODEL_SUBDIR, motor_task, device)
    db = femr_runner.open_database(data_dir / femr_runner.DATABASE_SUBDIR, num_threads=max(1, settings.num_proc))
    with db:
        result = hazards.compute(
            model=model,
            motor_task=motor_task,
            tokenizer=tokenizer,
            database=db,
            index=bundle_index,
            codes=list(encoded["codes"]),
            needs_marginal=bool(encoded["needs_marginal"]),
            grid_points=settings.marginal_grid_points,
            settings=settings,
            device=device,
        )
    hazards.write_bundle(
        bundle,
        subject_id=bundle_index["subject_id"].to_numpy(),
        prediction_time=bundle_index["prediction_time"].to_numpy(),
        bin_edges_s=result["bin_edges_s"],
        rates=result["rates"],
        codes=list(encoded["codes"]),
        marginal=result["marginal"],
    )
    return result["stats"]


def _write_predictions(staging: Path, decoded: pl.DataFrame, *, labels_dir: Path, threshold: float) -> dict[str, Any]:
    """Assemble `predictions.parquet` in MEDS-evaluation's schema.

    The probabilities are final before this reads anything but keys. MEDS-evaluation's schema requires
    `boolean_value` (the ground truth) in the predictions file, so it is attached here by key -- the
    only place in the zero-shot path that reads a label column, after the model's output is fixed. A
    labels directory without `boolean_value` yields a file without it.
    """
    frame = decoded.with_columns((pl.col("predicted_boolean_probability") >= threshold).alias("predicted_boolean_value"))
    truth = _ground_truth(labels_dir)
    columns = ["subject_id", "prediction_time"]
    if truth is not None:
        frame = frame.join(truth, on=["subject_id", "prediction_time"], how="left")
        columns.append("boolean_value")
    columns += ["predicted_boolean_value", "predicted_boolean_probability"]
    frame = frame.select(columns).sort("subject_id", "prediction_time")
    frame.write_parquet(staging / PREDICTIONS_FILE)
    return {"written_keys": frame.height, "subjects": int(frame["subject_id"].n_unique()), "ground_truth_attached": truth is not None}


def _ground_truth(labels_dir: Path) -> pl.DataFrame | None:
    frames = []
    for path in sorted(labels_dir.rglob("*.parquet")) if labels_dir.is_dir() else [labels_dir]:
        if {"subject_id", "prediction_time", "boolean_value"} <= set(pl.read_parquet_schema(path)):
            frames.append(pl.read_parquet(path, columns=["subject_id", "prediction_time", "boolean_value"]))
    if not frames:
        return None
    return (
        pl.concat(frames)
        .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")), pl.col("boolean_value").cast(pl.Boolean))
        .unique(subset=["subject_id", "prediction_time"], keep="first")
    )


COMMANDS = {
    CommandName.preprocess_data: PreprocessData,
    CommandName.pretrain: Pretrain,
    CommandName.predict: Predict,
}
