"""MOTOR used zero-shot ("MOTOR+") under the ``zero_shot_direct`` profile.

MOTOR is pre-trained to predict, at every point of a timeline, the time until each of thousands of codes
next occurs. Read zero-shot, that pre-training head already answers "does code ``c`` first occur within
``h`` of now?" for every code in its task vocabulary. aces-to-motor reduces an arbitrary future-only ACES
task to compositions of exactly those per-code first-occurrence distributions and decodes them back into
one probability per requested key. MOTOR generates no futures, so the profile is ``zero_shot_direct`` and
the whole task-conditioned path lives in ``predict_zero_shot_direct``.

- ``preprocess_data``: gkondas/femr_runner's ``meds_reader_convert`` and flat ontology, plus the
  subject/split map. Label-free and task-independent.
- ``pretrain``: femr_runner's ``train.py``: tokenizer and MOTOR prefit on the train split, batches,
  model and HF Trainer, with femr_runner's values as every default; or adoption of a checkpoint
  femr_runner trained (``pretrain.adopt_motor_model_dir`` / ``pretrain.adopt_checkpoint_dir``).
- ``predict_zero_shot_direct``: aces-to-motor encode (in the translator environment, see
  ``_translator``) turns the ACES task and the label-blind index into a query bundle; the hazards
  runner (``_hazards``, scoring exactly as femr_runner's ``eval.py``) writes ``hazards.npz``;
  aces-to-motor decode turns them into probabilities. The bundle and ``relaxations.yaml`` are published
  next to ``predictions.parquet``.

Core's runner owns the manifests, publication and the evaluation labels: these methods only write their
payload into ``request.output.directory``. No label is read on any path.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import polars as pl
from meds_algorithm import AlgorithmRepository, PayloadMetadata, ZeroShotDirectAlgorithm
from meds_algorithm.requests import PredictZeroShotDirectRequest, PreprocessDataRequest, PretrainRequest

from .config import MOTORPlusConfig

log = logging.getLogger("motor_plus")

DATA = PayloadMetadata("motor_plus/meds-reader-db", 1)
PRETRAINED = PayloadMetadata("motor_plus/femr-runner-checkpoint", 1)
PREDICTIONS = PayloadMetadata("motor_plus/meds-evaluation-predictions", 2)
_EXPECTED_INPUTS = {"input_data_dir": DATA, "input_pretrained_algorithm_dir": PRETRAINED}

PRETRAINED_STATE_FILE = "pretrained.json"
MODEL_METADATA_FILE = "metadata.json"
BUNDLE_SUBDIR = "bundle"
PREDICT_STATE_FILE = "predict.json"
PREDICTIONS_FILE = "predictions.parquet"
LOGS_SUBDIR = "logs"
KEYS = ["subject_id", "prediction_time"]


class MOTORPlus(ZeroShotDirectAlgorithm):
    name = "motor_plus"
    config_type = MOTORPlusConfig

    def validate_inputs(self, request) -> None:
        """Besides core's same-algorithm, same-configuration rule, check the payload formats."""
        super().validate_inputs(request)
        for argument, artifact in request.artifact_inputs():
            expected = _EXPECTED_INPUTS[argument]
            found = artifact.read_manifest()["artifact"]["payload_format"]
            if found != f"{expected.format}/v{expected.version}":
                raise ValueError(f"{argument} has payload {found}; expected {expected.format}/v{expected.version}")

    # -----------------------------------------------------------------------------------------
    # preprocess_data: meds_reader_convert.sh + flat_ont.py
    # -----------------------------------------------------------------------------------------

    def preprocess_data(self, request: PreprocessDataRequest) -> PayloadMetadata:
        """MEDS -> a ``meds_reader`` database, femr_runner's flat ontology, and the subject/split map.

        femr_runner's tokenizer and MOTOR prefit live in ``train.py``, so they are fitted in ``pretrain``,
        on the train split.
        """
        from . import _femr_runner as femr_runner

        staging = request.output.directory
        splits_file = Path(request.meds_dir) / "metadata" / "subject_splits.parquet"
        if not splits_file.is_file():
            raise FileNotFoundError(f"{splits_file} is required: the tokenizer and MOTOR prefit are fitted on the train split")
        log.info("converting MEDS to a meds_reader database (%d threads)", self.config.preprocess.convert_num_threads)
        femr_runner.convert_meds_to_reader(
            Path(request.meds_dir), staging / femr_runner.DATABASE_SUBDIR, num_threads=self.config.preprocess.convert_num_threads
        )
        femr_runner.build_flat_ontology(staging / femr_runner.ONTOLOGY_FILE)
        shutil.copy2(splits_file, staging / femr_runner.SUBJECT_SPLITS_FILE)
        return DATA

    # -----------------------------------------------------------------------------------------
    # pretrain: train.py
    # -----------------------------------------------------------------------------------------

    def pretrain(self, request: PretrainRequest) -> PayloadMetadata:
        """femr_runner's ``train.py``, or adoption of a checkpoint femr_runner trained.

        Artifact layout (femr_runner's own): ``motor_model/{dictionary.msgpack, motor_task.pkl}`` and
        ``model/`` (the ``save_pretrained`` directory), plus aces-to-motor's ``metadata.json``.
        """
        from . import _femr_runner as femr_runner

        settings = self.config.pretrain
        staging = request.output.directory
        data_dir = request.data.directory
        if settings.adopting:
            state = _adopt(staging, data_dir=data_dir, settings=settings)
        else:
            state = _train(staging, data_dir=data_dir, settings=settings, seed=request.execution.seed)
        motor_task = femr_runner.load_motor_task(staging / femr_runner.MOTOR_MODEL_SUBDIR / femr_runner.MOTOR_TASK_FILE)
        state["aces_to_motor_vocabulary_size"] = write_model_metadata(staging, motor_task)
        state["settings_differing_from_femr_runner"] = self.config.differing_from_femr_runner()
        (staging / PRETRAINED_STATE_FILE).write_text(json.dumps(state, indent=2, sort_keys=True, default=str))
        return PRETRAINED

    # -----------------------------------------------------------------------------------------
    # predict_zero_shot_direct: encode -> eval.py scoring -> decode
    # -----------------------------------------------------------------------------------------

    def predict_zero_shot_direct(self, request: PredictZeroShotDirectRequest) -> PayloadMetadata:
        """Answer the ACES task zero-shot for every requested key.

        Next to ``predictions.parquet`` the artifact carries ``relaxations.yaml`` and the aces-to-motor
        bundle (``bundle/``: ``query.json``, ``hazards.npz``, ``relaxation_report.md``, ``task_tree.txt``,
        ``metadata.json``, and the bundle index as ``index.arrow``). Every requested key is predicted: a key
        with no representation gets the population-mean hazard over scored keys (``_hazards``).
        """
        from . import _ledger, _translator

        settings = self.config.predict
        staging = request.output.directory
        data_dir = request.data.directory
        pretrained_dir = request.pretrained.directory
        splits = list(request.index.splits)
        index = _keys_only_index(request.index.read(), splits, data_dir)
        device = _resolve_device(settings.device)
        log.info("predicting %d keys on %s", index.height, device.type)

        with tempfile.TemporaryDirectory(prefix="motor_plus_predict_") as scratch:
            scratch = Path(scratch)
            bundle = staging / BUNDLE_SUBDIR
            request_index = scratch / "requested_index.parquet"
            index.write_parquet(request_index)

            # 1. encode (translator environment)
            encoded = _translator.call(
                "encode",
                {
                    "criteria_file": str(Path(request.task.criteria_file).resolve()),
                    "predicates_file": None
                    if request.task.predicates_file is None
                    else str(Path(request.task.predicates_file).resolve()),
                    "model_dir": str(Path(pretrained_dir).resolve()),
                    "index_file": str(request_index),
                    "output_dir": str(bundle),
                    "options": {"unmatched": settings.unmatched, "allow_end_rooted": settings.allow_end_rooted},
                },
                workdir=staging / LOGS_SUBDIR,
            )
            relaxations = _ledger.build(encoded)
            relaxations.write(staging)

            # 2. score: femr_runner eval.py -> hazards.npz
            bundle_index = pl.read_parquet(bundle / "index.parquet")
            stats = _score(
                bundle, bundle_index, data_dir=data_dir, pretrained_dir=pretrained_dir, encoded=encoded,
                settings=settings, device=device, seed=request.execution.seed,
            )

            # 3. decode (translator environment); its raw output stays out of the artifact
            decoded_file = scratch / "decoded.parquet"
            _translator.call(
                "decode",
                {
                    "bundle_dir": str(bundle),
                    "index_file": str(bundle / "index.parquet"),
                    "output_file": str(decoded_file),
                    "threshold": settings.threshold,
                    "options": {
                        "n_quantiles": settings.n_quantiles,
                        "n_mc_samples": settings.n_mc_samples,
                        "seed": request.execution.seed,
                    },
                },
                workdir=staging / LOGS_SUBDIR,
            )
            # `predictions.parquet` must be the artifact's only parquet: the runner and meds-evaluation read
            # every parquet below the directory. The bundle index is kept as Arrow IPC.
            bundle_index.write_ipc(bundle / "index.arrow")
            (bundle / "index.parquet").unlink()

            decoded = (
                pl.read_parquet(decoded_file)
                .select(*KEYS, "predicted_boolean_probability")
                .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))
                .join(index, on=KEYS, how="semi")
            )
        # No label column: the runner attaches the evaluation labels after it has checked these predictions.
        frame = (
            decoded.with_columns((pl.col("predicted_boolean_probability") >= settings.threshold).alias("predicted_boolean_value"))
            .select(*KEYS, "predicted_boolean_value", pl.col("predicted_boolean_probability").cast(pl.Float64))
            .sort(KEYS)
        )
        frame.write_parquet(staging / PREDICTIONS_FILE)
        payload = {
            "requested_keys": index.height,
            "written_keys": frame.height,
            "subjects": int(frame["subject_id"].n_unique()),
            "decoded_quantity": relaxations.decoded_quantity,
            "query_kind": encoded["kind"],
            "exact": relaxations.exact,
            "hazards": stats,
            "window_length": settings.window_length,
            "device": device.type,
            "evaluated_splits": splits,
            "translator": _translator.identity(),
            "settings_differing_from_femr_runner": self.config.differing_from_femr_runner(),
        }
        (staging / PREDICT_STATE_FILE).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
        log.info("wrote %d predictions (%d scored by the model)", frame.height, stats["scored_by_model"])
        return PREDICTIONS


# ---------------------------------------------------------------------------------------------
# pretrain helpers
# ---------------------------------------------------------------------------------------------


def write_model_metadata(directory: Path, motor_task) -> int:
    """aces-to-motor's ``metadata.json``: the codes the pre-training head can answer about, in head order."""
    ordered = sorted(motor_task.task_to_index_map.items(), key=lambda item: item[1])
    vocabulary = [str(code) for code, _ in ordered]
    (directory / MODEL_METADATA_FILE).write_text(
        json.dumps(
            {"model": "MOTOR", "vocabulary": vocabulary, "time_bins_seconds": [float(v) for v in motor_task.time_bins]},
            indent=2,
        )
    )
    return len(vocabulary)


_STAGING_NAME = re.compile(r"^\.(?P<name>.+)\.staging-[^.]+$")


def _trainer_dir(staging: Path) -> Path:
    """Trainer state lives next to the published artifact, not in it, so a requeued job resumes from it,
    as femr_runner's ``tmp_trainer/<run>`` does. Core stages into ``.<name>.staging-*`` beside the
    destination; anything else keeps the state inside the staging directory (no cross-job resume)."""
    match = _STAGING_NAME.match(staging.name)
    if match is None:
        return staging / ".trainer"
    return staging.parent / f"{match['name']}.trainer"


def _train(staging: Path, *, data_dir: Path, settings, seed: int) -> dict[str, Any]:
    import transformers

    from . import _femr_runner as femr_runner

    femr_runner.setup_multiprocessing()
    # Before the database opens: its worker pool forks with the windowing in force at that moment.
    femr_runner.set_exact_windowing(settings.exact_windowing)
    ontology = femr_runner.load_ontology(data_dir / femr_runner.ONTOLOGY_FILE)
    splits = pl.read_parquet(data_dir / femr_runner.SUBJECT_SPLITS_FILE)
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
        log.info("pretraining on %d train / %d tuning subjects", len(train_ids), len(val_ids))
        train_db, val_db = db.filter(train_ids), db.filter(val_ids)
        # The request seed fixes what femr_runner leaves to chance: the database maps' reduction order and
        # sampling (tokenizer, MOTOR prefit, batch planning) and MOTOR's label subsampling (_femr_runner).
        with femr_runner.reproducible_maps(seed):
            tokenizer = femr_runner.train_tokenizer(
                train_db, ontology, vocab_size=settings.vocab_size, min_fraction=settings.tokenizer_min_fraction,
                destination=motor_model,
            )
            motor_task = femr_runner.fit_motor_task(
                train_db, tokenizer, num_tasks=settings.num_tasks, num_bins=settings.num_bins,
                final_layer_size=settings.final_layer_size, min_fraction=settings.task_min_fraction,
                destination=motor_model / femr_runner.MOTOR_TASK_FILE,
            )
            assert motor_task.needs_exact() == settings.exact_windowing, "exact-windowing setting not in force"
            processor = femr_runner.femr.models.processor.FEMRBatchProcessor(tokenizer, motor_task)
            train_batches, val_batches = femr_runner.build_batches(
                processor, train_db, val_db, tokens_per_batch=settings.tokens_per_batch,
                min_subjects_per_batch=settings.min_subjects_per_batch, num_proc=settings.num_proc, seed=seed,
            )
        # It also initializes the weights and drives the Trainer, its sampler included (femr_runner: the
        # Trainer default 42).
        transformers.set_seed(seed)
        model = femr_runner.build_model(
            tokenizer, motor_task, n_layers=settings.n_layers, hidden_size=settings.hidden_size,
            intermediate_size=settings.intermediate_size, n_heads=settings.n_heads,
            attention_width=settings.attention_width,
        )
        trainer_dir = _trainer_dir(staging)
        training = femr_runner.train_model(
            model, processor, train_batches, val_batches, output_dir=trainer_dir, settings=settings, seed=seed
        )
        model.save_pretrained(str(staging / femr_runner.MODEL_SUBDIR))
    return {
        "mode": "trained",
        "trainer_dir": str(trainer_dir.resolve()),
        "seed": seed,
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "train_subjects": len(train_ids),
        "tuning_subjects": len(val_ids),
        "train_batches": len(train_batches),
        "tuning_batches": len(val_batches),
        "window_length": settings.window_length,
        "exact_windowing": settings.exact_windowing,
        **training,
    }


def _adopt(staging: Path, *, data_dir: Path, settings) -> dict[str, Any]:
    """Publish a femr_runner checkpoint: its ``motor_model/`` and a ``tmp_trainer/<run>[/checkpoint-*]``.

    Checked before copying: the tokenizer and MOTOR task load, the checkpoint's config agrees with them
    (vocabulary size, task count), and the weights load into ``FEMRModel`` with that task config. What
    cannot be checked is recorded: femr_runner fitted its tokenizer and prefit on its own train split,
    which this cohort cannot verify (SPEC 2.1).
    """
    import torch

    from . import _femr_runner as femr_runner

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
    femr_runner.load_model(checkpoint, motor_task, device=torch.device("cpu"))  # loads, or raises
    target = staging / femr_runner.MOTOR_MODEL_SUBDIR
    target.mkdir()
    for name in (femr_runner.DICTIONARY_FILE, femr_runner.MOTOR_TASK_FILE):
        shutil.copy2(motor_model / name, target / name)
    femr_runner.copy_tree(checkpoint, staging / femr_runner.MODEL_SUBDIR)
    return {
        "mode": "adopted_femr_runner",
        "adopted_motor_model_dir": str(motor_model.resolve()),
        "adopted_checkpoint_dir": str(checkpoint.resolve()),
        "window_length": settings.window_length,
        "fitting_scope": "tokenizer and MOTOR prefit fitted by femr_runner on its own train split; not verifiable here",
    }


# ---------------------------------------------------------------------------------------------
# predict helpers
# ---------------------------------------------------------------------------------------------


def _keys_only_index(index: pl.DataFrame, splits: list[str], data_dir: Path) -> pl.DataFrame:
    """The requested keys, label-blind, checked against the cohort's own split map.

    Core's index reader selects files by the split named in their path. Each subject's split is also
    known from the MEDS data, so refuse rows the map positively assigns to another split rather than
    scoring them silently. A subject the map does not know still gets a prediction.
    """
    from . import _femr_runner as femr_runner

    index = index.select(KEYS).with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))
    split_map = pl.read_parquet(data_dir / femr_runner.SUBJECT_SPLITS_FILE).with_columns(pl.col("subject_id").cast(pl.Int64))
    outside = index.join(split_map.filter(~pl.col("split").is_in(splits)), on="subject_id", how="inner")
    if outside.height:
        raise ValueError(
            f"{outside.height} rows read for splits {splits} belong to {sorted(set(outside['split']))} in the "
            "cohort's split map; the index directory does not separate its splits by path"
        )
    return index.unique(KEYS).sort(KEYS)


def _resolve_device(requested: str):
    """eval.py: the configured device when CUDA is available (or CPU was asked for), else CPU."""
    import torch

    if requested == "auto":
        requested = "cuda"
    return torch.device(requested if torch.cuda.is_available() or requested == "cpu" else "cpu")


def _score(bundle, bundle_index, *, data_dir, pretrained_dir, encoded, settings, device, seed):
    from . import _femr_runner as femr_runner
    from . import _hazards

    femr_runner.setup_multiprocessing()
    ontology = femr_runner.load_ontology(data_dir / femr_runner.ONTOLOGY_FILE)
    motor_model = pretrained_dir / femr_runner.MOTOR_MODEL_SUBDIR
    tokenizer = femr_runner.load_tokenizer(motor_model, ontology)
    motor_task = femr_runner.load_motor_task(motor_model / femr_runner.MOTOR_TASK_FILE)
    model = femr_runner.load_model(pretrained_dir / femr_runner.MODEL_SUBDIR, motor_task, device)
    db = femr_runner.open_database(data_dir / femr_runner.DATABASE_SUBDIR, num_threads=max(1, settings.num_proc))
    # Batch planning in subject order, whatever order the database's workers finish in.
    with db, femr_runner.reproducible_maps(seed):
        result = _hazards.compute(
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
    _hazards.write_bundle(
        bundle,
        subject_id=bundle_index["subject_id"].to_numpy(),
        prediction_time=bundle_index["prediction_time"].to_numpy(),
        bin_edges_s=result["bin_edges_s"],
        rates=result["rates"],
        codes=list(encoded["codes"]),
        marginal=result["marginal"],
    )
    return result["stats"]


# Declarative implementation/completion metadata, never fitted algorithms or mutable runtime state.
IMPLEMENTATIONS = {
    "zero_shot_direct": MOTORPlus,
}
PROFILES = tuple(IMPLEMENTATIONS)
STUB_PROFILES: set[str] = set()


def create_repository():
    return AlgorithmRepository(IMPLEMENTATIONS, repo=Path(__file__).resolve().parents[2])
