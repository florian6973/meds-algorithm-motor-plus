"""Model-owned command implementations for the zero_shot_materialized model profile.

`preprocess_data -> pretrain -> infer -> predict`, for MOTOR used zero-shot ("MOTOR+").

MOTOR is pre-trained to predict, at every point of a timeline, the time until each of thousands of
codes next occurs. Read zero-shot, that pre-training head already answers "does code `c` first occur
within `h` of now?" for every code in its task vocabulary. aces-to-motor reduces an arbitrary
future-only ACES task to compositions of exactly those per-code first-occurrence distributions, and
decodes them back into one probability per requested key. This repository is the glue:

* `preprocess_data` and `pretrain` are florian6973/meds-model-motor @ ce686d0's, vendored unchanged
  (`femr_backend`, `meds_io`, `cohort`, `config`, `runtime`, `survival`), so a MOTOR+ backbone is the
  same MOTOR backbone -- and one pre-trained there can be adopted here (`pretrain.adopt=<dir>`).
* `infer` is task-conditioned: aces-to-motor's encode (in the translator environment, see
  `translator`) turns the ACES task and the label-blind index into a query bundle, and the hazards
  runner (`hazards`) reads MOTOR's pre-training head into `hazards.npz`. It also publishes
  `relaxations.yaml` (`ledger`).
* `predict` checks the inference artifact answers this task (semantics digest), runs aces-to-motor's
  decode, and writes MEDS-evaluation predictions.

Labels never enter `infer` or decode: both read the index through `read_index`. `predict` attaches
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

from . import cohort as cohort_record
from . import config as model_config
from . import femr_backend, hazards, ledger, meds_io, runtime, translator

IS_STUB = False

PRODUCER = "motor_plus"
PATIENTS_FORMAT = "motor/meds-reader-cohort/v1"
PRETRAINED_FORMAT = "motor/femr-motor-checkpoint/v1"
INFERENCE_FORMAT = "motor_plus/aces-to-motor-bundle/v1"
PREDICTIONS_FORMAT = "motor_plus/meds-evaluation-predictions/v1"

# The family prefixes are meds-model-motor's on purpose: its patients and pretrained artifacts are
# byte-compatible with these, so a backbone pre-trained there is accepted here.
PATIENTS_FAMILY = "motor/meds-reader-cohort/"
PRETRAINED_FAMILY = "motor/femr-motor-checkpoint/"
INFERENCE_FAMILY = "motor_plus/aces-to-motor-bundle/"

BACKBONE_SUBDIR = "backbone"
PRETRAINED_STATE_FILE = "pretrained.json"
MODEL_METADATA_FILE = "metadata.json"
LOGS_SUBDIR = "logs"
BUNDLE_SUBDIR = "bundle"
INFERENCE_STATE_FILE = "inference.json"
PREDICTIONS_FILE = "predictions.parquet"


# ---------------------------------------------------------------------------------------------
# Argument handling and artifact compatibility
# ---------------------------------------------------------------------------------------------


def _require(arguments, name: str) -> Path:
    value = arguments.get(name)
    if value is None:
        raise ValueError(f"{name}=<path> is required")
    return Path(value)


def _optional(arguments, name: str) -> Path | None:
    value = arguments.get(name)
    return None if value in (None, "", "null") else Path(value)


def _check_output(destination: Path, arguments) -> bool:
    """Refuse an existing output before the work, not after it.

    `measured_artifact` performs the authoritative check when it publishes. This only moves the same
    refusal to the start, so a multi-hour pre-training job does not train first and refuse afterwards.
    """
    overwrite = bool(arguments.get("do_overwrite", False))
    if destination.exists() and not overwrite:
        raise FileExistsError(f"{destination} already exists; pass do_overwrite=true to replace it")
    return overwrite


def _parse_splits(value: Any) -> list[str]:
    """Accept `splits=held_out`, `splits=[held_out]`, and a real JSON list alike.

    Both MEDS-DEV and the SLURM stage arguments interpolate a bare split name into brackets, which is
    not valid JSON, so the bracketed form is unwrapped here rather than read as one oddly-named split.
    """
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


def check_artifact(directory: Path, *, expected_type: ArtifactType, expected_format_family: str) -> dict[str, Any]:
    """Reject an incompatible input artifact before any expensive work (SPEC section 4)."""
    manifest = read_manifest(directory)
    actual = manifest["artifact"]["type"]
    if actual != expected_type.value:
        raise ValueError(f"{directory} is a {actual!r} artifact; {expected_type.value!r} is required here")
    payload_format = str(manifest["artifact"]["payload_format"])
    if not payload_format.startswith(expected_format_family):
        raise ValueError(
            f"{directory} has payload format {payload_format!r}, which this build cannot read; "
            f"{expected_format_family}* is required"
        )
    return manifest


def _check_fingerprint(name: str, expected: str | None, actual: str | None) -> None:
    """Token ids and head indices only mean something relative to the cohort that produced them.

    This is the mechanical form of the provenance requirement that governs any borrowed artifact: a
    tokenizer or MOTOR prefit built on a different split assignment or a different ETL produces a
    different fingerprint, and mixing it with this cohort produces numbers rather than errors.
    """
    if expected is not None and actual is not None and expected != actual:
        raise ValueError(
            f"{name} was built against cohort {actual}, but this run uses {expected}; re-run the "
            "earlier stages against the same patients artifact rather than mixing cohorts"
        )


def _payload(manifest: dict[str, Any]) -> dict[str, Any]:
    return manifest.get("payload") or {}


def _copy_cohort_assets(source_dir: Path, staging: Path) -> None:
    """Copy the tokenizer, task prefit, ontology and split map next to the weights.

    `FEMRModel.from_pretrained` and `HierarchicalTokenizer.from_pretrained` both read from a
    directory, and a checkpoint that cannot answer "which vocabulary am I in?" without its patients
    artifact is one that will eventually be paired with the wrong one. These files are small; the
    `meds_reader` database, which is not, stays where it is and is referenced by path.
    """
    for name in (
        femr_backend.DICTIONARY_FILE,
        femr_backend.MOTOR_TASK_FILE,
        femr_backend.ONTOLOGY_FILE,
        meds_io.SUBJECT_SPLITS_FILE,
        cohort_record.COHORT_FILE,
    ):
        candidate = Path(source_dir) / name
        if candidate.is_file():
            shutil.copy2(candidate, staging / name)


# ---------------------------------------------------------------------------------------------
# preprocess_data
# ---------------------------------------------------------------------------------------------


class PreprocessData(Command):
    """MEDS -> a `meds_reader` cohort plus the two population fits MOTOR needs.

    The `meds_reader` conversion lives here, not outside the DAG, because it is a label-free,
    task-independent reformatting of `external_meds_dir` -- exactly the "implementation-defined
    patients/data artifact" the contract describes -- and because the two fits that follow it are
    population statistics that SPEC section 2.1 governs. Running the conversion as a separate
    operator script, the way the reference implementation does, would put those fits outside the
    manifest system, where their fitting scope can be neither declared nor checked.
    """

    name = CommandName.preprocess_data

    def run(self, arguments):
        _reject_unknown(arguments, ("preprocess",))
        settings = model_config.PreprocessConfig.from_arguments(arguments)
        meds_dir = _require(arguments, "external_meds_dir")
        destination = _require(arguments, "output_data_dir")
        predicates_file = _optional(arguments, "external_predicates_file")
        overwrite = _check_output(destination, arguments)

        femr_backend.require_backend()
        splits = meds_io.read_subject_splits(meds_dir)
        split_counts = meds_io.split_summary(splits)
        train_ids = meds_io.split_subject_ids(splits, meds_io.TRAIN_SPLIT)
        if not train_ids:
            raise ValueError(
                f"{meds_dir} has no subjects in the {meds_io.TRAIN_SPLIT!r} split; every population "
                "statistic MOTOR fits is defined on that split alone"
            )

        payload: dict[str, Any] = {}
        with measured_artifact(
            destination,
            artifact_type=ArtifactType.patients.value,
            command=self.name.value,
            producer=f"{PRODUCER}.commands.PreprocessData",
            payload_format=PATIENTS_FORMAT,
            config_digest=model_config.config_digest(settings.as_dict()),
            inputs={
                "external_meds_dir": str(Path(meds_dir).resolve()),
                "upstream": femr_backend.upstream_identity(),
            },
            external_predicates_file=predicates_file,
            overwrite=overwrite,
            extra={"payload": payload},
        ) as staging:
            splits.write_parquet(staging / meds_io.SUBJECT_SPLITS_FILE)

            femr_backend.convert_meds_to_reader(
                meds_dir,
                staging / femr_backend.DATABASE_SUBDIR,
                num_threads=settings.convert_num_threads,
                log_file=staging / LOGS_SUBDIR / "meds_reader_convert.log",
            )

            # Both process-wide fixes, before the database forks its worker pool. Exact windowing is
            # inert in this command -- nothing here builds MOTOR batches -- but the fork context is
            # not, and applying both from one place keeps the ordering rule in one place too.
            femr_backend.prepare_process(exact_windowing=True)
            ontology = femr_backend.build_flat_ontology(staging / femr_backend.ONTOLOGY_FILE)

            database = femr_backend.open_database(
                staging / femr_backend.DATABASE_SUBDIR, num_threads=settings.num_threads
            )
            with database:
                # `db.filter` does not check membership; an id the database does not hold surfaces
                # much later as a KeyError inside a worker. Intersecting first turns that into a
                # number in the manifest.
                available = set(database)
                present_train = sorted(set(train_ids) & available)
                if not present_train:
                    raise ValueError("no training-split subject is present in the converted database")

                train_database = database.filter(present_train)
                tokenizer = femr_backend.train_tokenizer(
                    train_database,
                    ontology,
                    vocab_size=settings.vocab_size,
                    min_fraction=settings.tokenizer_min_fraction,
                    destination=staging,
                )
                motor_task = femr_backend.fit_motor_task(
                    train_database,
                    tokenizer,
                    num_tasks=settings.num_tasks,
                    num_bins=settings.num_bins,
                    final_layer_size=settings.final_layer_size,
                    min_fraction=settings.task_min_fraction,
                    destination=staging / femr_backend.MOTOR_TASK_FILE,
                )
                coverage = None
                if settings.measure_code_coverage:
                    coverage = femr_backend.measure_code_coverage(database, tokenizer)

            vocabulary = [entry["code_string"] for entry in tokenizer.dictionary["vocab"] if entry["type"] == "code"]
            task_codes = [str(entry[0]) for entry in motor_task.pretraining_task_info]
            time_bins = [float(value) for value in motor_task.time_bins]
            payload.update(
                {
                    "cohort_fingerprint": cohort_record.fingerprint(
                        vocabulary=vocabulary, task_codes=task_codes, time_bins=time_bins
                    ),
                    "vocab_size": int(tokenizer.vocab_size),
                    "vocab_size_requested": settings.vocab_size,
                    # True means the cap truncated the vocabulary rather than the candidates running
                    # out, so raising `preprocess.vocab_size` would admit more. This is the signal
                    # that says whether the setting is adequate on this extract.
                    "vocab_cap_binding": int(tokenizer.vocab_size) >= settings.vocab_size,
                    "code_vocabulary_entries": len(vocabulary),
                    # `fit_pretraining_task_info` draws its tasks from `code`-type entries only, and
                    # text/numeric entries share the same budget. A negative headroom means the
                    # objective was silently starved of tasks -- femr only warns.
                    "motor_task_headroom": len(vocabulary) - settings.num_tasks,
                    "motor_tasks": len(task_codes),
                    "num_time_bins": len(time_bins) - 1,
                    "final_layer_size": int(motor_task.final_layer_size),
                    "time_bins_seconds": time_bins,
                    "database_subjects": len(available),
                    "training_subjects_fitted": len(present_train),
                    "training_subjects_requested": len(train_ids),
                    "fitting_scope": cohort_record.fitting_scope(split_counts, meds_io.TRAIN_SPLIT),
                    "ontology": settings.ontology,
                    "settings": settings.as_dict(),
                    # The deviation, not just the value -- see `_Section.overrides`.
                    "settings_overridden": settings.overrides(),
                    "upstream": femr_backend.upstream_identity(),
                }
            )
            if coverage is not None:
                payload["code_coverage"] = coverage
            if predicates_file is not None:
                payload["predicate_coverage"] = cohort_record.predicate_coverage(
                    predicates_file, vocabulary, meds_io.read_dataset_codes(meds_dir)
                )
            cohort_record.write(staging, payload)
        return destination


# ---------------------------------------------------------------------------------------------
# pretrain
# ---------------------------------------------------------------------------------------------


class Pretrain(Command):
    """MOTOR pre-training over the fitted time-to-event tasks (unchanged from meds-model-motor).

    One addition: the artifact also carries aces-to-motor's `metadata.json`, whose `vocabulary` is
    the pre-training task head's codes -- the only codes MOTOR can answer a zero-shot query about.

    Two modes. Normally this trains: it builds exact-windowed batches over the training split, wraps
    FEMR's transformer with its `MOTORTaskHead`, and runs the piecewise-exponential likelihood
    through HuggingFace's `Trainer`, the way the reference implementation does.

    `pretrain.adopt=<dir>` instead publishes an *externally trained* MOTOR checkpoint as this
    artifact. That path exists because MOTOR pre-training is a GPU-days job and a borrowed checkpoint
    is a real option -- but a borrowed checkpoint is also where SPEC section 2.1 is most easily
    violated, because its tokenizer and task prefit encode somebody else's split assignment over
    somebody else's ETL. Adoption is therefore refused unless the checkpoint's cohort fingerprint
    equals this run's, and the provenance the caller supplies is recorded rather than assumed.
    """

    name = CommandName.pretrain

    def run(self, arguments):
        _reject_unknown(arguments, ("pretrain",))
        settings = model_config.PretrainConfig.from_arguments(arguments)
        data_dir = _require(arguments, "input_data_dir")
        destination = _require(arguments, "output_pretrained_model_dir")
        overwrite = _check_output(destination, arguments)

        check_artifact(data_dir, expected_type=ArtifactType.patients, expected_format_family=PATIENTS_FAMILY)
        cohort = cohort_record.read(data_dir)
        femr_backend.require_backend()

        window = femr_backend.max_length(settings.tokens_per_batch, settings.min_subjects_per_batch)
        device = runtime.resolve_device(settings.device)
        runtime.seed_everything(settings.seed)
        runtime.reset_gpu_peak(device)

        payload: dict[str, Any] = {}
        with measured_artifact(
            destination,
            artifact_type=ArtifactType.pretrained_model.value,
            command=self.name.value,
            producer=f"{PRODUCER}.commands.Pretrain",
            payload_format=PRETRAINED_FORMAT,
            config_digest=model_config.config_digest(settings.as_dict()),
            inputs={
                "input_data_dir": str(Path(data_dir).resolve()),
                "cohort_fingerprint": cohort["cohort_fingerprint"],
                "upstream": femr_backend.upstream_identity(),
            },
            overwrite=overwrite,
            gpu_metrics=runtime.gpu_probe(device),
            extra={"payload": payload},
        ) as staging:
            _copy_cohort_assets(Path(data_dir), staging)
            if settings.adopt:
                payload.update(self._adopt(Path(settings.adopt), staging=staging, cohort=cohort, settings=settings))
            else:
                payload.update(
                self._train(
                    Path(data_dir),
                    staging=staging,
                    trainer_dir=Path(str(destination) + ".trainer"),
                    batch_cache_dir=Path(str(destination) + ".batches"),
                    settings=settings,
                    device=device,
                )
            )
            payload.update(
                {
                    "cohort_fingerprint": cohort["cohort_fingerprint"],
                    "window_length": window,
                    "segment_by_window": settings.segment_by_window,
                    "window_stride_fraction": settings.window_stride_fraction,
                    "device": device.type,
                    "settings": settings.as_dict(),
                    # The deviation, not just the value -- see `_Section.overrides`.
                    "settings_overridden": settings.overrides(),
                    "upstream": femr_backend.upstream_identity(),
                }
            )
            (staging / PRETRAINED_STATE_FILE).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
            payload["aces_to_motor_vocabulary_size"] = write_model_metadata(staging, data_dir=Path(data_dir))
        return destination

    def _adopt(self, source: Path, *, staging: Path, cohort: dict[str, Any], settings) -> dict[str, Any]:
        """Publish an externally trained checkpoint, after proving it belongs to this cohort."""
        if not (source / "config.json").is_file():
            raise FileNotFoundError(f"{source} is not a saved FEMR model directory (no config.json)")
        borrowed = source / cohort_record.COHORT_FILE
        borrowed_fingerprint = None
        if borrowed.is_file():
            borrowed_fingerprint = json.loads(borrowed.read_text()).get("cohort_fingerprint")
        if borrowed_fingerprint is None:
            raise ValueError(
                f"{source} carries no {cohort_record.COHORT_FILE}, so the cohort it was pre-trained "
                "against cannot be established. A MOTOR checkpoint is only usable with the tokenizer "
                "and task prefit it was trained with; adopting one whose provenance is unknown would "
                "silently mix code spaces and split assignments (SPEC section 2.1). Re-export the "
                "checkpoint from a run of this repository, or pre-train here."
            )
        _check_fingerprint("the adopted checkpoint", cohort["cohort_fingerprint"], borrowed_fingerprint)

        target = staging / BACKBONE_SUBDIR
        target.mkdir(parents=True, exist_ok=True)
        for item in sorted(source.iterdir()):
            if item.is_file():
                shutil.copy2(item, target / item.name)
        return {
            "mode": "adopted",
            "adopted_from": str(source.resolve()),
            "adopted_provenance": settings.adopt_provenance,
            "adopted_cohort_fingerprint": borrowed_fingerprint,
            "trained_here": False,
        }

    def _train(
        self, data_dir: Path, *, staging: Path, trainer_dir: Path, batch_cache_dir: Path, settings, device
    ) -> dict[str, Any]:
        cohort_fingerprint = cohort_record.read(data_dir)["cohort_fingerprint"]
        femr_backend.prepare_process(
            exact_windowing=settings.exact_windowing, segment_by_window=settings.segment_by_window
        )
        ontology = femr_backend.load_ontology(data_dir / femr_backend.ONTOLOGY_FILE)
        tokenizer = femr_backend.load_tokenizer(data_dir, ontology)
        motor_task = femr_backend.load_motor_task(data_dir / femr_backend.MOTOR_TASK_FILE)
        if settings.exact_windowing and not motor_task.needs_exact():
            raise RuntimeError("the exact-windowing patch did not take effect; see femr_backend.prepare_process")

        splits = meds_io.read_subject_splits_file(data_dir / meds_io.SUBJECT_SPLITS_FILE)
        database = femr_backend.open_database(data_dir / femr_backend.DATABASE_SUBDIR, num_threads=settings.num_proc)
        with database:
            available = set(database)
            train_ids = sorted(set(meds_io.split_subject_ids(splits, meds_io.TRAIN_SPLIT)) & available)
            tuning_ids = sorted(set(meds_io.split_subject_ids(splits, meds_io.TUNING_SPLIT)) & available)
            if not train_ids:
                raise ValueError("no training-split subject is present in the database")
            if not tuning_ids:
                raise ValueError(
                    "no tuning-split subject is present in the database; MOTOR pre-training selects "
                    "its checkpoint on validation loss and cannot do so without one"
                )

            processor = femr_backend.FEMRBatchProcessor(tokenizer, motor_task)

            # Batch construction dominates pre-training -- on the MIMIC-IV demo it was 97% of the
            # wall time, materialising 5,566 batches to run 20 optimizer steps -- and it is a pure
            # function of the cohort and the batching parameters. Caching it is what makes a re-run
            # at a different learning rate, or a SLURM requeue, cheap. Both reference implementations
            # materialise these offline for the same reason.
            batch_key = {
                "cohort_fingerprint": cohort_fingerprint,
                "tokens_per_batch": settings.tokens_per_batch,
                "min_subjects_per_batch": settings.min_subjects_per_batch,
                "exact_windowing": settings.exact_windowing,
                # In the key because it changes the batches: at 1.0 the demo's train split is 23
                # batches, at upstream's sliding behaviour it is 5,330. Reusing one for the other
                # would be a silently wrong run, which is what this key exists to prevent.
                "window_stride_fraction": settings.window_stride_fraction,
                "upstream": femr_backend.upstream_identity()["revision"],
            }
            # Tiling is scoped to pre-training's batching and nothing else. The scoring path uses
            # the same exact branch but wants the opposite from it -- one window ending at each
            # label, so the label sees maximum history -- and it has few enough labels per subject
            # that upstream's cost there is negligible. See `femr_backend.window_tiling`.
            with femr_backend.window_tiling(settings.window_stride_fraction):
                train_batches, train_cached = femr_backend.cached_batches(
                    lambda: processor.convert_dataset(
                        database.filter(train_ids),
                        tokens_per_batch=settings.tokens_per_batch,
                        min_subjects_per_batch=settings.min_subjects_per_batch,
                        num_proc=max(1, settings.num_proc),
                    ),
                    cache_dir=batch_cache_dir,
                    key={**batch_key, "split": meds_io.TRAIN_SPLIT, "subjects": len(train_ids)},
                    label="train",
                )
                tuning_batches, tuning_cached = femr_backend.cached_batches(
                    lambda: processor.convert_dataset(
                        database.filter(tuning_ids),
                        tokens_per_batch=settings.tokens_per_batch,
                        min_subjects_per_batch=settings.min_subjects_per_batch,
                        num_proc=max(1, settings.num_proc),
                    ),
                    cache_dir=batch_cache_dir,
                    key={**batch_key, "split": meds_io.TUNING_SPLIT, "subjects": len(tuning_ids)},
                    label="tuning",
                )
            train_batches.set_format("pt")
            tuning_batches.set_format("pt")

            model = femr_backend.build_pretraining_model(tokenizer, motor_task, settings=settings)
            trainer, result, resumed = femr_backend.run_pretraining(
                model,
                processor,
                train_batches,
                tuning_batches,
                output_dir=trainer_dir,
                settings=settings,
                device=device,
            )
            model.save_pretrained(str(staging / BACKBONE_SUBDIR))
            metrics = {key: float(value) for key, value in (result.metrics or {}).items() if _is_number(value)}
            return {
                "mode": "trained",
                "trained_here": True,
                "resumed_from_checkpoint": resumed,
                "trainer_state_dir": str(trainer_dir.resolve()),
                "batch_cache_dir": str(batch_cache_dir.resolve()),
                "train_batches_from_cache": train_cached,
                "tuning_batches_from_cache": tuning_cached,
                "parameters": int(sum(p.numel() for p in model.parameters())),
                "train_batches": int(len(train_batches)),
                "tuning_batches": int(len(tuning_batches)),
                "train_subjects": len(train_ids),
                "tuning_subjects": len(tuning_ids),
                "global_steps": int(getattr(trainer.state, "global_step", 0) or 0),
                "best_metric": _optional_float(getattr(trainer.state, "best_metric", None)),
                "train_metrics": metrics,
            }


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _optional_float(value: Any) -> float | None:
    return float(value) if _is_number(value) else None



def write_model_metadata(directory: Path, *, data_dir: Path) -> int:
    """aces-to-motor's `metadata.json`: the codes the pre-training head can answer about.

    `ModelSpec.vocabulary` restricts every ACES predicate to these codes before normalisation;
    anything else becomes aces-to-motor's "marginal" sentinel. They are the head's task codes in head
    order, read from the same `motor_task.pkl` the head was built from.
    """
    motor_task = femr_backend.load_motor_task(Path(data_dir) / femr_backend.MOTOR_TASK_FILE)
    ordered = sorted(motor_task.task_to_index_map.items(), key=lambda item: item[1])
    vocabulary = [str(code) for code, _ in ordered]
    (Path(directory) / MODEL_METADATA_FILE).write_text(
        json.dumps(
            {
                "model": "MOTOR",
                "vocabulary": vocabulary,
                "time_bins_seconds": [float(value) for value in motor_task.time_bins],
            },
            indent=2,
        )
    )
    return len(vocabulary)


def _keys_only_index(labels_dir: Path, splits: list[str], data_dir: Path) -> pl.DataFrame:
    """The requested keys, label-blind, restricted by the cohort's own split map.

    `read_index` selects label files by name and drops every label column. The split map then
    removes rows it positively assigns to another split -- an anti-join, as in meds-model-motor's
    `exclude_other_splits`, so a subject the map does not know still gets a prediction (SPEC 5).
    """
    index = read_index(labels_dir, splits or None).sort("subject_id", "prediction_time")
    if splits:
        split_map = meds_io.read_subject_splits_file(data_dir / meds_io.SUBJECT_SPLITS_FILE)
        excluded = split_map.filter(~pl.col("split").is_in(list(set(splits)))).select("subject_id")
        index = index.join(excluded, on="subject_id", how="anti")
        if index.height == 0:
            raise ValueError(f"{labels_dir} has no rows in split(s) {splits} according to the cohort's split map")
    return index.with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))


def _inference_dir(arguments, *, key: str) -> Path:
    data_dir = _require(arguments, "input_data_dir")
    subdir = arguments.get(key)
    if subdir is None:
        raise ValueError(f"{key}=<subdirectory of input_data_dir> is required")
    return Path(data_dir) / str(subdir)


# ---------------------------------------------------------------------------------------------
# infer
# ---------------------------------------------------------------------------------------------


class Infer(Command):
    """Encode the ACES task, then read MOTOR's pre-training head at every requested key.

    Task-conditioned (SPEC 2.4): the artifact records the task's provenance and semantics digest,
    and carries the aces-to-motor bundle (`bundle/`: `index.parquet`, `query.json`, `hazards.npz`,
    `relaxation_report.md`, `task_tree.txt`) plus `relaxations.yaml`.
    """

    name = CommandName.infer

    def run(self, arguments):
        _reject_unknown(arguments, ("infer",))
        settings = model_config.InferConfig.from_arguments(arguments)
        task = TaskSpec.from_arguments(arguments)
        data_dir = _require(arguments, "input_data_dir")
        pretrained_dir = _require(arguments, "input_pretrained_model_dir")
        labels_dir = _require(arguments, "external_labels_dir")
        destination = _inference_dir(arguments, key="output_inference_subdir")
        splits = _parse_splits(arguments.get("splits"))
        overwrite = _check_output(destination, arguments)

        check_artifact(data_dir, expected_type=ArtifactType.patients, expected_format_family=PATIENTS_FAMILY)
        pretrained_manifest = check_artifact(
            pretrained_dir, expected_type=ArtifactType.pretrained_model, expected_format_family=PRETRAINED_FAMILY
        )
        cohort = cohort_record.read(data_dir)
        _check_fingerprint(
            "the pretrained model", cohort["cohort_fingerprint"], _payload(pretrained_manifest).get("cohort_fingerprint")
        )
        if not (Path(pretrained_dir) / MODEL_METADATA_FILE).is_file():
            raise FileNotFoundError(
                f"{pretrained_dir} has no {MODEL_METADATA_FILE}; it was pre-trained before MOTOR+ published "
                "aces-to-motor's model metadata. Re-run pretrain, or adopt it with pretrain.adopt=<dir>."
            )
        state = json.loads((Path(pretrained_dir) / PRETRAINED_STATE_FILE).read_text())
        window = femr_backend.max_length(settings.tokens_per_batch, settings.min_subjects_per_batch)
        femr_backend.check_window_parity(scoring=window, training=int(state["window_length"]))
        femr_backend.require_backend()

        index = _keys_only_index(Path(labels_dir), splits, Path(data_dir))
        device = runtime.resolve_device(settings.device)
        runtime.reset_gpu_peak(device)

        payload: dict[str, Any] = {}
        with measured_artifact(
            destination,
            artifact_type=ArtifactType.inference.value,
            command=self.name.value,
            producer=f"{PRODUCER}.commands.Infer",
            payload_format=INFERENCE_FORMAT,
            config_digest=model_config.config_digest(settings.as_dict()),
            inputs={
                "task": task.provenance(),
                "input_data_dir": str(Path(data_dir).resolve()),
                "input_pretrained_model_dir": str(Path(pretrained_dir).resolve()),
                "external_labels_dir": str(Path(labels_dir).resolve()),
                "splits": list(splits),
                "cohort_fingerprint": cohort["cohort_fingerprint"],
                "translator": translator.identity(),
                "upstream": femr_backend.upstream_identity(),
            },
            semantics_digest=task.semantics_digest(),
            external_predicates_file=task.predicates_file,
            overwrite=overwrite,
            gpu_metrics=runtime.gpu_probe(device),
            extra={"payload": payload},
        ) as staging:
            bundle = staging / BUNDLE_SUBDIR
            request_index = staging / "requested_index.parquet"
            index.write_parquet(request_index)
            encoded = translator.call(
                "encode",
                {
                    "criteria_file": str(task.criteria_file.resolve()),
                    "predicates_file": None if task.predicates_file is None else str(task.predicates_file.resolve()),
                    "model_dir": str(Path(pretrained_dir).resolve()),
                    "index_file": str(request_index),
                    "output_dir": str(bundle),
                    "options": {"unmatched": settings.unmatched, "allow_end_rooted": settings.allow_end_rooted},
                },
                workdir=staging / LOGS_SUBDIR,
            )
            relaxations = ledger.build(encoded)
            relaxations.write(staging)

            bundle_index = pl.read_parquet(bundle / "index.parquet")
            stats = self._hazards(
                bundle,
                bundle_index,
                data_dir=Path(data_dir),
                pretrained_dir=Path(pretrained_dir),
                state=state,
                encoded=encoded,
                settings=settings,
                device=device,
            )
            payload.update(
                {
                    "decoded_quantity": encoded["decoded_quantity"],
                    "query_kind": encoded["kind"],
                    "exact": relaxations.exact,
                    "requested_keys": index.height,
                    "hazards": stats,
                    "window_length": window,
                    "device": device.type,
                    "settings": settings.as_dict(),
                    "settings_overridden": settings.overrides(),
                }
            )
            (staging / INFERENCE_STATE_FILE).write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))
        return destination

    @staticmethod
    def _hazards(bundle, bundle_index, *, data_dir, pretrained_dir, state, encoded, settings, device):
        femr_backend.prepare_process(exact_windowing=True, segment_by_window=bool(state.get("segment_by_window", False)))
        ontology = femr_backend.load_ontology(data_dir / femr_backend.ONTOLOGY_FILE)
        tokenizer = femr_backend.load_tokenizer(data_dir, ontology)
        motor_task = femr_backend.load_motor_task(data_dir / femr_backend.MOTOR_TASK_FILE)
        model = femr_backend.load_pretrained_model(pretrained_dir / BACKBONE_SUBDIR, motor_task).to(device).eval()
        database = femr_backend.open_database(data_dir / femr_backend.DATABASE_SUBDIR, num_threads=settings.num_proc)
        with database:
            result = hazards.compute(
                model=model,
                motor_task=motor_task,
                tokenizer=tokenizer,
                database=database,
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


# ---------------------------------------------------------------------------------------------
# predict
# ---------------------------------------------------------------------------------------------


class Predict(Command):
    """Decode the inference artifact for this task into MEDS-evaluation predictions.

    Refuses an inference artifact whose semantics digest is not this task's (SPEC 3.1). Every
    requested key is predicted: `infer` already gave unscorable keys the population-mean hazard.
    """

    name = CommandName.predict

    def run(self, arguments):
        _reject_unknown(arguments, ("predict",))
        settings = model_config.PredictConfig.from_arguments(arguments)
        task = TaskSpec.from_arguments(arguments)
        data_dir = _require(arguments, "input_data_dir")
        inference_dir = _inference_dir(arguments, key="input_inference_subdir")
        labels_dir = _require(arguments, "external_labels_dir")
        destination = _require(arguments, "output_predictions_dir")
        splits = _parse_splits(arguments.get("splits"))
        overwrite = _check_output(destination, arguments)

        inference_manifest = check_artifact(
            inference_dir, expected_type=ArtifactType.inference, expected_format_family=INFERENCE_FAMILY
        )
        if inference_manifest.get("semantics_digest") != task.semantics_digest():
            raise ValueError(
                f"{inference_dir} answers task {inference_manifest.get('semantics_digest')}, not this "
                f"task ({task.semantics_digest()}); re-run infer with the same criteria and predicates"
            )
        index = _keys_only_index(Path(labels_dir), splits, Path(data_dir))
        bundle = Path(inference_dir) / BUNDLE_SUBDIR
        bundle_keys = pl.read_parquet(bundle / "index.parquet").select("subject_id", "prediction_time")
        uncovered = index.join(bundle_keys, on=["subject_id", "prediction_time"], how="anti")
        if uncovered.height:
            raise ValueError(
                f"{uncovered.height} requested key(s) are not in the inference artifact; infer was run over a "
                "different index or split selection"
            )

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
                "input_inference_dir": str(Path(inference_dir).resolve()),
                "external_labels_dir": str(Path(labels_dir).resolve()),
                "splits": list(splits),
                "translator": translator.identity(),
            },
            semantics_digest=task.semantics_digest(),
            external_predicates_file=task.predicates_file,
            overwrite=overwrite,
            extra={"payload": payload},
        ) as staging, tempfile.TemporaryDirectory(prefix="motor_plus_decode_") as scratch:
            # The decoder's raw output stays out of the artifact: `predictions.parquet` is the only
            # keyed table a predictions artifact may contain, or key-coverage checks double-count.
            decoded_file = Path(scratch) / "decoded.parquet"
            translator.call(
                "decode",
                {
                    "bundle_dir": str(bundle),
                    "index_file": str(bundle / "index.parquet"),
                    "output_file": str(decoded_file),
                    "threshold": settings.threshold,
                    "options": {
                        "n_quantiles": settings.n_quantiles,
                        "n_mc_samples": settings.n_mc_samples,
                        "seed": settings.seed,
                    },
                },
                workdir=staging / LOGS_SUBDIR,
            )
            decoded = (
                pl.read_parquet(decoded_file)
                .select("subject_id", "prediction_time", "predicted_boolean_probability")
                .with_columns(pl.col("subject_id").cast(pl.Int64), pl.col("prediction_time").cast(pl.Datetime("us")))
                .join(index, on=["subject_id", "prediction_time"], how="semi")
            )
            check_decoded(index, decoded)
            written = _write_predictions(staging, decoded, labels_dir=Path(labels_dir), splits=splits, threshold=settings.threshold)

            # SPEC 5: the prediction artifact carries the ledger of what it estimates.
            shutil.copy2(Path(inference_dir) / "relaxations.yaml", staging / "relaxations.yaml")
            relaxations = RelaxationLedger.read(staging)
            payload.update(
                {
                    **written,
                    "requested_keys": index.height,
                    "decoded_quantity": relaxations.decoded_quantity,
                    "exact": relaxations.exact,
                    "inference_payload": _payload(inference_manifest).get("hazards"),
                    "settings": settings.as_dict(),
                    "settings_overridden": settings.overrides(),
                    "evaluated_splits": list(splits),
                }
            )
        return destination


def _write_predictions(staging: Path, decoded: pl.DataFrame, *, labels_dir: Path, splits, threshold: float) -> dict[str, Any]:
    """Assemble `predictions.parquet` in MEDS-evaluation's schema.

    The probabilities are final before this function reads anything but keys. MEDS-evaluation's
    schema requires `boolean_value` (the ground truth) in the predictions file, so it is attached
    here by key -- the only place in the zero-shot path that reads a label column, and after the
    model's output is fixed. A labels directory without `boolean_value` (pure inference) yields a
    file without it.
    """
    frame = decoded.with_columns(
        (pl.col("predicted_boolean_probability") >= threshold).alias("predicted_boolean_value")
    )
    truth = _ground_truth(labels_dir, splits)
    if truth is not None:
        frame = frame.join(truth, on=["subject_id", "prediction_time"], how="left")
    columns = ["subject_id", "prediction_time"]
    if truth is not None:
        columns.append("boolean_value")
    columns += ["predicted_boolean_value", "predicted_boolean_probability"]
    frame = frame.select(columns).sort("subject_id", "prediction_time")
    frame.write_parquet(staging / PREDICTIONS_FILE)
    return {"written_keys": frame.height, "subjects": int(frame["subject_id"].n_unique()), "ground_truth_attached": truth is not None}


def _ground_truth(labels_dir: Path, splits) -> pl.DataFrame | None:
    frames = []
    for path in sorted(labels_dir.rglob("*.parquet")) if labels_dir.is_dir() else [labels_dir]:
        schema = pl.read_parquet_schema(path)
        if {"subject_id", "prediction_time", "boolean_value"} <= set(schema):
            frames.append(pl.read_parquet(path, columns=["subject_id", "prediction_time", "boolean_value"]))
    if not frames:
        return None
    return (
        pl.concat(frames)
        .with_columns(
            pl.col("subject_id").cast(pl.Int64),
            pl.col("prediction_time").cast(pl.Datetime("us")),
            pl.col("boolean_value").cast(pl.Boolean),
        )
        .unique(subset=["subject_id", "prediction_time"], keep="first")
    )


COMMANDS = {
    CommandName.preprocess_data: PreprocessData,
    CommandName.pretrain: Pretrain,
    CommandName.infer: Infer,
    CommandName.predict: Predict,
}
