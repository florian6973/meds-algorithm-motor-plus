"""Algorithm-owned profile execution and fitted-feature inspection adapters."""

import json
import os
from collections.abc import Mapping
from pathlib import Path

from meds_algorithm.conformance.signal import add_split_canaries
from meds_algorithm.conformance.types import E2EResult, MEDSDevRun

from .fixtures import DATASET_NAME, build_zero_shot_dataset, demo_config, demo_subset_config, tiny_config

STEPS = ("preprocess_data", "pretrain", "predict_zero_shot_direct")


def _is_fixture(meds_dir: Path) -> bool:
    """The synthetic fixture (or a conformance copy of it) rather than real data such as the MIMIC-IV demo."""
    metadata = Path(meds_dir) / "metadata" / "dataset.json"
    return metadata.is_file() and json.loads(metadata.read_text()).get("dataset_name") == DATASET_NAME


def run_profile(
    tmp_path,
    *,
    config,
    external_meds_dir,
    external_index_dir,
    external_task_criteria_file,
    external_predicates_file=None,
    external_evaluation_labels_dir=None,
    splits=("held_out",),
    seed=0,
    data_dir=None,
    pretrained_dir=None,
    profile="zero_shot_direct",
):
    """Run the real ``preprocess_data -> pretrain -> predict_zero_shot_direct`` chain through core's runner.

    Every step gets ``config`` (saved as ``config_file``) and ``seed``. ``data_dir`` / ``pretrained_dir`` reuse
    earlier artifacts, which is how the primary-behavior test asks two tasks of one pre-trained backbone.
    Returns ``(artifacts, config_file)``.
    """
    from motor_plus.motor_plus import create_repository

    root = Path(tmp_path)
    root.mkdir(parents=True, exist_ok=True)
    config_file = config.save(root / "config.json")
    common = {"config_file": str(config_file), "seed": int(seed)}
    predicates = {} if external_predicates_file is None else {"external_predicates_file": str(external_predicates_file)}
    repository = create_repository()
    artifacts = {}
    if data_dir is None:
        artifacts["preprocess_data"] = root / "data"
        repository.run(
            "preprocess_data",
            {
                "external_meds_dir": str(external_meds_dir),
                "output_data_dir": str(artifacts["preprocess_data"]),
                **predicates,
                **common,
            },
            profile=profile,
        )
    else:
        artifacts["preprocess_data"] = Path(data_dir)
    if pretrained_dir is None:
        artifacts["pretrain"] = root / "pretrained"
        repository.run(
            "pretrain",
            {
                "input_data_dir": str(artifacts["preprocess_data"]),
                "output_pretrained_algorithm_dir": str(artifacts["pretrain"]),
                **common,
            },
            profile=profile,
        )
    else:
        artifacts["pretrain"] = Path(pretrained_dir)
    artifacts["predict_zero_shot_direct"] = root / f"predictions-{Path(external_task_criteria_file).stem}"
    repository.run(
        "predict_zero_shot_direct",
        {
            "input_data_dir": str(artifacts["preprocess_data"]),
            "input_pretrained_algorithm_dir": str(artifacts["pretrain"]),
            "external_index_dir": str(external_index_dir),
            "splits": list(splits),
            "external_task_criteria_file": str(external_task_criteria_file),
            "output_predictions_dir": str(artifacts["predict_zero_shot_direct"]),
            **({} if external_evaluation_labels_dir is None else {"external_evaluation_labels_dir": str(external_evaluation_labels_dir)}),
            **predicates,
            **common,
        },
        profile=profile,
    )
    return artifacts, config_file


def run_e2e(tmp_path, *, profile: str, **inputs):
    """Build the zero-shot fixture and run the real profile; ``external_*`` inputs override it.

    Conformance reruns pass a copy of the fixture (labels stripped, or the future rewritten) and the same
    seed; those run with the tiny test configuration, like the original. Real data (the MIMIC-IV demo,
    recognised by its ``metadata/dataset.json``) runs with ``fixtures.demo_subset_config`` instead, or
    femr_runner's full sizes with ``MOTOR_PLUS_DEMO_SCALE=full``.
    """
    tmp_path = Path(tmp_path)
    seed = int(inputs.get("seed", 0))
    splits = list(inputs.get("splits", ["held_out"]))
    canaries: dict[str, str] = {}
    if inputs.get("external_meds_dir"):
        meds = Path(inputs["external_meds_dir"])  # never modified: it may be shared (the MIMIC-IV demo)
    else:
        meds = build_zero_shot_dataset(tmp_path / "dataset")
        canaries = add_split_canaries(meds)
    if _is_fixture(meds):
        config = tiny_config()
        default_labels = meds / "task_labels" / "signal"
        default_task = meds / "tasks" / "signal.yaml"
        default_predicates = meds / "predicates.yaml"
    else:
        config = demo_config() if os.environ.get("MOTOR_PLUS_DEMO_SCALE") == "full" else demo_subset_config()
        default_labels = default_task = default_predicates = None
    labels = Path(inputs.get("external_labels_dir") or default_labels)
    index = Path(inputs.get("external_index_dir") or labels)
    evaluation_labels = Path(inputs.get("external_evaluation_labels_dir") or labels)
    criteria = Path(inputs.get("external_task_criteria_file") or default_task)
    predicates = inputs.get("external_predicates_file") or default_predicates
    artifacts, _ = run_profile(
        tmp_path / "run",
        config=config,
        external_meds_dir=meds,
        external_index_dir=index,
        external_task_criteria_file=criteria,
        external_predicates_file=predicates,
        external_evaluation_labels_dir=evaluation_labels,
        splits=splits,
        seed=seed,
        profile=profile,
    )
    recorded = {
        "seed": seed,
        "external_meds_dir": meds,
        "external_labels_dir": labels,
        "external_index_dir": index,
        "external_evaluation_labels_dir": evaluation_labels,
        "external_task_criteria_file": criteria,
    }
    if predicates is not None:
        recorded["external_predicates_file"] = Path(predicates)
    return E2EResult(artifacts=artifacts, labels_dir=labels, splits=splits, inputs=recorded, canaries=canaries)


def fitted_codes(artifacts: Mapping[str, Path]) -> set[str]:
    """Every code MOTOR+ fitted a population statistic for.

    MOTOR+ fits three code sets, all in ``pretrain`` and all on the training split: the hierarchical
    tokenizer's vocabulary (``motor_model/dictionary.msgpack``), the MOTOR task head's codes
    (``motor_model/motor_task.pkl``), and the aces-to-motor vocabulary derived from it (``metadata.json``).
    ``preprocess_data`` fits nothing (a ``meds_reader`` conversion and an empty ontology).
    """
    import pickle

    import msgpack

    pretrained = Path(artifacts["pretrain"])
    dictionary = msgpack.unpackb((pretrained / "motor_model" / "dictionary.msgpack").read_bytes())
    codes = {str(entry["code_string"]) for entry in dictionary["vocab"] if entry.get("code_string") is not None}
    with open(pretrained / "motor_model" / "motor_task.pkl", "rb") as handle:
        codes |= {str(code) for code in pickle.load(handle).task_to_index_map}
    codes |= set(json.loads((pretrained / "metadata.json").read_text())["vocabulary"])
    return codes


def prepare_meds_dev_run(meds_dev, tmp_path, *, profile: str):
    """Drive the whole profile through MEDS-DEV's isolated algorithm environment.

    ``mode=full`` runs unsupervised-train (preprocess, pretrain), then supervised-predict, threading
    ``model_initialization_dir`` between them. The task reaches the algorithm as ``{task_criteria_path}``
    (MEDS-DEV PR #330); the tiny configuration reaches the three commands through ``MOTOR_PLUS_ARGS``
    (``algorithms/zero_shot_direct/model.yaml``). ``MOTOR_WHEELHOUSE`` adds locally built wheels to
    ``UV_FIND_LINKS`` for hosts with no published ``meds_reader`` / ``torch_hawk`` / ``xformers`` wheels.
    """
    tmp_path = Path(tmp_path)
    dataset = build_zero_shot_dataset(tmp_path / "dataset")
    labels_dir = dataset / "task_labels" / "signal"
    output_dir = tmp_path / "meds-dev-output"
    os.environ["MOTOR_PLUS_ARGS"] = f"config_file={tiny_config().save(tmp_path / 'config.json')}"
    wheelhouse = os.environ.get("MOTOR_WHEELHOUSE")
    if wheelhouse and Path(wheelhouse).is_dir():
        existing = os.environ.get("UV_FIND_LINKS")
        os.environ["UV_FIND_LINKS"] = f"{wheelhouse}{os.pathsep}{existing}" if existing else wheelhouse
    args = [
        f"dataset_dir={dataset}",
        f"labels_dir={labels_dir}",
        f"output_dir={output_dir}",
        f"predicates_path={dataset / 'predicates.yaml'}",
        f"task_criteria_path={dataset / 'tasks' / 'signal.yaml'}",
        f"dataset_name={DATASET_NAME}",
        "task_name=signal",
        "dataset_type=full",
        "mode=full",
        "do_overwrite=true",
    ]
    predictions_dir = output_dir / DATASET_NAME / "signal" / "predict" / "predictions"
    return MEDSDevRun(args=args, predictions_dir=predictions_dir, labels_dir=labels_dir, splits=["held_out"])
