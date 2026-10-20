"""Model-owned profile adapters plus shared MEDS-DEV MIMIC demo provisioning."""

import dataclasses
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class E2EResult:
    """Artifacts plus the requested evaluation index used to verify prediction keys."""

    artifacts: Mapping[str, Path]
    labels_dir: Path
    splits: Sequence[str]
    # The external inputs passed to the commands. Zero-shot profiles MUST include external_task_criteria_file
    # (and external_predicates_file when used) so tests can check which task each artifact answers.
    inputs: Mapping[str, Any] = field(default_factory=dict)
    # The exact arguments the run passed to `predict`. The label-blindness check reruns `predict` with them
    # on an index whose label columns are removed.
    predict_arguments: Mapping[str, Any] | None = None
    # The codes `tests.signal.add_split_canaries` placed in tuning and held-out subjects of the fixture.
    canaries: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MEDSDevRun:
    """MEDS-DEV invocation plus the evaluation index its predictions must cover."""

    args: Sequence[str]
    predictions_dir: Path
    labels_dir: Path
    splits: Sequence[str]


def run_profile(
    tmp_path,
    *,
    external_meds_dir,
    external_labels_dir,
    external_task_criteria_file,
    external_predicates_file=None,
    splits=("held_out",),
    overrides=None,
    pretrained_dir=None,
    data_dir=None,
    base_settings=None,
):
    """Run the real `preprocess_data -> pretrain -> predict` chain.

    Commands are dispatched through `ModelRepository`, the object `meds-model` uses, so the registered
    implementations run rather than their internals. `data_dir` / `pretrained_dir` reuse earlier
    artifacts, which is how the primary-behavior test asks two tasks of one pre-trained backbone.
    """
    from meds_model_contract import ModelRepository
    from motor_plus.commands import COMMANDS

    from .fixtures import tiny_settings

    repository = ModelRepository("zero_shot_direct", COMMANDS)
    root = Path(tmp_path)
    # `base_settings` replaces the tiny defaults rather than layering on them: `demo_settings` works by
    # *removing* tiny's size overrides so femr_runner's values apply, which a merge would undo.
    settings = {**(tiny_settings() if base_settings is None else base_settings), **(overrides or {})}

    def section(prefix):
        # Each command refuses another command's namespaced arguments, so the driver splits them.
        selected = {key: value for key, value in settings.items() if key.startswith(f"{prefix}.")}
        if external_predicates_file is not None and prefix in {"preprocess", "predict"}:
            selected["external_predicates_file"] = str(external_predicates_file)
        return selected

    task = {"external_task_criteria_file": str(external_task_criteria_file)}
    artifacts = {}
    artifacts["preprocess_data"] = Path(data_dir) if data_dir else repository.run(
        "preprocess_data",
        {
            **section("preprocess"),
            "external_meds_dir": str(external_meds_dir),
            "output_data_dir": str(root / "data"),
            "do_overwrite": True,
        },
    )
    artifacts["pretrain"] = Path(pretrained_dir) if pretrained_dir else repository.run(
        "pretrain",
        {
            **section("pretrain"),
            "input_data_dir": str(artifacts["preprocess_data"]),
            "output_pretrained_model_dir": str(root / "pretrained"),
            "do_overwrite": True,
        },
    )
    predict_arguments = {
        **section("predict"),
        **task,
        "input_data_dir": str(artifacts["preprocess_data"]),
        "input_pretrained_model_dir": str(artifacts["pretrain"]),
        "external_labels_dir": str(external_labels_dir),
        "splits": list(splits),
        "output_predictions_dir": str(root / f"predictions-{Path(external_task_criteria_file).stem}"),
        "do_overwrite": True,
    }
    artifacts["predict"] = repository.run("predict", predict_arguments)
    inputs = {"external_meds_dir": str(external_meds_dir), "external_labels_dir": str(external_labels_dir), **task}
    if external_predicates_file is not None:
        inputs["external_predicates_file"] = str(external_predicates_file)
    return E2EResult(
        artifacts=artifacts,
        labels_dir=Path(external_labels_dir),
        splits=list(splits),
        inputs=inputs,
        predict_arguments=predict_arguments,
    )


def run_e2e(tmp_path, **inputs):
    """Build the zero-shot fixture and run the real profile; `external_*` inputs override it.

    Given an `external_meds_dir` -- only the MIMIC-IV demo test does that -- the settings switch to
    `demo_settings`, which the dense demo needs (see `fixtures.demo_settings`).
    """
    from .fixtures import build_zero_shot_dataset, demo_settings, demo_subset_settings

    root = Path(tmp_path)
    if "external_meds_dir" in inputs:
        # The demo gate validates execution; femr_runner's full sizes are opt-in (see the fixtures).
        base = demo_settings() if os.environ.get("MOTOR_PLUS_DEMO_SCALE") == "full" else demo_subset_settings()
        overrides = inputs.pop("overrides", None)
        return run_profile(root / "run", base_settings=base, overrides=overrides, **inputs)

    from .signal import add_split_canaries

    dataset = build_zero_shot_dataset(root / "dataset")
    canaries = add_split_canaries(dataset)
    result = run_profile(
        root / "run",
        external_meds_dir=dataset,
        external_labels_dir=dataset / "task_labels" / "signal",
        external_task_criteria_file=dataset / "tasks" / "signal.yaml",
        external_predicates_file=dataset / "predicates.yaml",
        splits=inputs.get("splits", ("held_out",)),
    )
    return dataclasses.replace(result, canaries=canaries)


def fitted_codes(artifacts: Mapping[str, Path]) -> set[str]:
    """Return every code the model fitted a population statistic for: its vocabulary, frequency tables,
    selected features, or bins.

    The transductive-fitting check requires the split canaries to be absent from this set (SPEC section
    2.1). MOTOR+ fits three code sets, all in `pretrain` and all on the training split: the hierarchical
    tokenizer's vocabulary (`motor_model/dictionary.msgpack`), the MOTOR task head's codes
    (`motor_model/motor_task.pkl`), and the aces-to-motor vocabulary derived from it (`metadata.json`).
    """
    import json
    import pickle

    import msgpack

    pretrained = Path(artifacts["pretrain"])
    dictionary = msgpack.unpackb((pretrained / "motor_model" / "dictionary.msgpack").read_bytes())
    codes = {str(entry["code_string"]) for entry in dictionary["vocab"] if entry.get("code_string") is not None}
    with open(pretrained / "motor_model" / "motor_task.pkl", "rb") as handle:
        codes |= {str(code) for code in pickle.load(handle).task_to_index_map}
    codes |= set(json.loads((pretrained / "metadata.json").read_text())["vocabulary"])
    return codes


def prepare_meds_dev_run(meds_dev, tmp_path):
    """Drive the whole profile through MEDS-DEV's isolated model environment.

    `mode=full` runs unsupervised-train (preprocess, pretrain), then supervised-predict (predict),
    threading `model_initialization_dir` between them. The task reaches the model as
    `{task_criteria_path}` (MEDS-DEV PR #330's explicit `task_criteria_path` argument, since the
    fixture task is not registered in MEDS-DEV).
    """
    from .fixtures import build_zero_shot_dataset, tiny_settings

    tmp_path = Path(tmp_path)
    dataset = build_zero_shot_dataset(tmp_path / "dataset")
    labels_dir = dataset / "task_labels" / "signal"
    output_dir = tmp_path / "meds-dev-output"
    _export_settings(tiny_settings())
    args = [
        f"dataset_dir={dataset}",
        f"labels_dir={labels_dir}",
        f"output_dir={output_dir}",
        f"predicates_path={dataset / 'predicates.yaml'}",
        f"task_criteria_path={dataset / 'tasks' / 'signal.yaml'}",
        "dataset_name=motor_plus_signal",
        "task_name=signal",
        "dataset_type=full",
        "mode=full",
        "do_overwrite=true",
    ]
    predictions_dir = output_dir / "motor_plus_signal" / "signal" / "predict" / "predictions"
    return MEDSDevRun(args=args, predictions_dir=predictions_dir, labels_dir=labels_dir, splits=["held_out"])


def _export_settings(settings):
    """Put test-scale settings where `model.yaml`'s `${oc.env:MOTOR_PLUS_*_ARGS,''}` suffixes read them.

    MEDS-DEV formats commands with its own template variables only, so this is how the gate runs a
    laptop-sized architecture while `model.yaml` keeps the command strings a real user runs.
    `MOTOR_WHEELHOUSE` adds locally built wheels to `UV_FIND_LINKS` for hosts with
    no published `meds_reader` / `torch_hawk` / `xformers` wheels.
    """
    for prefix, variable in (
        ("preprocess", "MOTOR_PLUS_PREPROCESS_ARGS"),
        ("pretrain", "MOTOR_PLUS_PRETRAIN_ARGS"),
        ("predict", "MOTOR_PLUS_PREDICT_ARGS"),
    ):
        selected = [f"{key}={value}" for key, value in settings.items() if key.startswith(f"{prefix}.")]
        os.environ[variable] = " ".join(selected)

    wheelhouse = os.environ.get("MOTOR_WHEELHOUSE")
    if wheelhouse and Path(wheelhouse).is_dir():
        existing = os.environ.get("UV_FIND_LINKS")
        os.environ["UV_FIND_LINKS"] = f"{wheelhouse}{os.pathsep}{existing}" if existing else wheelhouse


def prepare_mimic_demo(meds_dev, tmp_path):
    """Return MEDS-DEV's ``(MIMIC demo, task labels, MIMIC predicates)`` paths.

    Use ``MEDS_DEMO_DIR`` when set; otherwise invoke MEDS-DEV's own demo builder. Pin an existing
    demo-compatible MEDS-DEV task rather than defining a task in this repository.
    """
    from .integration import RUN_TIMEOUT, run, venv_bin

    configured = os.environ.get("MEDS_DEMO_DIR")
    dataset_dir = Path(configured).resolve() if configured else tmp_path / "mimic-iv-demo"
    if not configured:
        run(
            [
                venv_bin(meds_dev) / "meds-dev-dataset",
                "dataset=MIMIC-IV",
                f"output_dir={dataset_dir}",
                "demo=true",
            ],
            timeout=RUN_TIMEOUT,
        )
    labels_dir = tmp_path / "mortality-in-icu-first-24h"
    run(
        [
            venv_bin(meds_dev) / "meds-dev-task",
            "task=mortality/in_icu/first_24h",
            "dataset=MIMIC-IV",
            f"dataset_dir={dataset_dir}",
            f"output_dir={labels_dir}",
        ],
        # MEDS-DEV's task runner launches venv-installed helpers by bare name.
        # Prepend the pinned checkout so an ambient MEDS-DEV install cannot win.
        env={"PATH": f"{venv_bin(meds_dev)}{os.pathsep}{os.environ['PATH']}"},
        timeout=RUN_TIMEOUT,
    )
    predicates_file = meds_dev / "src" / "MEDS_DEV" / "datasets" / "MIMIC-IV" / "predicates.yaml"
    return dataset_dir, labels_dir, predicates_file


def mimic_task_criteria(meds_dev) -> Path:
    """MEDS-DEV's own ACES criteria for the demo task: what a zero-shot model is asked to predict."""
    return meds_dev / "src" / "MEDS_DEV" / "tasks" / "mortality" / "in_icu" / "first_24h.yaml"
