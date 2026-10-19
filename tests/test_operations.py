import os
import subprocess
import sys
from pathlib import Path

import yaml

from meds_model_contract import MODEL_PROFILES


ROOT = Path(__file__).parents[1]


def test_model_yaml_is_a_meds_dev_descriptor():
    descriptor = yaml.safe_load((ROOT / "model.yaml").read_text())
    assert set(descriptor) == {"metadata", "commands"}
    assert "supervised" in descriptor["commands"]
    assert descriptor["commands"]["supervised"]["predict"]


def test_slurm_dry_run_is_non_mutating():
    before = {p.relative_to(ROOT) for p in ROOT.rglob("*")}
    result = subprocess.run(
        ["bash", "slurm/submit.sh", "--dry-run"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            # `submit.sh` calls `meds-model commands` by bare name; without the venv on PATH the gate
            # would pass or fail on whether the caller had it activated (as in meds-model-motor).
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
            # The zero-shot stages need the task and the index; a dry run only prints them.
            "MEDS_ROOT": "/data/meds",
            "LABELS_DIR": "/data/labels",
            "TASK_CRITERIA_FILE": "/data/tasks/task.yaml",
            "PREDICATES_FILE": "/data/predicates.yaml",
        },
    )
    after = {p.relative_to(ROOT) for p in ROOT.rglob("*")}
    assert before == after
    for command in MODEL_PROFILES["zero_shot_materialized"]:
        assert command.value in result.stdout
    assert "sbatch" in result.stdout
