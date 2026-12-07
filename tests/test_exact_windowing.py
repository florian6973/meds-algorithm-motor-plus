"""`pretrain.exact_windowing`: femr_runner's patch, off by default in motor+ and kept working when on.

Off (motor+ default): femr's non-exact branch, one end-anchored window per subject. On (femr_runner
HEAD): MOTORTask.needs_exact is patched to True and the whole timeline is tiled. Both run the real
`pretrain` step on the same converted fixture; the artifact records the deviation either way.
"""

import json

import pytest
import yaml

from motor_plus import _femr_runner as femr_runner
from motor_plus.motor_plus import create_repository

from .fixtures import build_zero_shot_dataset, tiny_config

pytestmark = pytest.mark.slow


def test_exact_windowing_is_a_recorded_setting_off_by_default(tmp_path):
    dataset = build_zero_shot_dataset(tmp_path / "dataset", n_train=32, n_tuning=8, n_held_out=4)
    repository = create_repository()
    configs = {
        exact: tiny_config(pretrain={"max_steps": 2, **({} if exact is None else {"exact_windowing": exact})})
        for exact in (None, True)
    }
    data_dir = tmp_path / "data"
    repository.run(
        "preprocess_data",
        {
            "config_file": str(configs[None].save(tmp_path / "config-None.json")),
            "external_meds_dir": str(dataset),
            "output_data_dir": str(data_dir),
        },
    )

    states, manifests = {}, {}
    try:
        for exact, config in configs.items():
            artifact = tmp_path / f"pretrained-{exact}"
            repository.run(
                "pretrain",
                {
                    "config_file": str(config.save(tmp_path / f"config-{exact}.json")),
                    "input_data_dir": str(data_dir),
                    "output_pretrained_algorithm_dir": str(artifact),
                },
            )
            states[exact] = json.loads((artifact / "pretrained.json").read_text())
            manifests[exact] = yaml.safe_load((artifact / "manifest.yaml").read_text())
    finally:
        femr_runner.set_exact_windowing(False)  # the switch is process-wide; leave motor+'s default

    off, on = states[None], states[True]
    assert off["exact_windowing"] is False and on["exact_windowing"] is True
    # The default is a recorded deviation from femr_runner; turning the patch on removes it.
    assert off["settings_differing_from_femr_runner"]["pretrain"]["exact_windowing"] == {"value": False, "femr_runner": True}
    assert "exact_windowing" not in on["settings_differing_from_femr_runner"]["pretrain"]
    assert manifests[None]["command"]["config_digest"] != manifests[True]["command"]["config_digest"]
    # One window per subject vs the tiled timeline: the patched path builds more batches.
    assert on["train_batches"] > off["train_batches"], (on["train_batches"], off["train_batches"])
