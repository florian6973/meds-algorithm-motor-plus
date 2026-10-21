"""`pretrain.exact_windowing`: femr_runner's patch, off by default in motor+ and kept working when on.

Off (motor+ default): femr's non-exact branch, one end-anchored window per subject. On (femr_runner
HEAD): MOTORTask.needs_exact is patched to True and the whole timeline is tiled. Both run the real
`pretrain` command on the same converted fixture; the manifest records the deviation either way.
"""

import json

import pytest
import yaml

from meds_model_contract import ModelRepository
from motor_plus import femr_runner
from motor_plus.commands import COMMANDS

from .fixtures import build_zero_shot_dataset, tiny_settings

pytestmark = pytest.mark.slow


def test_exact_windowing_is_a_recorded_setting_off_by_default(tmp_path):
    dataset = build_zero_shot_dataset(tmp_path / "dataset", n_train=32, n_tuning=8, n_held_out=4)
    repository = ModelRepository("zero_shot_direct", COMMANDS)
    data_dir = repository.run(
        "preprocess_data",
        {"preprocess.convert_num_threads": 1, "external_meds_dir": str(dataset), "output_data_dir": str(tmp_path / "data")},
    )
    pretrain = {key: value for key, value in tiny_settings().items() if key.startswith("pretrain.")}
    pretrain["pretrain.max_steps"] = 2

    states, manifests = {}, {}
    try:
        for exact in (None, True):
            arguments = {**pretrain, "input_data_dir": str(data_dir), "output_pretrained_model_dir": str(tmp_path / f"pretrained-{exact}")}
            if exact is not None:
                arguments["pretrain.exact_windowing"] = exact
            artifact = repository.run("pretrain", arguments)
            states[exact] = json.loads((artifact / "pretrained.json").read_text())
            manifests[exact] = yaml.safe_load((artifact / "manifest.yaml").read_text())
    finally:
        femr_runner.set_exact_windowing(False)  # the switch is process-wide; leave motor+'s default

    off, on = states[None], states[True]
    assert off["exact_windowing"] is False and on["exact_windowing"] is True
    # The default is a recorded deviation from femr_runner; turning the patch on removes it.
    assert off["settings_differing_from_femr_runner"]["exact_windowing"] == {"value": False, "femr_runner": True}
    assert "exact_windowing" not in on["settings_differing_from_femr_runner"]
    assert manifests[None]["command"]["config_digest"] != manifests[True]["command"]["config_digest"]
    # One window per subject vs the tiled timeline: the patched path builds more batches.
    assert on["train_batches"] > off["train_batches"], (on["train_batches"], off["train_batches"])
