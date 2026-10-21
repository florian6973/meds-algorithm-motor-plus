"""Command settings, parsed from the contract's `key=value` command line.

Every default is gkondas/femr_runner @ 0890ff2's value, cited at the field (`train.py`, `eval.py`,
`scripts/meds_reader_convert.sh`, `conf/eval.yaml`). femr_runner hardcodes them, or reads them from a
cluster path; here they are arguments so tests can shrink a run explicitly, but a default is never a
test value. Names are namespaced by command (`pretrain.n_layers`), and a key namespaced for another
command is refused rather than silently ignored.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, ClassVar

STANDARD_ARGUMENTS = frozenset(
    {
        "external_meds_dir",
        "external_labels_dir",
        "external_predicates_file",
        "external_task_criteria_file",
        "task_name",
        "input_data_dir",
        "input_pretrained_model_dir",
        "output_data_dir",
        "output_pretrained_model_dir",
        "output_predictions_dir",
        "splits",
        "do_overwrite",
    }
)

_TYPES = {"bool": bool, "int": int, "float": float, "str": str}


def _coerce(value: Any, kind: type) -> Any:
    if kind is bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in {"true", "1", "yes"}:
            return True
        if text in {"false", "0", "no"}:
            return False
        raise ValueError(f"expected a boolean, got {value!r}")
    if kind is int:
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError(f"expected an integer, got {value!r}")
        return int(value)
    return kind(value)


@dataclass(frozen=True)
class _Section:
    PREFIX = ""

    @classmethod
    def from_arguments(cls, arguments: Mapping[str, Any]):
        prefix = f"{cls.PREFIX}."
        kinds = {field.name: _TYPES[str(field.type)] for field in fields(cls)}
        values = {}
        for key, value in arguments.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            if name not in kinds:
                raise ValueError(f"Unknown argument {key!r}")
            try:
                values[name] = _coerce(value, kinds[name])
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    # femr_runner's value where motor+'s default deliberately differs from it.
    FEMR_RUNNER_VALUES: ClassVar[dict[str, Any]] = {}

    def overrides(self) -> dict[str, dict[str, Any]]:
        """Settings that differ from femr_runner's value, so a deviation is visible in the manifest."""
        out = {}
        for field in fields(self):
            current = getattr(self, field.name)
            femr_runner = self.FEMR_RUNNER_VALUES.get(field.name, field.default)
            if current != femr_runner:
                out[field.name] = {"value": current, "femr_runner": femr_runner}
        return out


@dataclass(frozen=True)
class PreprocessConfig(_Section):
    """`scripts/meds_reader_convert.sh` and `scripts/flat_ont.py`."""

    PREFIX = "preprocess"

    convert_num_threads: int = 16  # meds_reader_convert.sh: --num_threads 16


@dataclass(frozen=True)
class PretrainConfig(_Section):
    """`scripts/train.py`: tokenizer, MOTOR prefit, batches, model and HF Trainer, all as femr_runner.

    `adopt_motor_model_dir` / `adopt_checkpoint_dir` publish a checkpoint femr_runner itself trained
    (its `motor_model/` and a `tmp_trainer/<run>[/checkpoint-*]` directory) instead of training.
    """

    PREFIX = "pretrain"
    FEMR_RUNNER_VALUES = {"exact_windowing": True}

    # get_tokenizer
    vocab_size: int = 12000
    tokenizer_min_fraction: float = 1e-30
    # get_motor_task
    num_tasks: int = 8192
    num_bins: int = 8
    final_layer_size: int = 512
    task_min_fraction: float = 1e-4
    # get_batches: 16384 // 64 = a 256-event window, the only real context cap
    tokens_per_batch: int = 16384
    min_subjects_per_batch: int = 64
    num_proc: int = 16
    # femr_runner HEAD patches MOTORTask.needs_exact to True (exact windowing). motor+ default: OFF, femr's
    # one end-anchored window per subject -- the operator's decision of 2026-10-21; see
    # IMPLEMENTATION_REPORT.md "Deviation from femr_runner HEAD: exact windowing disabled".
    exact_windowing: bool = False
    # load_data: meds_reader.SubjectDatabase(..., num_threads=16)
    db_num_threads: int = 16
    # build_model
    n_layers: int = 8
    hidden_size: int = 768
    intermediate_size: int = 1536
    n_heads: int = 12
    attention_width: int = 256
    # train_model (HF Trainer; fp32, AdamW defaults incl. beta2 0.999, no warmup)
    learning_rate: float = 1e-4
    weight_decay: float = 0.1
    num_train_epochs: float = 2.0
    eval_steps: int = 5000
    save_steps: int = 5000
    logging_steps: int = 100
    early_stopping_patience: int = 3
    dataloader_num_workers: int = 8
    # Not in femr_runner; defaults reproduce its behaviour (all subjects, epochs decide the step count).
    # Smoke runs on real data (the MIMIC-IV demo gate) cap the pretraining subjects and steps here.
    max_train_subjects: int = 0
    max_tuning_subjects: int = 0
    max_steps: int = -1
    # Not in femr_runner, which lets the Trainer pick the device: `auto` keeps that behaviour.
    device: str = "auto"
    adopt_motor_model_dir: str = ""
    adopt_checkpoint_dir: str = ""


@dataclass(frozen=True)
class PredictConfig(_Section):
    """`predict`: aces-to-motor encode options, `scripts/eval.py` scoring (`conf/eval.yaml` `infer:`),
    then aces-to-motor's `DecodeOptions` and threshold."""

    PREFIX = "predict"

    unmatched: str = "marginal"
    allow_end_rooted: bool = True
    tokens_per_batch: int = 16384  # conf/eval.yaml infer.tokens_per_batch
    min_subjects_per_batch: int = 64  # eval.py run_inference, hardcoded: the training window
    num_proc: int = 16  # conf/eval.yaml infer.num_proc
    device: str = "cuda"  # conf/eval.yaml infer.device (falls back to CPU without CUDA, as eval.py does)
    marginal_grid_points: int = 64
    threshold: float = 0.5
    n_quantiles: int = 128
    n_mc_samples: int = 512
    seed: int = 0


SECTIONS = {
    section.PREFIX: section for section in (PreprocessConfig, PretrainConfig, PredictConfig)
}


def unknown_arguments(arguments: Mapping[str, Any], sections: tuple[str, ...]) -> list[str]:
    allowed = set(STANDARD_ARGUMENTS)
    for prefix in sections:
        allowed.update(f"{prefix}.{field.name}" for field in fields(SECTIONS[prefix]))
    return sorted(key for key in arguments if key not in allowed)


def config_digest(payload: Mapping[str, Any]) -> str:
    text = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"
