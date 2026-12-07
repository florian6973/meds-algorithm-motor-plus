"""MOTOR+ settings: one frozen configuration with a group per step.

Every default is gkondas/femr_runner @ 0890ff2's value, cited at the field (`train.py`, `eval.py`,
`scripts/meds_reader_convert.sh`, `conf/eval.yaml`). femr_runner hardcodes them, or reads them from a
cluster path; here they are configuration so tests can shrink a run explicitly, but a default is never a
test value. Supply overrides with ``config_file=<json|yaml>``, e.g. ``{"pretrain": {"n_layers": 2}}``.

The same configuration is recorded in every artifact, and core refuses a pretrained artifact whose
configuration differs from the one ``predict_zero_shot_direct`` runs with, so training and scoring settings
(the window, in particular) cannot drift apart silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar

from meds_algorithm import AlgorithmConfig
from meds_algorithm.serialization import Serializable

# femr 0.2.4's `FEMRBatchProcessor.convert_dataset` hands `num_proc // 4` to `datasets`, so a smaller value
# becomes `multiprocess.Pool(0)` and fails. Fixed on femr main (264eb13), in no release.
MIN_NUM_PROC = 4
_DEVICES = ("auto", "cpu", "cuda")


class _Group(Serializable):
    # femr_runner's value where motor+'s default deliberately differs from it.
    FEMR_RUNNER_VALUES: ClassVar[dict[str, Any]] = {}

    def differing_from_femr_runner(self) -> dict[str, dict[str, Any]]:
        """Settings that differ from femr_runner's value, so a deviation is visible in the artifact."""
        out = {}
        for item in fields(self):
            current = getattr(self, item.name)
            reference = self.FEMR_RUNNER_VALUES.get(item.name, item.default)
            if current != reference:
                out[item.name] = {
                    "value": str(current) if isinstance(current, Path) else current,
                    "femr_runner": reference,
                }
        return out


def _positive(group: Serializable, *names: str) -> None:
    for name in names:
        if getattr(group, name) <= 0:
            raise ValueError(f"{type(group).__name__}.{name} must be positive")


@dataclass(frozen=True)
class PreprocessSettings(_Group):
    """`scripts/meds_reader_convert.sh` and `scripts/flat_ont.py`."""

    convert_num_threads: int = 16  # meds_reader_convert.sh: --num_threads 16

    def validate(self) -> None:
        _positive(self, "convert_num_threads")


@dataclass(frozen=True)
class PretrainSettings(_Group):
    """`scripts/train.py`: tokenizer, MOTOR prefit, batches, model and HF Trainer, all as femr_runner.

    `adopt_motor_model_dir` / `adopt_checkpoint_dir` publish a checkpoint femr_runner itself trained
    (its `motor_model/` and a `tmp_trainer/<run>[/checkpoint-*]` directory) instead of training.
    """

    FEMR_RUNNER_VALUES: ClassVar[dict[str, Any]] = {"exact_windowing": True}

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
    adopt_motor_model_dir: Path | None = None
    adopt_checkpoint_dir: Path | None = None

    @property
    def window_length(self) -> int:
        return self.tokens_per_batch // self.min_subjects_per_batch

    @property
    def adopting(self) -> bool:
        return self.adopt_motor_model_dir is not None

    def validate(self) -> None:
        _positive(
            self, "vocab_size", "num_tasks", "num_bins", "final_layer_size", "tokens_per_batch",
            "min_subjects_per_batch", "db_num_threads", "n_layers", "hidden_size", "intermediate_size",
            "n_heads", "attention_width", "learning_rate", "num_train_epochs", "eval_steps", "save_steps",
            "logging_steps", "early_stopping_patience",
        )
        if self.num_proc < MIN_NUM_PROC:
            raise ValueError(
                f"pretrain.num_proc must be >= {MIN_NUM_PROC}: femr 0.2.4 passes num_proc // 4 to datasets"
            )
        if self.window_length < 1:
            raise ValueError("pretrain.tokens_per_batch // min_subjects_per_batch must be at least 1")
        if min(self.dataloader_num_workers, self.max_train_subjects, self.max_tuning_subjects) < 0:
            raise ValueError("worker counts and subject caps must be nonnegative")
        if self.max_steps == 0 or self.max_steps < -1:
            raise ValueError("pretrain.max_steps must be -1 (epochs decide) or positive")
        if self.device not in _DEVICES:
            raise ValueError(f"pretrain.device must be one of {_DEVICES}")
        if (self.adopt_motor_model_dir is None) != (self.adopt_checkpoint_dir is None):
            raise ValueError("adoption needs both pretrain.adopt_motor_model_dir and pretrain.adopt_checkpoint_dir")


@dataclass(frozen=True)
class PredictSettings(_Group):
    """aces-to-motor encode options, `scripts/eval.py` scoring (`conf/eval.yaml` `infer:`), then
    aces-to-motor's `DecodeOptions` and threshold. The Monte Carlo decode is seeded with the request seed."""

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

    @property
    def window_length(self) -> int:
        return self.tokens_per_batch // self.min_subjects_per_batch

    def validate(self) -> None:
        _positive(self, "tokens_per_batch", "min_subjects_per_batch", "marginal_grid_points", "n_quantiles", "n_mc_samples")
        if self.num_proc < MIN_NUM_PROC:
            raise ValueError(
                f"predict.num_proc must be >= {MIN_NUM_PROC}: femr 0.2.4 passes num_proc // 4 to datasets"
            )
        if self.device not in _DEVICES:
            raise ValueError(f"predict.device must be one of {_DEVICES}")
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("predict.threshold must be in [0, 1]")


@dataclass(frozen=True)
class MOTORPlusConfig(AlgorithmConfig):
    """The three steps' settings. ``pretrain`` and ``predict`` must use the same event window."""

    preprocess: PreprocessSettings = field(default_factory=PreprocessSettings)
    pretrain: PretrainSettings = field(default_factory=PretrainSettings)
    predict: PredictSettings = field(default_factory=PredictSettings)

    def validate(self) -> None:
        super().validate()
        if self.predict.window_length != self.pretrain.window_length:
            raise ValueError(
                f"predict window {self.predict.window_length} != pretrain window {self.pretrain.window_length}: "
                "eval.py scores at the training window (tokens_per_batch // min_subjects_per_batch)"
            )

    def differing_from_femr_runner(self) -> dict[str, dict[str, dict[str, Any]]]:
        groups = {name: getattr(self, name).differing_from_femr_runner() for name in ("preprocess", "pretrain", "predict")}
        return {name: values for name, values in groups.items() if values}
