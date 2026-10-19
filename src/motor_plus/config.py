"""Configuration for the four commands, parsed from the contract's `key=value` command line.

Vendored from florian6973/meds-model-motor @ ce686d0 (`src/motor/config.py`). `preprocess` and
`pretrain` are unchanged; the supervised section is dropped (this is the zero-shot profile), and
`infer` / `predict` are this repository's own.

Every knob has a default here rather than being buried at its use site, because these values end up
in `manifest.yaml` as `command.config_digest` and as the recorded settings block: a run whose
hyperparameters exist only as literals inside a function cannot be compared with another run.

Names are namespaced by command (`pretrain.n_layers`, `supervised.horizon_days`) so a single
argument list can never silently apply a pre-training knob to fine-tuning.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any

# Arguments the contract itself defines. Anything outside these and the per-command sections is a
# typo, and a typo in a `key=value` interface is otherwise silent -- the misspelled knob simply keeps
# its default and the run looks fine.
STANDARD_ARGUMENTS = frozenset(
    {
        "external_meds_dir",
        "external_labels_dir",
        "external_predicates_file",
        "input_data_dir",
        "input_pretrained_model_dir",
        "input_inference_subdir",
        "external_task_criteria_file",
        "task_name",
        "output_data_dir",
        "output_pretrained_model_dir",
        "output_inference_subdir",
        "output_predictions_dir",
        "splits",
        "do_overwrite",
    }
)


def _coerce(value: Any, kind: Any) -> Any:
    """Turn a command-line string into the field's declared type.

    `__main__` JSON-decodes what it can, so `pretrain.lr=1e-4` arrives as a float but
    `pretrain.precision=bf16` arrives as a string and `pretrain.exact_windowing=true` as a bool.
    A declared `int` receiving `2.0` is an error rather than a silent truncation.
    """
    if value is None:
        return None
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
        if isinstance(value, bool):
            raise ValueError(f"expected an integer, got {value!r}")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"expected an integer, got {value!r}")
        return int(value)
    if kind is float:
        return float(value)
    if kind is str:
        return str(value)
    return value


@dataclass(frozen=True)
class _Section:
    """A namespaced block of settings that can be built from a flat argument mapping."""

    PREFIX = ""

    @classmethod
    def from_arguments(cls, arguments: Mapping[str, Any]) -> "_Section":
        prefix = f"{cls.PREFIX}."
        values: dict[str, Any] = {}
        types = {field.name: field.type for field in fields(cls)}
        for key, value in arguments.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            if name not in types:
                raise ValueError(f"Unknown argument {key!r}")
            kind = types[name]
            # `from __future__ import annotations` leaves field types as strings; the sections below
            # only use plain scalars and `X | None`, so resolving the leading name is enough.
            base = str(kind).split("|")[0].strip()
            resolved = {"bool": bool, "int": int, "float": float, "str": str}.get(base)
            try:
                values[name] = _coerce(value, resolved)
            except ValueError as error:
                raise ValueError(f"{key}: {error}") from error
        return cls(**values)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def overrides(self) -> dict[str, dict[str, Any]]:
        """Fields whose value differs from this section's default, with both values.

        A config digest makes every value *auditable* and no value *noticeable*, and nobody audits
        what they have no reason to suspect. This port carried `tokenizer_min_fraction=1e-30` — 27
        orders of magnitude from femr's own default — faithfully recorded in every manifest for a
        week, and it surfaced only because it was mentioned in passing while explaining something
        else. Recording the *deviation* rather than the value turns it into a line a reader sees
        instead of a value someone would have to go looking for.

        Two things this must not do, both learned from `model-07-motor-cp` building the same thing:

        * **Not over-claim.** A list that reports non-deviations trains a reader to skim it, which is
          the invisible-digest failure arriving from the other direction. Only genuine differences.
        * **Not cry wolf on equal values.** `asdict` leaves a tuple a tuple while JSON renders it as
          a list, so `("train", "tuning") != ["train", "tuning"]` compares unequal and would report a
          deviation for a config that matches exactly. Both sides are normalised before comparison.
        """
        import dataclasses

        def normalise(value: Any) -> Any:
            # Sequence type must not decide equality: a tuple here and a list after a JSON round
            # trip are the same setting.
            if isinstance(value, (tuple, list)):
                return [normalise(item) for item in value]
            return value

        out: dict[str, dict[str, Any]] = {}
        for field in dataclasses.fields(self):
            if field.default is dataclasses.MISSING:
                continue
            current, default = normalise(getattr(self, field.name)), normalise(field.default)
            if current != default:
                out[field.name] = {"value": current, "default": default}
        return out


@dataclass(frozen=True)
class PreprocessConfig(_Section):
    """Cohort construction and the two population fits.

    `vocab_size`, `tokenizer_min_fraction`, `num_tasks`, `num_bins` and `task_min_fraction` all
    control statistics fitted over subjects, so SPEC section 2.1 puts them on the training split.
    That is enforced in `commands.py`, not here; this only records what was asked for.

    Defaults follow `femr_runner` @ 0890ff2 (`scripts/train.py:98,114-120`) rather than the paper,
    because those are the values a MOTOR pre-training run on MIMIC has actually completed with. The
    paper's grid (`vocabulary_size 65,536`, `num_time_pieces 8 or 16`, `survival_dim 256 or 512`) is
    recorded in `IMPLEMENTATION_REPORT.md` next to the deviation.
    """

    PREFIX = "preprocess"

    # The paper's value. The reference implementation's 12,000 was measured to be *binding* on
    # MIMIC -- its dictionary holds exactly 12,000 entries, so the cap truncated rather than the
    # candidates running out -- and codes outside the vocabulary are dropped entirely by
    # `BatchCreator.add_subject`, not backed off to anything. It was also close to starving the
    # objective: only 8,906 of those 12,000 entries were `code`-type, against `num_tasks=8192`.
    #
    # Raising the cap does not change *which* tasks are selected -- the vocabulary is sorted by
    # informativeness before truncation and tasks are drawn in that order, so the top 8,192 code
    # entries are identical either way. What it changes is coverage. `measure_code_coverage` reports
    # whether this cap still binds on our extract and how many events fall outside the vocabulary.
    #
    # Cost: the embedding bag is `vocab_size * hidden_size`, so 50.3M parameters here against 9.2M
    # at 12,000.
    vocab_size: int = 65536
    # femr's own default is 1/1000, so this is a deviation of 27 orders of magnitude and it was
    # recorded nowhere until `model-07-motor-cp` compared the two ports' pools.
    #
    # What it does: `convert_statistics_to_msgpack` keeps entries whose score is at or below
    # `entropy(min_fraction)`, and `entropy` peaks at w = 0.5 and falls away symmetrically. At
    # 1/1000 the eligible band is roughly w in [0.001, 0.999]; at 1e-30 it is every code present in
    # at least one training subject and absent from at least one. So this admits a far larger
    # candidate pool and leaves the `vocab_size` cap to do the selecting.
    #
    # Why that is defensible here rather than merely different: entropy(w) for very small w is close
    # to zero, so the extra candidates rank at the flattest end of the score and are cut by the cap
    # anyway. The filter and the cap select the same top entries; only the pool size differs, and
    # `vocab_cap_binding` in the artifact records whether the cap actually bound. At a *tight*
    # `vocab_size` the two would still agree, because the cut sits far from the flat end either way.
    #
    # It matters for comparison rather than for behaviour: a pool size reported by one port is not
    # the other's, and reading one across to the other overstates how selective the tighter budget is.
    tokenizer_min_fraction: float = 1e-30
    num_tasks: int = 8192
    num_bins: int = 8
    final_layer_size: int = 512
    task_min_fraction: float = 1e-4
    # `meds_reader_convert`'s worker count and the FEMR `db.map` fan-out. Separate values because the
    # first is a one-off I/O-bound conversion and the second runs inside every fitted stage.
    convert_num_threads: int = 4
    num_threads: int = 4
    ontology: str = "flat"
    # Report what the fitted vocabulary actually covers: the share of event occurrences and of
    # distinct codes that survive tokenization. This is the measurement that says whether
    # `vocab_size` is adequate on a given extract, and it is the question the cap raises rather than
    # answers. Costs one pass over the database. `femr_runner/scripts/code_coverage.py` is the same
    # computation, run there as a standalone diagnostic.
    measure_code_coverage: bool = True


@dataclass(frozen=True)
class PretrainConfig(_Section):
    """MOTOR pre-training: architecture, batching, and the HuggingFace `Trainer` schedule.

    `exact_windowing` is the one non-obvious knob. `MOTORTask.needs_exact()` returns False in
    femr 0.2.4, which makes `map_preliminary_batch_stats` emit exactly one window per subject
    anchored at the end of the timeline; at `max_length=256` that discards most of a long patient's
    history, deterministically, so it never returns in a later epoch. Forcing the exact branch tiles
    the whole timeline instead. `femr_runner` found this the hard way -- see its
    `NOTES_overfitting.md` -- and patches it at import so `meds_reader`'s forked workers inherit it.
    Defaulting it to True carries that fix; setting it False reproduces stock femr behaviour.
    """

    PREFIX = "pretrain"

    # FoMoH's value (reAIM-Lab/ehr_foundation_model_benchmark @ 5fa217c4). femr's own default is 6
    # and the paper's grid is {6, 12}; `femr_runner`'s 8 was carried here until an operator decision
    # on 2026-08-21 aligned it with the benchmark this work will be compared against.
    n_layers: int = 11
    hidden_size: int = 768
    n_heads: int = 12
    intermediate_size: int = 1536
    # The paper's value: "attention is limited to 512 token context windows, to enable the use of
    # sequence lengths up to 16,384 events and avoid quadratic complexity". Note this is *not* the
    # context cap -- the even-numbered layers are `torch_hawk` recurrences that receive no attention
    # bias and see the whole segment. It is what keeps attention linear in sequence length so an
    # 8,192-event window is affordable at all.
    attention_width: int = 512
    hidden_act: str = "swiglu"
    use_normed_ages: bool = True
    use_bias: bool = False
    is_hierarchical: bool = True

    # FEMR derives the context length as `tokens_per_batch // min_subjects_per_batch`, so the window
    # is set by this pair rather than by a `max_length` setting: 16384 // 2 = **8192 events**.
    #
    # The token budget is deliberately unchanged from the configuration a MOTOR pre-training run on
    # MIMIC has actually completed with (`femr_runner` @ 0890ff2 used the same 16384 with
    # min_subjects_per_batch=64, giving 256). Holding `tokens_per_batch` fixed and lowering the
    # divisor trades many short windows for few long ones at the same memory footprint, which is the
    # cheapest way to reach a long context from a known-good starting point.
    #
    # `supervised` and `predict` must divide to the same 8192; `femr_backend.check_window_parity`
    # enforces it, because half of FEMR's layers are recurrences with no attention-width cap and
    # would otherwise run over far more events at scoring time than pre-training ever fitted.
    tokens_per_batch: int = 16384
    min_subjects_per_batch: int = 2
    exact_windowing: bool = True
    # Reset the recurrent layers at every packed-window boundary, matching the attention mask.
    # Upstream segments them per *subject* instead, so two windows of one subject adjacent in a batch
    # leak recurrent state across the boundary -- and since windows are shuffled before packing, the
    # leak can run backwards in time. See `femr_backend._patch_window_segmentation`.
    #
    # Setting this False reproduces the reference implementations' behaviour exactly, which is the
    # only reason it is a knob at all. It is recorded in the pre-trained artifact and the downstream
    # commands take it from there, never from their own configuration: pre-training and scoring
    # disagreeing about segmentation is precisely the class of error this fixes.
    segment_by_window: bool = True
    # How far consecutive pre-training windows advance, as a fraction of the window length.
    #
    # 1.0 tiles: each window starts where the last ended, costing O(subject length) tokens. Upstream
    # instead advances by a single position, giving every label a full window of history at
    # O(length x max_length) -- measured at 109x redundancy for a subject of 8,300 positions at this
    # window, and 6,850x at 50,000 positions. See `femr_backend.tiled_batch_stats`.
    #
    # The cost of tiling is that a label near the start of its window sees less history. A fraction
    # below 1.0 overlaps consecutive windows to buy that back at proportional cost; 0 restores
    # upstream's sliding behaviour exactly.
    #
    # This applies to *pre-training's* batching only. MOTOR makes every tokenized position a label,
    # which is what turns upstream's end-anchoring quadratic; the scoring path has a handful of
    # labels per subject and wants end-anchoring, so it keeps upstream's behaviour regardless of
    # this setting. `femr_backend.window_tiling` is scoped accordingly.
    window_stride_fraction: float = 1.0

    epochs: float = 2.0
    max_steps: int = -1
    # FoMoH's optimizer block. It is the only reference that runs at *this* batch shape -- about two
    # sequences per optimizer step (`min_subjects_per_batch=2`, `per_device_train_batch_size=1`,
    # accumulation 1). Note the shape is what matches, not the context: FoMoH pre-trains at 4,096
    # events (`prepare_motor.py` defaults to `tokens_per_batch=8192`), so it puts two 4,096-token
    # sequences in a step where this puts two 8,192-token ones. Its settings read as chosen for that
    # regime -- roughly two sequences per gradient, whatever their length: a learning
    # rate ten times below `femr_runner`'s 1e-4, a lower `adam_beta2` so the second moment adapts
    # faster under noisier gradients, and a warmup where `femr_runner` had none.
    #
    # `femr_runner`'s 1e-4 was tuned at 64 sequences per optimizer step. Pairing it with this batch
    # shape would be a combination neither reference ran.
    learning_rate: float = 1e-5
    adam_beta2: float = 0.95
    warmup_steps: int = 500
    # Sequences per optimizer step fell 32x when the context went from 256 to 8192 events: the token
    # budget per batch is unchanged, so a batch now holds ~2 windows where it held ~64. Total
    # supervision per epoch is roughly preserved -- exact windowing tiles the whole timeline either
    # way, so a longer window carries proportionally more labels -- but the *gradient* is now
    # averaged over far fewer segments. This is the knob that buys the effective batch size back
    # without raising peak memory; 1 leaves behaviour exactly as it was.
    gradient_accumulation_steps: int = 1
    weight_decay: float = 0.1
    eval_steps: int = 5000
    save_steps: int = 5000
    logging_steps: int = 100
    early_stopping_patience: int = 3
    seed: int = 0
    # Parallelism for *batch construction* only. More is better here: `convert_dataset` derives its
    # generation parallelism as `(num_proc + 3) // 4`, so 4 runs a single process and raising it to
    # 16 measured a ~6x speedup on the MIMIC-IV demo.
    num_proc: int = 4
    # Parallelism for the *training* dataloader, deliberately a separate knob from `num_proc`.
    #
    # The two control unrelated things and used to share one value, so raising `num_proc` to speed up
    # batch construction also multiplied the number of densified batches held in memory during
    # training: `MOTORTask.cleanup` expands the sparse CSR at collate time into
    # `(num_bins, positions, num_tasks)`, each worker holds its own, and PyTorch prefetches two per
    # worker.
    #
    # Honest sizing, because an earlier version of this comment attributed a measurement to this knob
    # that it does not explain. **Measured** at the full architecture on the 100-patient demo: the
    # densified tensors are `log_time` 0.19 GB + `is_event` 0.10 GB per batch at 2,301 label
    # positions and 5,175 fitted tasks -- so workers cost ~0.3 GB each there, and cutting 16 -> 2 did
    # **not** move peak RSS (97.4 GB -> 103.4 GB, i.e. noise). On CPU the peak is dominated by
    # something else entirely: `femr.models.xformers.memory_efficient_attention_wrapper` falls back to
    # reference attention for `device.type == "cpu"`, materialising a full `tokens x tokens` matrix
    # per attention layer (~12.9 GB at 16,384 tokens x 12 heads, fp32), which autograd then retains.
    #
    # This knob therefore matters on **GPU**, where attention is memory-efficient and the collate
    # tensors are the host-RAM term that scales -- at the paper's `num_tasks=8192` they are ~3.2 GB
    # per batch, so 16 workers would pin ~100 GB of host RAM to no purpose. 2 is enough to hide read
    # latency, since the batches are memory-mapped Arrow and a worker's real work is the densification.
    dataloader_workers: int = 2
    device: str = "auto"
    precision: str = "auto"

    # Publish an externally trained MOTOR checkpoint as this artifact instead of training one. The
    # checkpoint must carry the cohort record of the run that produced it; `Pretrain._adopt` refuses
    # otherwise, because a MOTOR checkpoint is only meaningful with the tokenizer and task prefit it
    # was trained against, and those encode a split assignment and an ETL.
    adopt: str = ""
    adopt_provenance: str = ""


@dataclass(frozen=True)
class InferConfig(_Section):
    """Encode the task, then read MOTOR's pre-training head at every requested key.

    Batching must divide to the same window as pre-training (8192 by default); see PretrainConfig.
    `unmatched` and `allow_end_rooted` are aces-to-motor's encode options, passed through unchanged.
    `marginal_grid_points` sizes the log-spaced time grid on which the vocabulary-mean CDF is shipped
    when a query needs it (a predicate the task head cannot express).
    """

    PREFIX = "infer"

    tokens_per_batch: int = 16384
    min_subjects_per_batch: int = 2
    num_proc: int = 4
    device: str = "auto"
    unmatched: str = "marginal"
    allow_end_rooted: bool = True
    marginal_grid_points: int = 64


@dataclass(frozen=True)
class PredictConfig(_Section):
    """Decode. These are aces-to-motor's `DecodeOptions`, passed through unchanged."""

    PREFIX = "predict"

    threshold: float = 0.5
    n_quantiles: int = 128
    n_mc_samples: int = 512
    seed: int = 0


SECTIONS = {
    PreprocessConfig.PREFIX: PreprocessConfig,
    PretrainConfig.PREFIX: PretrainConfig,
    InferConfig.PREFIX: InferConfig,
    PredictConfig.PREFIX: PredictConfig,
}


def unknown_arguments(arguments: Mapping[str, Any], sections: tuple[str, ...]) -> list[str]:
    """Argument names this command does not recognise.

    A key namespaced for *another* command is reported too. `pretrain.lr=…` passed to
    `supervised_train` is a real mistake -- the caller believes they changed a learning rate -- and
    accepting it silently is how a run gets attributed to the wrong configuration.
    """
    allowed = set(STANDARD_ARGUMENTS)
    for prefix in sections:
        allowed.update(f"{prefix}.{field.name}" for field in fields(SECTIONS[prefix]))
    return sorted(key for key in arguments if key not in allowed)


def config_digest(payload: Mapping[str, Any]) -> str:
    """A stable digest of the resolved settings, for `command.config_digest`."""
    text = json.dumps(payload, sort_keys=True, default=str, separators=(",", ":"))
    return f"sha256:{hashlib.sha256(text.encode()).hexdigest()}"
