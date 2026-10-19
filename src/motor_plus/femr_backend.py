"""Everything that touches FEMR or `meds_reader`, in one module.

The port ends and upstream begins here. Nothing in this file reimplements tokenization, the MOTOR
task fit, batching, the transformer, or the piecewise-exponential loss -- those are femr 0.2.4's,
called through its own interfaces. What this module *does* own is the operational fixes the working
prior art (`gkondas/femr_runner` @ 0890ff2) discovered on real MIMIC data, each of which is silent
when wrong, and the label-to-row alignment the contract needs and FEMR does not provide.

Pinned upstream: `som-shahlab/femr` @ `a67aad87c44c4ec9581c65d079287b27ceb391fc`, which is six commits
past the `0.2.4` release. Not the published `femr==0.2.4`: two of those commits fix defects this port
would otherwise hit. `docs/FULL_RUN.md` records the measured diff.

Import order matters in this file and is not stylistic; see `prepare_process`.
"""

from __future__ import annotations

import contextlib
import functools
import multiprocessing
import os
import pickle
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

UPSTREAM_REPOSITORY = "https://github.com/som-shahlab/femr"
UPSTREAM_REVISION = "a67aad87c44c4ec9581c65d079287b27ceb391fc"
UPSTREAM_VERSION = "0.2.5.dev6+ga67aad87c"  # setuptools-scm's name for the pinned revision
REFERENCE_REPOSITORY = "https://github.com/gkondas/femr_runner"
REFERENCE_REVISION = "0890ff27c32f180d514c4ff04712f1b65471d2d0"

DICTIONARY_FILE = "dictionary.msgpack"
MOTOR_TASK_FILE = "motor_task.pkl"
ONTOLOGY_FILE = "ontology_flat.pkl"
DATABASE_SUBDIR = "db"


class BackendUnavailable(RuntimeError):
    """The FEMR stack is not importable here, with a message that says which part and why."""


_PREPARED = False
_APPLIED: dict[str, bool] | None = None


def _missing() -> list[str]:
    import importlib.util

    return [name for name in ("meds_reader", "torch_hawk", "xformers", "femr") if importlib.util.find_spec(name) is None]


def require_backend() -> None:
    """Fail early and legibly when the FEMR stack is absent.

    Worth its own error type because the failure is environmental, not a defect in this repository:
    `meds_reader`, `torch_hawk` and `xformers` publish no `linux_aarch64` wheels, and `meds_reader`'s
    documentation lists only Linux x86_64, macOS x86_64 and macOS ARM as supported platforms. The
    end-to-end tests turn this into an explicit, named skip rather than a stack trace that reads like
    a defect in the model.
    """
    missing = _missing()
    if missing:
        raise BackendUnavailable(
            "the FEMR stack is not importable here: missing " + ", ".join(missing) + ". "
            "MOTOR runs on FEMR, which requires meds_reader, torch_hawk and xformers; none of the "
            "three publishes a linux_aarch64 wheel, so an arm64 host needs them built from source. "
            "See docs/FULL_RUN.md for the recorded build recipe."
        )


def upstream_identity() -> dict[str, Any]:
    """What actually ran, recorded in every manifest this port writes."""
    from importlib.metadata import PackageNotFoundError, version

    installed = {}
    for name in ("femr", "meds_reader", "torch", "transformers", "xformers", "torch_hawk"):
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return {
        "repository": UPSTREAM_REPOSITORY,
        "revision": UPSTREAM_REVISION,
        "pinned_version": UPSTREAM_VERSION,
        "reference_implementation": {"repository": REFERENCE_REPOSITORY, "revision": REFERENCE_REVISION},
        "installed_versions": installed,
    }


def window_segment_ids(subject_lengths, *, device, dtype):
    """Segment ids that increment at every packed-window boundary.

    This is the segmentation the attention mask already uses --
    `BlockDiagonalMask.from_seqlens(batch["subject_lengths"])`, one entry per window -- expressed for
    the recurrent layers, which upstream derives from `subject_ids` instead. See
    `_patch_window_segmentation` for why the two disagree.

    `subject_lengths` reaches the model as a numpy array (`cleanup_batch` converts it), so it is
    normalised here rather than assumed to be a tensor.
    """
    import numpy as np
    import torch

    lengths = torch.as_tensor(np.asarray(subject_lengths).reshape(-1), dtype=torch.long, device=device)
    return torch.repeat_interleave(torch.arange(lengths.numel(), device=device), lengths).to(dtype)


def tiled_batch_stats(subjects, *, processor, max_length, stride):
    """`map_preliminary_batch_stats` with the exact branch tiling instead of sliding.

    Upstream's exact branch emits, for every label past `max_length`, its own full-length window:
    `current_start = label_index - max_length + 1` anchors the window to *end* at that label, so the
    next label sits exactly `max_length` from the new start and re-triggers immediately. Windows
    therefore advance by one position, not by a window.

    That gives every label the maximum possible history, at a cost of O(labels x max_length) tokens
    per subject. Measured: a subject with 8,300 tokenized positions at `max_length=8192` produces 110
    windows and 901,119 token-slots -- **109x** the subject's own length -- and the MEDS-DEV MIMIC-IV
    demo measured 108x, 86.7M token-slots for ~800k events, 11 GB of batch cache. It does not merely
    scale badly, it scales quadratically in the wrong regime: 50,000 positions at the same
    `max_length` gives 41,810 windows and 342M token-slots for **one subject**.

    `femr_runner`'s `NOTES_overfitting.md` states the exact branch "tiles the whole timeline into
    256-event windows". It does not; that is the behaviour this function provides, and it is what the
    fix was understood to be doing.

    The trade this makes explicit: tiling costs O(subject length) instead of O(length x max_length),
    and a label near the start of its window sees correspondingly less history rather than always a
    full window. `stride` controls that -- a smaller stride overlaps consecutive windows so every
    label is covered with more context, at proportional cost.

    **A tiling stride is `max_length - 1`, not `max_length`.** `BatchCreator.add_subject` overwrites
    the first slot of every window with the subject's birth event ("Add back the birth event",
    `processor.py:263-265`) and, for the hierarchical tokenizer, reads tokens from `offset + 1`
    onward. So a window at offset k > 0 encodes birth plus positions `[k+1, k+length)` -- position k
    itself is never encoded. Upstream's one-position slide hid this, because the dropped position was
    always covered by an adjacent overlapping window; a non-overlapping tiling does not hide it, and
    at stride `max_length` exactly one label is lost per tile boundary. Verified against the real
    `BatchCreator` rather than reasoned about: see `test_tiling_drops_no_position`.
    """
    import numpy as np

    lengths = []
    for subject in subjects:
        data = processor.convert_subject(subject, actually_add=False)
        label_indices = data["transformer"]["label_indices"]
        if label_indices.shape[0] == 0:
            continue

        if not data["needs_exact"]:
            # Upstream's non-exact branch, unchanged: one end-anchored window per subject.
            last_index = label_indices[-1]
            length = min(max_length, last_index + 1)
            start_index = last_index + 1 - length
            num_tasks = len([value for value in label_indices if value >= start_index])
            desired = min(num_tasks, processor.creator.task.get_sampled_labels(length))
            lengths.append((subject.subject_id, start_index, length, (desired / num_tasks) * 1e6))
            continue

        total = len(data["transformer"]["ages"])
        last_label = int(label_indices[-1])
        start = 0
        while True:
            window = min(max_length, total - start)
            if window <= 0:
                break
            lengths.append((subject.subject_id, start, window, 1e6))
            # `start + window` is the exclusive frontier in both cases: a window at offset 0 encodes
            # [0, window), and one at offset k > 0 encodes [k+1, k+window) with slot 0 spent on the
            # birth event. Stop once the frontier is past the last label or the end of the timeline.
            if start + window >= total or start + window > last_label:
                break
            start += stride

    if lengths:
        return np.array(lengths, dtype=np.int64)
    return np.zeros(shape=(0, 4), dtype=np.int64)


def _tiled_batch_stats_entry(subjects, *, processor, max_length, stride_fraction):
    """Module-level so it survives `pickle`; see `window_tiling`.

    A full tiling advances by `max_length - 1`, not `max_length`: every window past the first spends
    its first slot on the re-inserted birth event, so it encodes one fewer real position than its
    length suggests. See `tiled_batch_stats`.
    """
    stride = max(1, int(round((max_length - 1) * stride_fraction)))
    return tiled_batch_stats(subjects, processor=processor, max_length=max_length, stride=stride)


@contextlib.contextmanager
def window_tiling(stride_fraction: float):
    """Tile exact windows for the duration of one `convert_dataset` call.

    **Scoped deliberately, not applied process-wide.** Two different tasks take femr's exact branch
    and they want opposite things from it:

    * `MOTORTask` (forced exact here) makes *every tokenized position* a label. The intent is to
      cover the whole timeline with supervision, so tiling is right and sliding is quadratic.
    * `LabeledSubjectTask` -- the scoring path, `needs_exact()` True upstream (`tasks.py:79`) -- has
      a handful of labels per subject. The intent is that each label sees as much history as the
      window allows, which is exactly what upstream's end-anchoring gives, at negligible cost.

    A process-wide patch tiles both. That was measured: the labeled path's `supervised_train` went
    from 62.6 s to 102.2 s and its peak PSS from 11.61 GB to 19.26 GB, because tiling a whole
    timeline emits far more windows than one per label -- and, worse than the cost, a label landing
    near the start of its tile would see almost no history. So the tiling lives at the pre-training
    call site and nowhere else.

    The replacement must be picklable *by reference*. `convert_dataset` wraps it in a
    `functools.partial` and hands it to `db.map`, and `meds_reader` ships map functions to its
    workers with `pickle.dumps` (`meds_reader/__init__.py:301`). A closure over `stride_fraction`
    pickles as `Can't get local object` -- and only when a real database with more than one thread
    runs, which is to say in the MIMIC demo and never in a unit test. So the stride travels as a
    bound keyword of a partial over a module-level function, which also means it survives a `spawn`
    context rather than depending on `fork` inheriting a module global.

    `convert_dataset` evaluates the statistics eagerly at its top (`tuple(db.map(...))`) and uses the
    resulting array for the rest of the call, so restoring on exit cannot truncate a lazy pass.
    """
    import femr.models.processor

    if stride_fraction <= 0:
        # 0 means "leave upstream alone", which is the documented escape hatch.
        yield
        return

    original = femr.models.processor.map_preliminary_batch_stats
    femr.models.processor.map_preliminary_batch_stats = functools.partial(
        _tiled_batch_stats_entry, stride_fraction=stride_fraction
    )
    try:
        yield
    finally:
        femr.models.processor.map_preliminary_batch_stats = original


_ORIGINAL_TRANSFORMER_FORWARD = None


def _patch_window_segmentation() -> None:
    """Make the recurrent layers reset at packed-window boundaries, as attention already does.

    FEMR packs several windows into one batch with no padding. Two mechanisms are meant to stop them
    contaminating each other, and they disagree:

    * attention is masked per **window** -- `BlockDiagonalMask.from_seqlens(subject_lengths)`, one
      entry per window, so it never crosses a boundary;
    * the `torch_hawk` recurrences are segmented per **subject** -- `FEMRModel.forward` derives its
      segment ids from `subject_ids` changing, and `subject_ids` repeats across every window
      belonging to one subject.

    So when two windows of the same subject land adjacent in a batch, the recurrence runs straight
    through the boundary. `convert_dataset` shuffles windows before packing, so the pair need not be
    in temporal order: the state can flow *backwards* in time. Measured on a short-window fixture,
    8 of 244 window boundaries failed to reset.

    That makes the effective context data-dependent and irreproducible, which is exactly what a
    window cap exists to prevent. The patch replaces the segment ids at the one place every path
    goes through -- `FEMRTransformer.forward` -- so pre-training, this repository's own scoring path
    and femr's `compute_features` all agree. It reads `subject_lengths` out of the batch it is
    already given and delegates; no upstream logic is copied.

    Both consumers compare segment ids only locally -- `RGLRU` uses `s[1:] != s[:-1]`, and the conv1d
    kernel compares within its 4-wide ring buffer -- so the `uint8` dtype upstream casts to is not a
    limitation: adjacent counters differ by at most 3, never 0 mod 256.

    Like the other two process-wide fixes, this must be applied before forked workers exist.
    """
    global _ORIGINAL_TRANSFORMER_FORWARD
    import femr.models.transformer

    if _ORIGINAL_TRANSFORMER_FORWARD is not None:
        return
    _ORIGINAL_TRANSFORMER_FORWARD = femr.models.transformer.FEMRTransformer.forward

    def forward(self, batch, s):
        return _ORIGINAL_TRANSFORMER_FORWARD(
            self, batch, window_segment_ids(batch["subject_lengths"], device=s.device, dtype=s.dtype)
        )

    femr.models.transformer.FEMRTransformer.forward = forward


def prepare_process(*, exact_windowing: bool, segment_by_window: bool = True) -> None:
    """Apply the two process-wide fixes. Must run before any `SubjectDatabase` is constructed.

    **spawn -> fork.** `meds_reader` binds `mp = multiprocessing.get_context("spawn")` at module
    level. On the cluster the prior art runs on, the spawn pool's `SimpleQueue` semaphore fails to
    rebuild in the child (`SemLock._rebuild` raising `FileNotFoundError`), so its worker pool dies on
    creation. A fork context inherits the semaphore file descriptor instead of re-opening it. The fix
    is a monkeypatch because `meds_reader` exposes no setting; if `meds_reader.mp` ever moves, the
    fallback is `num_threads=1`, which skips the pool entirely.

    **Exact windowing.** `MOTORTask.needs_exact()` returns False, which sends
    `map_preliminary_batch_stats` down the branch that emits exactly one window per subject anchored
    at the end of the timeline. At `max_length = tokens_per_batch // min_subjects_per_batch = 256`
    that keeps roughly the last 256 events of each subject and discards the rest -- deterministically,
    so the discarded history never reappears in a later epoch. Forcing the exact branch tiles the
    whole timeline into windows instead. The prior art measured the consequence: at `max_length=8192`
    about 82% of a 10,000-event subject is retained, at 256 about 2.6%.

    This has to happen at *this* point in the process, before `SubjectDatabase.__init__`, because
    that constructor forks the worker pool and `convert_dataset` evaluates `needs_exact` inside
    `db.map()` in those children. A patch applied afterwards is invisible to them, and the symptom is
    not an error -- it is a quietly worse model.
    """
    global _PREPARED, _APPLIED
    import meds_reader

    # These patches only ever *install*. `MOTORTask.needs_exact` is rebound and never restored, and
    # `_patch_window_segmentation` replaces `FEMRTransformer.forward` permanently -- so once a run has
    # enabled either, a later call in the same process asking for the opposite cannot get it. All
    # four commands run in one process (`run_profile` and the MEDS-DEV harness both do), so that is a
    # reachable request, and silently granting the wrong behaviour is precisely the failure mode this
    # module exists to prevent elsewhere. Refuse instead: an operator who set the documented escape
    # hatch and got no error would otherwise believe a knob worked that did nothing.
    requested = {"exact_windowing": exact_windowing, "segment_by_window": segment_by_window}
    if _APPLIED is not None and _APPLIED != requested:
        disagree = {key for key, value in requested.items() if _APPLIED[key] != value}
        raise RuntimeError(
            f"prepare_process was already applied in this process with {_APPLIED}, and cannot be "
            f"re-applied with {requested}: {sorted(disagree)} would silently keep the earlier value. "
            "These patches install permanently. Run the differing configuration in a fresh process."
        )

    meds_reader.mp = multiprocessing.get_context("fork")

    import femr.models.tasks

    if exact_windowing:
        femr.models.tasks.MOTORTask.needs_exact = lambda self: True
    if segment_by_window:
        _patch_window_segmentation()
    _APPLIED = requested
    _PREPARED = True


def open_database(path: Path | str, *, num_threads: int = 1):
    """Open a `meds_reader` database, refusing to do so before `prepare_process`.

    The guard exists because forgetting `prepare_process` produces no error at all: the forked
    workers simply inherit an unpatched `needs_exact`, and the run trains on a fraction of each
    timeline. Turning a silent scientific defect into a loud one is worth the extra global.
    """
    if not _PREPARED:
        raise RuntimeError(
            "prepare_process() must run before any meds_reader.SubjectDatabase is constructed; "
            "the database forks its worker pool and the children inherit whatever is patched by then"
        )
    import meds_reader

    return meds_reader.SubjectDatabase(str(path), num_threads=max(1, num_threads))


def convert_meds_to_reader(meds_dir: Path | str, destination: Path | str, *, num_threads: int, log_file: Path) -> None:
    """Run `meds_reader_convert`, the columnar conversion MOTOR's whole data path depends on.

    FEMR reads `meds_reader`'s columnar database, not MEDS parquet, so this conversion is a required
    step rather than an optimisation. It lives inside `preprocess_data` because it is a label-free,
    task-independent reformatting of `external_meds_dir` -- exactly the "implementation-defined
    patients/data artifact" SPEC section 3 describes -- and because leaving it outside the DAG, as the
    reference implementation's standalone sbatch script does, would put a step of the pipeline outside
    the manifest system entirely.
    """
    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    command = [
        _console_script("meds_reader_convert"),
        str(Path(meds_dir).resolve()),
        str(Path(destination).resolve()),
        "--num_threads",
        str(max(1, num_threads)),
    ]
    with log_file.open("w") as handle:
        handle.write(f"$ {' '.join(command)}\n")
        handle.flush()
        result = subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = "\n".join(log_file.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(f"meds_reader_convert failed ({result.returncode}).\n--- log tail ---\n{tail}")


def _console_script(name: str) -> str:
    """Locate a console script installed alongside the running interpreter.

    `PATH` is not a reliable way to find it. A model command invoked as `.venv/bin/meds-model` does
    not put `.venv/bin` on `PATH`, and MEDS-DEV runs its models from a venv it created itself, so a
    bare name resolves either to nothing or -- worse -- to a different environment's copy, which
    would convert the dataset with a different `meds_reader` version than the one about to read it.
    The interpreter's own `bin` directory is the environment that will read the result.
    """
    import shutil
    import sys

    candidate = Path(sys.executable).parent / name
    if candidate.is_file() and os.access(candidate, os.X_OK):
        return str(candidate)
    found = shutil.which(name)
    if found:
        return found
    raise BackendUnavailable(
        f"{name} is not installed next to {sys.executable} nor on PATH; it ships with meds_reader, "
        "which MOTOR's data path requires"
    )


def build_flat_ontology(destination: Path | str):
    """A FEMR ontology with no hierarchy, written fresh rather than copied from anywhere.

    `femr.ontology.Ontology.__init__` downloads and parses an Athena OMOP vocabulary release. MIMIC
    MEDS codes are not OMOP concept ids, so that hierarchy would not attach to them anyway, and the
    prior art bypasses it with an empty ontology built by `scripts/flat_ont.py`. The consequence is
    concrete and belongs in the report rather than in a comment alone: `get_all_parents(code)`
    returns `{code}`, so the tokenizer is flat and `SurvivalCalculator` rolls no event up to an
    ancestor. The paper's MOTOR uses the real OMOP hierarchy; this is a deviation, not a shortcut,
    and it is the same deviation the working MIMIC prior art makes.
    """
    import collections

    import femr.ontology

    ontology = femr.ontology.Ontology.__new__(femr.ontology.Ontology)
    ontology.description_map = {}
    ontology.parents_map = collections.defaultdict(set)
    ontology.children_map = collections.defaultdict(set)
    ontology.all_parents_map = {}
    ontology.all_children_map = {}
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(ontology, handle)
    return ontology


def load_ontology(path: Path | str):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def train_tokenizer(train_db, ontology, *, vocab_size: int, min_fraction: float, destination: Path):
    """`HierarchicalTokenizer.train` over the training split only.

    `train_db` must already be `db.filter(train_ids)`. The vocabulary, its numeric quantile bins and
    the age normalization statistics are all population statistics, so SPEC section 2.1 puts them on
    the training split; passing the full database here would be transductive leakage that no
    label-leakage check would catch.
    """
    import femr.models.tokenizer

    tokenizer = femr.models.tokenizer.HierarchicalTokenizer.train(
        train_db, vocab_size=vocab_size, ontology=ontology, min_fraction=min_fraction
    )
    destination.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(str(destination))
    return tokenizer


def load_tokenizer(directory: Path | str, ontology):
    import femr.models.tokenizer

    return femr.models.tokenizer.HierarchicalTokenizer.from_pretrained(str(directory), ontology=ontology)


def fit_motor_task(
    train_db,
    tokenizer,
    *,
    num_tasks: int,
    num_bins: int,
    final_layer_size: int,
    min_fraction: float,
    destination: Path,
):
    """`MOTORTask.fit_pretraining_task_info` over the training split only.

    This is the expensive prefit: a `db.map` that walks every subject's timeline building survival
    statistics for each candidate code. Its outputs -- the per-task event rates and the time-bin
    quantiles -- are population statistics, so the same section 2.1 argument applies as for the
    tokenizer.

    `min_fraction` only filters codes whose fitted rate is positive. Valued events (labs, infusions)
    are excluded as survival targets further upstream, in `SurvivalCalculator`, which skips any event
    carrying a `numeric_value` or `text_value`; lowering `min_fraction` therefore does not add
    lab-value heads, it only admits rarer unvalued codes.
    """
    import femr.models.tasks

    try:
        task = femr.models.tasks.MOTORTask.fit_pretraining_task_info(
            train_db,
            tokenizer,
            num_tasks=num_tasks,
            num_bins=num_bins,
            final_layer_size=final_layer_size,
            min_fraction=min_fraction,
        )
    except IndexError as error:
        # `fit_pretraining_task_info` ends with
        # `np.percentile(length_samples.samples, ...)`, which raises a bare
        # `IndexError: index -1 is out of bounds for axis 0 with size 0` when the reservoir collected
        # no uncensored observation at all. Nothing in that message says what went wrong or what to
        # change, and the cause is never obvious: it is a property of the cohort's event density and
        # the vocabulary size interacting, not a bad argument.
        raise ValueError(
            "the MOTOR task prefit collected no uncensored observations, so its time bins cannot be "
            "computed (femr raised: " + repr(error) + ").\n\n"
            "A timepoint contributes an observation only if it survives every one of these filters, "
            "all of them upstream:\n"
            "  * `_prefit_motor_map` skips an event whose date equals the *next* event's date. Dense "
            "cohorts lose almost everything here -- on the MEDS-DEV MIMIC-IV demo, 99.6% of events "
            "share a day with the next one.\n"
            "  * `SurvivalCalculator` excludes any event carrying a `numeric_value` or `text_value` "
            "from being a survival target -- 86.7% of events on that same demo.\n"
            "  * the target code must be in the tokenizer's vocabulary, and tasks are drawn only from "
            f"its `code`-type entries. This run fitted a vocabulary of {tokenizer.vocab_size} and "
            f"asked for {num_tasks} tasks.\n\n"
            "Raising `preprocess.vocab_size` is usually the fix, because it admits more code-type "
            "entries for the whitelist. A cohort that is genuinely too small or too dense for a "
            "time-to-event objective cannot be fixed by configuration."
        ) from error
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as handle:
        pickle.dump(task, handle)
    return task


def load_motor_task(path: Path | str):
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def _coverage_map(subjects, *, covered):
    """Per-shard event counts, split by whether the code survives tokenization.

    Module-level so it stays picklable for `db.map`. `femr_runner/scripts/code_coverage.py` performs
    the same computation as a standalone diagnostic; it is folded into `preprocess_data` here so the
    number lands in the artifact that the vocabulary belongs to.
    """
    import collections

    occurrences = covered_occurrences = 0
    types: collections.Counter = collections.Counter()
    covered_types: collections.Counter = collections.Counter()
    for subject in subjects:
        for event in subject.events:
            code = event.code
            occurrences += 1
            types[code] += 1
            if code in covered:
                covered_occurrences += 1
                covered_types[code] += 1
    return occurrences, covered_occurrences, types, covered_types


def _coverage_reduce(first, second):
    import collections

    a_occ, a_cov, a_types, a_ctypes = first
    b_occ, b_cov, b_types, b_ctypes = second
    merged: collections.Counter = collections.Counter(a_types)
    merged.update(b_types)
    merged_covered: collections.Counter = collections.Counter(a_ctypes)
    merged_covered.update(b_ctypes)
    return a_occ + b_occ, a_cov + b_cov, merged, merged_covered


def measure_code_coverage(db, tokenizer) -> dict[str, Any]:
    """What share of the cohort's events the fitted vocabulary can actually represent.

    This is the measurement that informs `vocab_size`. Read it precisely: it counts events whose
    **code** is in the vocabulary, which is the same quantity `femr_runner/scripts/code_coverage.py`
    reports. It is *not* the fraction of events that reach the transformer.
    `BatchCreator.add_subject` drops an event only when `get_feature_codes` returns nothing at all,
    and that function also consults the numeric and text property tables -- so an event whose code is
    out of vocabulary but which carries a `numeric_value` still contributes its value bin, losing
    only which measurement it was. Uncovered therefore means "coarsened or dropped", and the split
    between those two depends on the event's properties.

    With a flat ontology `get_all_parents(code) == {code}`, so coverage is plain vocabulary
    membership; with a real ontology a code would also count as covered when an ancestor is in the
    vocabulary.

    Run over the whole database rather than the training split: the question is what the model can
    represent at scoring time, not what it was fitted on.
    """
    import functools

    covered = set(tokenizer.code_lookup)
    occurrences, covered_occurrences, types, covered_types = functools.reduce(
        _coverage_reduce, db.map(functools.partial(_coverage_map, covered=covered))
    )
    distinct = len(types)
    distinct_covered = len(covered_types)
    return {
        "event_occurrences": int(occurrences),
        "event_occurrences_covered": int(covered_occurrences),
        "occurrence_coverage": (covered_occurrences / occurrences) if occurrences else None,
        "distinct_codes": int(distinct),
        "distinct_codes_covered": int(distinct_covered),
        "type_coverage": (distinct_covered / distinct) if distinct else None,
        "uncovered_codes_by_frequency": [
            code for code, _ in sorted(
                ((c, n) for c, n in types.items() if c not in covered_types), key=lambda kv: -kv[1]
            )[:25]
        ],
    }


def max_length(tokens_per_batch: int, min_subjects_per_batch: int) -> int:
    """FEMR's window length, which is a derived quantity and not a setting.

    `FEMRBatchProcessor.convert_dataset` computes `max_length = tokens_per_batch //
    min_subjects_per_batch`. Recording it explicitly is what makes the training/scoring parity
    invariant checkable: raising `tokens_per_batch` for throughput without raising
    `min_subjects_per_batch` silently widens the context window at scoring time, and half of FEMR's
    layers are recurrent blocks that take no attention-width cap, so their state would then evolve
    over far more events than it was ever fitted on.
    """
    if min_subjects_per_batch < 1 or tokens_per_batch < min_subjects_per_batch:
        raise ValueError(f"invalid batching: {tokens_per_batch} tokens over >= {min_subjects_per_batch} subjects")
    return tokens_per_batch // min_subjects_per_batch


def check_window_parity(*, scoring: int, training: int) -> None:
    if scoring != training:
        raise ValueError(
            f"window length {scoring} does not match the {training} this model was trained with; "
            "raise min_subjects_per_batch by the same factor as tokens_per_batch to restore parity"
        )


# ---------------------------------------------------------------------------------------------
# Batching and label alignment
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ScoredPositions:
    """Every position FEMR will produce a representation for, before any model runs.

    `batch_ordinal` and `position_ordinal` locate a position inside the materialised batch dataset;
    `subject_id` and `feature_time` say what it represents. Collecting this from batch *metadata*
    rather than from model output is what lets one alignment routine serve both training and
    prediction: the assignment of label rows to positions is a property of the data, so it is
    computed once, deterministically, before a single forward pass.
    """

    batch_ordinal: Any
    position_ordinal: Any
    subject_id: Any
    feature_time: Any
    # Events preceding this position **inside its own window**, which is the context the model
    # actually sees for it. A label covered by two windows has two entries differing only here.
    history: Any


def build_label_batches(db, tokenizer, labels_frame, *, tokens_per_batch: int, min_subjects_per_batch: int, num_proc: int):
    """Materialise batches that place a scored position at each label's prediction time.

    `LabeledSubjectTask.needs_exact()` is already True (`tasks.py:79`), so the exact branch emits one
    window *ending* at each label and every label is covered with as much history as the window
    allows. That end-anchoring is right here and is deliberately left alone: `window_tiling` is
    scoped to pre-training, where every position is a label and end-anchoring is quadratic. The task
    is built from the unique `(subject_id, prediction_time)` keys with a placeholder
    `boolean_value`: FEMR
    uses the label only to decide *where* to emit a representation, never as a target, and passing
    the real labels in here would put ground truth into the batching path for no benefit.

    Subjects absent from the database are dropped before `db.filter`, because `filter` does not check
    membership and an unknown id surfaces much later as a `KeyError` inside a worker. The dropped
    subjects still receive predictions -- `commands.Predict` covers them through its declared
    fallback -- so this is not a silent index change.
    """
    import femr.models.processor
    import femr.models.tasks

    keys = labels_frame.select("subject_id", "prediction_time").unique().sort("subject_id", "prediction_time")
    label_subjects = set(int(value) for value in keys["subject_id"].to_list())
    present = label_subjects & set(db)
    dropped = sorted(label_subjects - present)

    labels = [
        {"subject_id": int(subject_id), "prediction_time": prediction_time, "boolean_value": False}
        for subject_id, prediction_time in zip(
            keys["subject_id"].to_list(), keys["prediction_time"].to_list(), strict=True
        )
        if int(subject_id) in present
    ]
    if not labels:
        raise ValueError("none of the requested subjects exist in the meds_reader database")

    task = femr.models.tasks.LabeledSubjectTask(labels)
    processor = femr.models.processor.FEMRBatchProcessor(tokenizer, task=task)
    filtered = db.filter(sorted(present))
    batches = processor.convert_dataset(
        filtered,
        tokens_per_batch=tokens_per_batch,
        min_subjects_per_batch=min_subjects_per_batch,
        num_proc=max(1, num_proc),
    )
    return processor, batches, dropped


def scan_positions(batches) -> ScoredPositions:
    """Read the subject and timestamp of every label position out of the batch dataset."""
    import numpy as np

    batch_ordinals, position_ordinals, subject_ids, feature_times, histories = [], [], [], [], []
    with batches.formatted_as("numpy"):
        for ordinal in range(len(batches)):
            row = batches[ordinal]
            indices = np.asarray(row["transformer"]["label_indices"], dtype=np.int64)
            if indices.size == 0:
                continue
            batch_ordinals.append(np.full(indices.shape, ordinal, dtype=np.int64))
            position_ordinals.append(np.arange(indices.size, dtype=np.int64))
            subject_ids.append(np.asarray(row["subject_ids"], dtype=np.int64)[indices])
            feature_times.append(np.asarray(row["transformer"]["timestamps"], dtype=np.int64)[indices])
            # A batch is a concatenation of whole windows, and attention never crosses a window
            # boundary, so a position's usable context is its offset from the start of *its* window
            # -- not from the start of the batch.
            lengths = np.asarray(row["transformer"]["subject_lengths"], dtype=np.int64).reshape(-1)
            window_ends = np.cumsum(lengths)
            window_starts = window_ends - lengths
            histories.append(indices - window_starts[np.searchsorted(window_ends, indices, side="right")])
    if not batch_ordinals:
        raise ValueError("the materialised batches contain no label positions at all")
    return ScoredPositions(
        batch_ordinal=np.concatenate(batch_ordinals),
        position_ordinal=np.concatenate(position_ordinals),
        subject_id=np.concatenate(subject_ids),
        feature_time=np.concatenate(feature_times),
        history=np.concatenate(histories),
    )


def assign_positions(labels_frame, positions: ScoredPositions):
    """For each label row, the position representing it: the last event at or before its time.

    Based on `femr_runner`'s `scripts/eval.py:match_logits_to_rows` -- positions ordered by subject
    and time, `searchsorted(..., "right") - 1` taking the last at or before the prediction time --
    with one deliberate divergence, an **operator decision (2026-08-21)**.

    A label can be covered by more than one window. femr's exact branch opens a window *ending* at
    each label, so when two labels of a subject are closer together than `max_length`, the earlier one
    also falls near the *start* of the later one's window. It is then represented twice, with very
    different context. Upstream breaks that tie by packing order, and `convert_dataset` shuffles
    windows before packing, so the choice is deterministic given the seed but not made on merit.

    Measured on `mortality/in_icu/first_24h` over the MEDS-DEV MIMIC-IV demo at `max_length=8192`:
    **18 of 74 labels (24%)** are represented twice, and the widest gap (8,177 positions) leaves the
    alternative representation with **14 events of history** against 8,191 in the label's own window.
    Predicting ICU mortality from 14 events because of a shuffle is not a defensible scoring rule, so
    ties are resolved by `history` -- the deepest covering window wins. `femr_runner` and FoMoH keep
    upstream's behaviour; this is a recorded deviation from both.

    Returns `(assignment, gap_days)`: `assignment[row]` is an index into the position arrays, or -1
    when the subject has no event at or before the prediction time; `gap_days` is the elapsed time
    between the chosen representation and the prediction time. The gap is a diagnostic worth
    surfacing rather than a number to trust silently -- MEDS prediction times usually coincide with
    an event, so a large gap means the model is being asked to predict from materially older
    context than the task intends.
    """
    import numpy as np

    prediction_epoch = labels_frame["prediction_time"].dt.epoch("s").to_numpy().astype(np.int64)
    row_subjects = labels_frame["subject_id"].to_numpy().astype(np.int64)

    # `lexsort`'s last key is the primary one: subject, then time, then history. Ordering the ties by
    # history is what makes `searchsorted(..., "right") - 1` land on the *deepest* representation of a
    # label rather than on whichever window happened to be packed last.
    order = np.lexsort((positions.history, positions.feature_time, positions.subject_id))
    sorted_subjects = positions.subject_id[order]
    sorted_times = positions.feature_time[order]

    by_subject: dict[int, tuple[Any, Any]] = {}
    boundaries = np.flatnonzero(np.diff(sorted_subjects)) + 1
    for start, end in zip(
        np.concatenate(([0], boundaries)), np.concatenate((boundaries, [sorted_subjects.size])), strict=True
    ):
        by_subject[int(sorted_subjects[start])] = (sorted_times[start:end], order[start:end])

    assignment = np.full(len(prediction_epoch), -1, dtype=np.int64)
    for index in range(len(prediction_epoch)):
        group = by_subject.get(int(row_subjects[index]))
        if group is None:
            continue
        times, global_indices = group
        position = np.searchsorted(times, prediction_epoch[index], side="right") - 1
        if position >= 0:
            assignment[index] = global_indices[position]

    matched = assignment >= 0
    gap_days = np.full(len(prediction_epoch), np.nan, dtype=np.float64)
    gap_days[matched] = (prediction_epoch[matched] - positions.feature_time[assignment[matched]]) / 86400.0
    return assignment, gap_days


def group_by_batch(assignment, positions: ScoredPositions) -> dict[int, tuple[list[int], list[int]]]:
    """Invert the assignment into `batch -> (positions within it, label rows they serve)`.

    One position can serve several label rows -- `LabeledSubjectTask.add_event` consumes every label
    falling between the same pair of events and emits a single index for them -- so the two lists are
    parallel and the position list may repeat.
    """
    import numpy as np

    grouped: dict[int, tuple[list[int], list[int]]] = {}
    for row, global_index in enumerate(np.asarray(assignment)):
        if global_index < 0:
            continue
        batch = int(positions.batch_ordinal[global_index])
        entry = grouped.setdefault(batch, ([], []))
        entry[0].append(int(positions.position_ordinal[global_index]))
        entry[1].append(row)
    return grouped


# ---------------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------------


def build_transformer_config(*, vocab_size: int, settings) -> Any:
    import femr.models.config

    return femr.models.config.FEMRTransformerConfig(
        vocab_size=vocab_size,
        is_hierarchical=settings.is_hierarchical,
        use_normed_ages=settings.use_normed_ages,
        use_bias=settings.use_bias,
        hidden_act=settings.hidden_act,
        n_layers=settings.n_layers,
        hidden_size=settings.hidden_size,
        intermediate_size=settings.intermediate_size,
        n_heads=settings.n_heads,
        # Not a context cap. `FEMRTransformer` builds `use_hawk=(i % 2 == 0)`, so the even layers are
        # `torch_hawk.RecurrentBlock` recurrences that never receive `attn_bias` and see the whole
        # segment. Only the odd, attention layers are bounded by this width. The real context cap is
        # the sequence truncation in batching -- `tokens_per_batch // min_subjects_per_batch`.
        attention_width=settings.attention_width,
    )


def FEMRBatchProcessor(tokenizer, task):  # noqa: N802 - mirrors the upstream class name it wraps
    """`femr.models.processor.FEMRBatchProcessor`, imported at call time.

    Named for the class it returns so call sites read as upstream's own API; the indirection exists
    only so this module can be imported on a host where FEMR is absent and turn that into the named
    skip `require_backend` produces.
    """
    import femr.models.processor

    return femr.models.processor.FEMRBatchProcessor(tokenizer, task=task)


def cached_batches(build, *, cache_dir: Path, key: dict[str, Any], label: str):
    """Build a batch dataset once and reuse it, keyed by everything that determines its contents.

    Both reference implementations materialise MOTOR's batches offline and load them back --
    `femr_runner` caches to `motor_model/{train,val}_batches` and skips the stage when they exist,
    and FoMoH splits it across two commands entirely (`prepare_motor.py` writes them,
    `pretrain_motor.py` calls `load_from_disk`). This port rebuilt them inside `pretrain` on every
    invocation, and would redo it in full for a re-run at a different learning rate or a SLURM
    requeue. On the 100-subject MIMIC-IV demo the cache measures 37,104,550 bytes; the same cache
    measured 11,067,373,298 bytes before `window_tiling`, which is the scale this caching was
    originally added to survive.

    The cache lives *outside* the staged artifact, at a path derived from the destination, for the
    same reason the trainer state does: `measured_artifact` builds into a pid-suffixed directory and
    renames it at the end, so anything written inside is unreachable to a later process -- and a
    requeued pre-training job is exactly the case that needs it.

    The key covers the cohort fingerprint and every batching parameter, so changing any of them
    builds a new dataset rather than silently reusing a stale one.
    """
    import hashlib
    import json

    import datasets

    digest = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:16]
    path = Path(cache_dir) / f"{label}-{digest}"
    if path.is_dir():
        return datasets.load_from_disk(str(path)), True
    built = build()
    path.parent.mkdir(parents=True, exist_ok=True)
    built.save_to_disk(str(path))
    # `convert_dataset` builds through `datasets.Dataset.from_generator`, which materialises into the
    # HuggingFace cache; `save_to_disk` then writes a SECOND, independent copy here. Both exist at
    # once -- measured at 418 GB peak on full MIMIC-IV for a 209 GB cache -- and the intermediate is
    # not reclaimed on its own. Dropping it here turns a manual cleanup into an invariant.
    #
    # Guarded rather than assumed: `cleanup_cache_files` is absent on older `datasets`, and a failure
    # to reclaim disk must not fail a run whose real work already succeeded.
    try:
        if hasattr(built, "cleanup_cache_files"):
            freed = built.cleanup_cache_files()
            if freed:
                print(f"released {freed} HuggingFace cache file(s) after save_to_disk")
    except Exception as exc:  # noqa: BLE001 - reclaiming disk is best-effort by design
        print(f"could not release the HuggingFace cache ({exc}); {path.parent} may hold a second copy")
    # Load it back rather than returning the in-memory object, so a cache hit and a cache miss
    # produce the same thing: a memory-mapped dataset rather than one still holding its build state.
    return datasets.load_from_disk(str(path)), False


def build_pretraining_model(tokenizer, motor_task, *, settings):
    """A `FEMRModel` with a `MOTORTaskHead`, sized by configuration."""
    import femr.models.config
    import femr.models.transformer

    transformer_config = build_transformer_config(vocab_size=tokenizer.vocab_size, settings=settings)
    config = femr.models.config.FEMRModelConfig.from_transformer_task_configs(
        transformer_config, motor_task.get_task_config()
    )
    return femr.models.transformer.FEMRModel(config)


def load_pretrained_model(directory: Path | str, motor_task):
    """Load a saved MOTOR model, rebuilding the head from *our* task rather than the checkpoint's.

    `low_cpu_mem_usage=False` is deliberate: transformers >= 4.52 constructs `from_pretrained` models
    on the meta device, which breaks femr 0.2.4's `MOTORTaskHead.__init__` -- it assigns a real
    tensor to `task_layer.bias.data` on a freshly constructed `Linear`, and a meta parameter has no
    storage to assign into. `requirements.txt` pins `transformers<4.51` for the same reason.
    """
    import femr.models.transformer

    return femr.models.transformer.FEMRModel.from_pretrained(
        str(directory), task_config=motor_task.get_task_config(), low_cpu_mem_usage=False
    )


def transformer_only_forward(model, batch, device):
    """Run FEMR's transformer and select the label positions, without invoking its task head.

    `FEMRModel.forward` would route straight into `MOTORTaskHead`, which asserts on `log_time` and
    `is_event` tensors that a `LabeledSubjectTask` batch does not carry. The three lines below are
    that method's transformer path verbatim: derive segment ids from `subject_ids`, run the
    transformer, flatten, and gather `label_indices`. `femr_runner`'s `scripts/eval.py` does the same
    for the same reason.
    """
    import torch
    from femr.models.transformer import remove_first_dimension, to_device

    data = remove_first_dimension(to_device(batch["batch"], device))
    subject_ids = data["subject_ids"]
    segments = torch.zeros_like(subject_ids)
    segments[1:] = subject_ids[1:] != subject_ids[:-1]
    segments = torch.cumsum(segments, dim=0).type(torch.uint8)

    features = model.transformer(data["transformer"], segments)
    features = features.reshape(-1, model.config.transformer_config.hidden_size)
    return features[data["transformer"]["label_indices"]]


def iterate_batches(processor, batches, ordinals: Sequence[int]):
    """Yield `(ordinal, collated_batch)` for the given batch ordinals, in the given order.

    Deliberately not a `DataLoader`. The alignment from label rows to positions is keyed by batch
    ordinal, so the ordinal has to survive into the training loop; a shuffling `DataLoader` hands
    over a collated batch with no way to say which one it was.
    """
    for ordinal in ordinals:
        yield ordinal, processor.collate([batches[int(ordinal)]])


def hf_training_arguments(*, output_dir: Path, settings, device):
    """`transformers.TrainingArguments` for MOTOR pre-training.

    `per_device_train_batch_size=1` is not a small batch: FEMR has already packed roughly
    `tokens_per_batch` tokens into each dataset row, and `FEMRBatchProcessor.collate` asserts it is
    handed exactly one. `remove_unused_columns=False` keeps the task tensors, which `Trainer` would
    otherwise strip because they are not model-signature arguments.
    """
    import transformers

    use_bf16 = device.type == "cuda" and settings.precision in {"auto", "bf16"}
    return transformers.TrainingArguments(
        output_dir=str(output_dir),
        remove_unused_columns=False,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        # NOT `num_proc`: that is batch-construction parallelism, and each dataloader worker holds
        # its own dense `(num_bins, positions, num_tasks)` collate output. See `PretrainConfig`.
        dataloader_num_workers=max(0, settings.dataloader_workers),
        learning_rate=settings.learning_rate,
        adam_beta2=settings.adam_beta2,
        warmup_steps=settings.warmup_steps,
        weight_decay=settings.weight_decay,
        num_train_epochs=settings.epochs,
        max_steps=settings.max_steps,
        gradient_accumulation_steps=settings.gradient_accumulation_steps,
        eval_strategy="steps",
        eval_steps=settings.eval_steps,
        save_strategy="steps",
        save_steps=settings.save_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_strategy="steps",
        logging_steps=settings.logging_steps,
        prediction_loss_only=True,
        bf16=use_bf16,
        seed=settings.seed,
        data_seed=settings.seed,
        report_to=[],
        use_cpu=device.type == "cpu",
    )


def run_pretraining(model, processor, train_batches, val_batches, *, output_dir: Path, settings, device):
    """MOTOR pre-training through HuggingFace `Trainer`, as the reference implementation runs it.

    `output_dir` deliberately lives *outside* the artifact being staged. `measured_artifact` builds an
    artifact in a directory suffixed with the writing process's pid and renames it into place at the
    end, so a checkpoint written inside it is unreachable to a later process -- and a MOTOR
    pre-training job is the one stage here long enough to be requeued by a scheduler mid-run. Writing
    the trainer's state to a path derived from the *destination* instead keeps a requeue resumable,
    which is exactly what the reference implementation depends on for its 72-hour jobs.
    """
    import transformers

    output_dir = Path(output_dir)
    resume = output_dir.is_dir() and any(child.name.startswith("checkpoint-") for child in output_dir.iterdir())
    arguments = hf_training_arguments(output_dir=output_dir, settings=settings, device=device)
    callbacks = []
    if settings.early_stopping_patience > 0:
        callbacks.append(transformers.EarlyStoppingCallback(early_stopping_patience=settings.early_stopping_patience))
    trainer = transformers.Trainer(
        model=model,
        data_collator=processor.collate,
        train_dataset=train_batches,
        eval_dataset=val_batches,
        args=arguments,
        callbacks=callbacks,
    )
    result = trainer.train(resume_from_checkpoint=resume)
    return trainer, result, resume


def database_subjects(db) -> int:
    return len(set(db))


def batch_statistics(batches) -> dict[str, int]:
    """Counts worth recording: how many batches, and how many positions they carry."""
    import numpy as np

    positions = 0
    with batches.formatted_as("numpy"):
        for ordinal in range(len(batches)):
            positions += int(np.asarray(batches[ordinal]["transformer"]["label_indices"]).size)
    return {"batches": int(len(batches)), "label_positions": positions}
