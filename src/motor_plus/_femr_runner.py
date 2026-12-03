"""gkondas/femr_runner @ 0890ff2, ported function by function.

| femr_runner                                   | here                                   |
| --------------------------------------------- | -------------------------------------- |
| `scripts/meds_reader_convert.sh`              | `convert_meds_to_reader`               |
| `scripts/flat_ont.py`                         | `build_flat_ontology`                  |
| `train.py` import-time `needs_exact` patch    | module import (below)                  |
| `train.py:setup_multiprocessing`              | `setup_multiprocessing`                |
| `train.py:load_data`                          | `open_database`, `split_subject_ids`   |
| `train.py:get_tokenizer`                      | `train_tokenizer`                      |
| `train.py:get_motor_task`                     | `fit_motor_task`                       |
| `train.py:get_batches`                        | `build_batches`                        |
| `train.py:build_model`                        | `build_model`                          |
| `train.py:train_model`                        | `train_model`                          |
| `eval.py:head_logits`                         | `head_logits`                          |
| `eval.py:run_inference`                       | `run_inference`                        |
| `eval.py:match_logits_to_rows`                | `match_logits_to_rows`                 |
| `eval.py:build_processor`                     | `build_label_processor`                |
| `eval.py:load_model_and_tokenizer`            | `load_model`, `load_tokenizer`         |
| (not in femr_runner: reproducibility)         | `_seeded_batch_generator`, `reproducible_maps` |

What differs is only where things live: femr_runner reads and writes fixed cluster paths
(`/users/gbk2114/...`, `motor_model/`, `tmp_trainer/<wandb run>`) and caches each stage in place;
here every path is an argument and every stage writes into a contract artifact. Experiment logging to
wandb is omitted (the Trainer reports nowhere).
"""

from __future__ import annotations

import contextlib
import functools
import itertools
import logging
import multiprocessing
import os
import pickle
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import femr.models.config
import femr.models.processor
import femr.models.tasks
import femr.models.tokenizer
import femr.models.tokenizer.hierarchical_tokenizer
import femr.models.transformer
import meds_reader
import numpy as np
import polars as pl

log = logging.getLogger("motor_plus.femr_runner")

# femr_runner's train.py patches `MOTORTask.needs_exact` to True at import time (exact windowing: the
# whole timeline is tiled into 256-event windows, one per label once past the first window). motor+
# makes it the `pretrain.exact_windowing` setting, default OFF: femr's own non-exact branch, ONE window
# per subject anchored at the end of the timeline (IMPLEMENTATION_REPORT.md, "Deviation from
# femr_runner HEAD"). Scoring is unaffected: LabeledSubjectTask is exact in femr itself.
_MOTOR_NEEDS_EXACT = femr.models.tasks.MOTORTask.needs_exact


def set_exact_windowing(enabled: bool) -> None:
    """Switch femr_runner's exact-windowing patch on or off for MOTOR pretraining batches.

    Call before opening the database: SubjectDatabase.__init__ forks its worker pool, and
    convert_dataset evaluates needs_exact inside db.map() in those children, so a pool forked before
    the switch keeps the old value (why femr_runner patches at import time).
    """
    femr.models.tasks.MOTORTask.needs_exact = (lambda self: True) if enabled else _MOTOR_NEEDS_EXACT

# femr 0.2.4's tokenizer reducer merges per-shard age statistics over the FIRST operand's keys only.
# A meds_reader shard holding none of a filtered subset's subjects returns empty age_stats; when it is
# reduced first, every shard's age_stats is dropped, the saved dictionary has `age_stats: {}`, and the
# first get_time_data raises KeyError('age') in a batching worker -- which meds_reader's pool does not
# propagate, so the parent waits forever. Seen with 2-5 demo subjects (order-dependent); harmless at
# full scale, where every shard is non-empty. Union the keys first; values are unchanged otherwise.
_agg_statistics = femr.models.tokenizer.hierarchical_tokenizer.agg_statistics


def _agg_statistics_all_keys(stats1, stats2):
    import femr.stat_utils

    for key in stats2["age_stats"]:
        stats1["age_stats"].setdefault(key, femr.stat_utils.OnlineStatistics())
    return _agg_statistics(stats1, stats2)


femr.models.tokenizer.hierarchical_tokenizer.agg_statistics = _agg_statistics_all_keys

# Reproducibility. femr_runner never fixes two sources of run-to-run variation in femr 0.2.4, so two
# pretraining runs on identical inputs with the same seed trained different weights (the conformance
# label-blind rerun moved all 24 predictions by up to 6e-4). Both fixes leave femr's arithmetic unchanged;
# they only make its draws and its reduction order a function of the request seed and the data.
#
# 1. MOTOR label subsampling. With non-exact windowing, `BatchCreator.add_subject` keeps each pretraining
#    label with probability `subsample_task_fraction` (at most max(5, length // 10) labels per window),
#    drawn from Python's *global* `random`. Nothing seeds it. The generator runs in `datasets` worker
#    processes when `num_proc // 4 > 1`, and CPython reseeds `random` from os.urandom in every forked
#    child, so seeding the parent cannot help. `_seeded_batch_generator` seeds `random` inside the
#    generator, per batch part, from the request seed and the part's first (subject, offset): the draws
#    depend only on the seed, the data and `num_proc` (which fixes the parts), not on scheduling or on
#    whatever ran earlier in the process. The seed rides on the BatchCreator, so it also enters `datasets`'
#    cache fingerprint (a different seed never reuses cached batches). Creators without a seed (scoring's
#    LabeledSubjectTask, which never subsamples) run femr's generator unchanged.
_batch_generator = femr.models.processor._batch_generator
LABEL_SEED_ATTRIBUTE = "motor_plus_label_seed"


def _seeded_batch_generator(batch_data, *, creator, path_to_database):
    seed = getattr(creator, LABEL_SEED_ATTRIBUTE, None)
    if seed is None:
        yield from _batch_generator(batch_data, creator=creator, path_to_database=path_to_database)
        return
    for lengths, offsets in batch_data:
        random.seed(f"motor_plus/labels/{seed}/{int(lengths[0, 0])}/{int(lengths[0, 1])}")
        yield from _batch_generator([(lengths, offsets)], creator=creator, path_to_database=path_to_database)


femr.models.processor._batch_generator = _seeded_batch_generator


# 2. meds_reader's multi-process `map` (any database opened with `num_threads > 1`: pretraining's
#    `db_num_threads`, scoring's `num_proc`) returns shard results in *completion* order, and femr reduces
#    them in that order: float sums of code weights and age statistics (tokenizer), task counts (MOTOR
#    prefit), and the order of batch-planning rows that tie under `convert_dataset`'s unstable argsort.
#    femr's `ReservoirSampler` (tokenizer numeric samples above 10,000 per property, MOTOR prefit event
#    times above 100,000) also draws from `random` in the forked workers. Inside `reproducible_maps`,
#    each shard seeds `random` from the seed and its first subject id and returns that id with its result;
#    shards are then reduced in subject order, and the parent's own draws (the samplers' `combine`) start
#    from a seeded state. Results are collected before reducing; they are per-shard summaries (megabytes).
def _seeded_shard(subjects, *, map_func, seed: int):
    subjects = iter(subjects)
    first = next(subjects, None)
    key = -1 if first is None else int(first.subject_id)
    random.seed(f"motor_plus/meds_reader/{seed}/{key}")
    return key, map_func(subjects if first is None else itertools.chain([first], subjects))


@contextlib.contextmanager
def reproducible_maps(seed: int):
    """meds_reader maps in subject order with seeded shards (2. above); restores everything on exit."""
    original = meds_reader.SubjectDatabase._map_fast

    def _map_fast_in_order(database, map_func, subject_ids):
        shard = functools.partial(_seeded_shard, map_func=map_func, seed=int(seed))
        results = sorted(original(database, shard, subject_ids), key=lambda keyed: keyed[0])
        return iter([result for _, result in results])

    state = random.getstate()
    random.seed(f"motor_plus/main/{seed}")
    meds_reader.SubjectDatabase._map_fast = _map_fast_in_order
    try:
        yield
    finally:
        meds_reader.SubjectDatabase._map_fast = original
        random.setstate(state)

DATABASE_SUBDIR = "db"
ONTOLOGY_FILE = "ontology_flat.pkl"
SUBJECT_SPLITS_FILE = "subject_splits.parquet"
MOTOR_MODEL_SUBDIR = "motor_model"  # femr_runner's artifacts dir: dictionary.msgpack + motor_task.pkl
DICTIONARY_FILE = "dictionary.msgpack"
MOTOR_TASK_FILE = "motor_task.pkl"
MODEL_SUBDIR = "model"  # `model.save_pretrained(out_dir)` in train_model


def setup_multiprocessing() -> None:
    """train.py: meds_reader hardcodes a spawn context whose semaphore lock fails to rebuild in spawn
    children; point its context at fork instead (fork inherits the semaphore fd)."""
    meds_reader.mp = multiprocessing.get_context("fork")


# ---------------------------------------------------------------------------------------------
# preprocess: meds_reader_convert.sh, flat_ont.py
# ---------------------------------------------------------------------------------------------


def convert_meds_to_reader(meds_dir: Path, destination: Path, *, num_threads: int) -> None:
    """`uv run meds_reader_convert "$SRC" "$DST" --num_threads 16`."""
    executable = Path(sys.executable).with_name("meds_reader_convert")
    command = [str(executable) if executable.exists() else "meds_reader_convert", str(meds_dir), str(destination)]
    command += ["--num_threads", str(num_threads)]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(f"meds_reader_convert failed ({result.returncode}):\n{result.stderr[-4000:]}")


def build_flat_ontology(destination: Path):
    """flat_ont.py: an empty FEMR ontology, skipping `__init__` (and its Athena download)."""
    import collections

    import femr.ontology

    ont = femr.ontology.Ontology.__new__(femr.ontology.Ontology)
    ont.description_map = {}
    ont.parents_map = collections.defaultdict(set)
    ont.children_map = collections.defaultdict(set)
    ont.all_parents_map = {}
    ont.all_children_map = {}
    with open(destination, "wb") as handle:
        pickle.dump(ont, handle)
    return ont


def load_ontology(path: Path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


# ---------------------------------------------------------------------------------------------
# pretrain: train.py
# ---------------------------------------------------------------------------------------------


def open_database(path: Path, *, num_threads: int) -> meds_reader.SubjectDatabase:
    return meds_reader.SubjectDatabase(str(path), num_threads=num_threads)


def split_subject_ids(splits: pl.DataFrame, name: str, available: set[int]) -> list[int]:
    """train.py `ids_for`, intersected with the database: `db.filter` does not check membership, so
    absent ids would surface later as a KeyError inside tokenizer/task workers."""
    ids = splits.filter(pl.col("split") == name)["subject_id"].cast(pl.Int64).to_list()
    return [i for i in ids if i in available]


def train_tokenizer(train_db, ontology, *, vocab_size: int, min_fraction: float, destination: Path):
    """get_tokenizer: hierarchical, on TRAIN only."""
    tokenizer = femr.models.tokenizer.HierarchicalTokenizer.train(
        train_db, vocab_size=vocab_size, ontology=ontology, min_fraction=min_fraction
    )
    tokenizer.save_pretrained(str(destination))
    return tokenizer


def load_tokenizer(directory: Path, ontology):
    return femr.models.tokenizer.HierarchicalTokenizer.from_pretrained(str(directory), ontology=ontology)


def fit_motor_task(train_db, tokenizer, *, num_tasks, num_bins, final_layer_size, min_fraction, destination: Path):
    """get_motor_task: prefit the MOTOR task (time-to-event bins)."""
    motor_task = femr.models.tasks.MOTORTask.fit_pretraining_task_info(
        train_db,
        tokenizer,
        num_tasks=num_tasks,
        num_bins=num_bins,
        final_layer_size=final_layer_size,
        min_fraction=min_fraction,
    )
    with open(destination, "wb") as handle:
        pickle.dump(motor_task, handle)
    return motor_task


def load_motor_task(path: Path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


def build_batches(
    processor, train_db, val_db, *, tokens_per_batch: int, min_subjects_per_batch: int, num_proc: int, seed: int
):
    """get_batches. femr 0.2.4's `convert_dataset` passes `num_proc // 4` on to `datasets`, so
    `num_proc < 4` reaches `multiprocess.Pool(0)` and fails; keep `num_proc >= 4`. `seed` fixes femr's
    MOTOR label subsampling (`_seeded_batch_generator`); femr_runner leaves it unseeded."""
    setattr(processor.creator, LABEL_SEED_ATTRIBUTE, int(seed))
    start = time.monotonic()
    train_batches = processor.convert_dataset(
        train_db, tokens_per_batch=tokens_per_batch, min_subjects_per_batch=min_subjects_per_batch, num_proc=num_proc
    )
    log.info("train batches: %d from %d subjects in %.1f s", len(train_batches), len(train_db), time.monotonic() - start)
    start = time.monotonic()
    val_batches = processor.convert_dataset(
        val_db, tokens_per_batch=tokens_per_batch, min_subjects_per_batch=min_subjects_per_batch, num_proc=num_proc
    )
    log.info("tuning batches: %d from %d subjects in %.1f s", len(val_batches), len(val_db), time.monotonic() - start)
    train_batches.set_format("pt")
    val_batches.set_format("pt")
    return train_batches, val_batches


def build_model(tokenizer, motor_task, *, n_layers, hidden_size, intermediate_size, n_heads, attention_width):
    """build_model. Layers 0/2/4/... are torch_hawk recurrences that ignore attention width; the
    256-event context comes from batching, not from `attention_width`."""
    tconf = femr.models.config.FEMRTransformerConfig(
        vocab_size=tokenizer.vocab_size,
        is_hierarchical=True,
        use_normed_ages=True,
        use_bias=False,
        hidden_act="swiglu",
        n_layers=n_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        n_heads=n_heads,
        attention_width=attention_width,
    )
    config = femr.models.config.FEMRModelConfig.from_transformer_task_configs(tconf, motor_task.get_task_config())
    return femr.models.transformer.FEMRModel(config)


def train_model(model, processor, train_batches, val_batches, *, output_dir: Path, settings, seed: int = 42) -> dict[str, Any]:
    """train_model: HF Trainer with femr_runner's arguments; resumes from a checkpoint in `output_dir`.

    `report_to=[]` replaces femr_runner's wandb run; everything else is its argument list, plus `seed` and
    `data_seed` (femr_runner leaves the Trainer's default, 42, for both; here both are the request seed). With
    `load_best_model_at_end`, `model` holds the best weights when this returns.
    """
    import transformers

    args = transformers.TrainingArguments(
        output_dir=str(output_dir),
        remove_unused_columns=False,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        dataloader_num_workers=settings.dataloader_num_workers,
        learning_rate=settings.learning_rate,
        weight_decay=settings.weight_decay,
        num_train_epochs=settings.num_train_epochs,
        max_steps=settings.max_steps,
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
        report_to=[],
        seed=seed,
        data_seed=seed,
        use_cpu=settings.device == "cpu",
    )
    trainer = transformers.Trainer(
        model=model,
        data_collator=processor.collate,
        train_dataset=train_batches,
        eval_dataset=val_batches,
        args=args,
        callbacks=[transformers.EarlyStoppingCallback(early_stopping_patience=settings.early_stopping_patience)],
    )
    resume = output_dir.is_dir() and any(d.startswith("checkpoint-") for d in os.listdir(output_dir))
    result = trainer.train(resume_from_checkpoint=resume)
    return {
        "resumed_from_checkpoint": resume,
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "global_step": int(trainer.state.global_step),
        "train_metrics": {k: float(v) for k, v in (result.metrics or {}).items() if isinstance(v, (int, float))},
    }


# ---------------------------------------------------------------------------------------------
# scoring: eval.py
# ---------------------------------------------------------------------------------------------


def load_model(directory: Path, motor_task, device):
    """load_model_and_tokenizer: `low_cpu_mem_usage=False` (transformers >= 4.52's meta-device build
    breaks femr 0.2.4's MOTORTaskHead.__init__)."""
    return (
        femr.models.transformer.FEMRModel.from_pretrained(
            str(directory), task_config=motor_task.get_task_config(), low_cpu_mem_usage=False
        )
        .to(device)
        .eval()
    )


def head_logits(head, features):
    """MOTORTaskHead.forward's logit path (no loss/asserts): (N, num_time_bins, num_tasks) base-2
    log-hazard logits per second."""
    tif = head.final_layer(features).reshape(features.shape[0], head.num_time_bins, head.final_layer_size)
    return head.task_layer(head.norm(tif)) + head.task_time_bias


def build_label_processor(keys: pl.DataFrame, tokenizer):
    """build_processor: one LabeledSubjectTask label per unique (subject, prediction_time), with a
    placeholder `boolean_value` -- the label only places a scored representation, never a target."""
    label_keys = keys.select("subject_id", "prediction_time").unique()
    labels = [
        {"subject_id": int(sid), "prediction_time": pt, "boolean_value": False}
        for sid, pt in zip(label_keys["subject_id"].to_list(), label_keys["prediction_time"].to_list(), strict=True)
    ]
    task = femr.models.tasks.LabeledSubjectTask(labels)
    return task, femr.models.processor.FEMRBatchProcessor(tokenizer, task=task)


def run_inference(db, model, processor, label_subjects, head_indices, tokens_per_batch, min_subjects_per_batch, num_proc, device):
    """eval.py run_inference: score the subjects, keeping only `head_indices`' hazard columns.

    `min_subjects_per_batch` is eval.py's hardcoded 64 (a 256-event window, matching training); it is
    an argument only so a test model trained on a smaller window can be scored at its own window.
    Returns subject_ids (N,), feature_times (N,) int64 epoch-seconds, logits (N, num_bins, len(head_indices)).
    """
    import torch
    from femr.models.transformer import remove_first_dimension, to_device

    in_db = label_subjects & set(db)
    if len(in_db) < len(label_subjects):
        log.warning("%d subjects not in db; dropped", len(label_subjects) - len(in_db))
    filtered = db.filter(sorted(in_db))
    start = time.monotonic()
    batches = processor.convert_dataset(
        filtered, tokens_per_batch=tokens_per_batch, min_subjects_per_batch=min_subjects_per_batch, num_proc=num_proc
    )
    log.info("scoring batches: %d from %d subjects in %.1f s", len(batches), len(in_db), time.monotonic() - start)
    batches.set_format("pt")
    loader = torch.utils.data.DataLoader(batches, num_workers=num_proc, collate_fn=processor.collate)

    head = model.task_model
    head_idx = torch.as_tensor(head_indices, dtype=torch.long, device=device)
    sids, times, chunks = [], [], []
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for collated in loader:
            data = remove_first_dimension(to_device(collated["batch"], device))
            # FEMRModel.forward's transformer path: per-subject segment ids.
            s = torch.zeros_like(data["subject_ids"])
            s[1:] = data["subject_ids"][1:] != data["subject_ids"][:-1]
            s = torch.cumsum(s, dim=0).type(torch.uint8)
            feats = model.transformer(data["transformer"], s).reshape(-1, model.config.transformer_config.hidden_size)
            li = data["transformer"]["label_indices"]
            feats = feats[li]
            if feats.shape[0] == 0:
                continue
            chunks.append(head_logits(head, feats).index_select(2, head_idx).float().cpu().numpy())
            times.append(data["transformer"]["timestamps"][li].cpu().numpy())
            sids.append(data["subject_ids"][li].cpu().numpy())
    if not chunks:
        raise RuntimeError("No labels scored; check that the requested subjects exist in the database.")
    return np.concatenate(sids), np.concatenate(times).astype(np.int64), np.concatenate(chunks).astype(np.float32)


def match_logits_to_rows(df: pl.DataFrame, sids, times) -> np.ndarray:
    """eval.py: for each row, the scored representation at the last event <= prediction_time (-1 if none)."""
    pred_epoch = df["prediction_time"].dt.epoch("s").to_numpy()
    df_sid = df["subject_id"].to_numpy()
    by_subject = {}
    order = np.lexsort((times, sids))
    for sid in np.unique(sids):
        m = sids[order] == sid
        idx = order[m]
        by_subject[int(sid)] = (times[idx], idx)
    out = np.full(len(df), -1, dtype=np.int64)
    for i in range(len(df)):
        g = by_subject.get(int(df_sid[i]))
        if g is None:
            continue
        ftimes, gidx = g
        pos = np.searchsorted(ftimes, pred_epoch[i], side="right") - 1
        if pos >= 0:
            out[i] = gidx[pos]
    return out


def copy_tree(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for item in sorted(source.iterdir()):
        if item.is_file():
            shutil.copy2(item, destination / item.name)
