"""The request seed fixes what femr 0.2.4 leaves to chance (`_femr_runner`, "Reproducibility").

1. MOTOR's pretraining label subsampling draws from Python's global `random`, in the parent or in forked
   `datasets` workers. Unseeded (femr_runner), identical inputs give different training labels; with
   `build_batches(seed=...)` they depend on the seed alone, also when the batches are built in workers.
2. meds_reader's multi-process `map` returns shards in completion order and its workers draw from their
   own `random`. Inside `reproducible_maps(seed)` shards come back in subject order with seeded draws.

`datasets` caches generated batches by a fingerprint of the generator and its arguments (the database
path, not the global `random` state), so every build here gets an empty cache directory: a cache hit
would make any two builds trivially equal.
"""

import hashlib
import random

import datasets
import numpy as np
import polars as pl
import pytest

import femr.models.processor
import femr.models.tokenizer
import meds_reader

from motor_plus import _femr_runner as femr_runner

from .fixtures import build_zero_shot_dataset, tiny_config

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A converted fixture cohort with a tiny tokenizer and MOTOR task fitted on its train split."""
    root = tmp_path_factory.mktemp("reproducibility")
    dataset = build_zero_shot_dataset(root / "dataset", n_train=24, n_tuning=6, n_held_out=2)
    db_dir = root / "db"
    femr_runner.convert_meds_to_reader(dataset, db_dir, num_threads=1)
    femr_runner.setup_multiprocessing()
    settings = tiny_config().pretrain
    ontology = femr_runner.build_flat_ontology(root / "ontology.pkl")
    splits = pl.read_parquet(dataset / "metadata" / "subject_splits.parquet")
    with femr_runner.open_database(db_dir, num_threads=1) as db:
        train_db = db.filter(femr_runner.split_subject_ids(splits, "train", set(db)))
        tokenizer = femr_runner.train_tokenizer(
            train_db, ontology, vocab_size=settings.vocab_size, min_fraction=1e-30, destination=root
        )
        motor_task = femr_runner.fit_motor_task(
            train_db, tokenizer, num_tasks=settings.num_tasks, num_bins=settings.num_bins,
            final_layer_size=settings.final_layer_size, min_fraction=settings.task_min_fraction,
            destination=root / "motor_task.pkl",
        )
    return {"root": root, "db": db_dir, "splits": splits, "ontology": ontology, "tokenizer": tokenizer, "motor_task": motor_task}


def _digest(batches) -> tuple[str, int]:
    """Every array of every batch, and how many MOTOR labels were kept."""

    def update(h, value):
        if isinstance(value, dict):
            for key in sorted(value):
                h.update(key.encode())
                update(h, value[key])
        else:
            h.update(np.asarray(value).tobytes())

    h = hashlib.sha256()
    labels = 0
    for row in batches.with_format(None):
        update(h, row)
        labels += len(row["transformer"]["label_indices"])
    return h.hexdigest(), labels


def test_label_subsampling_follows_the_seed(fitted, monkeypatch):
    builds = iter(range(100))

    def build(*, seed, random_state, num_proc=4):
        monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", fitted["root"] / f"hf-cache-{next(builds)}")
        processor = femr.models.processor.FEMRBatchProcessor(fitted["tokenizer"], fitted["motor_task"])
        with femr_runner.open_database(fitted["db"], num_threads=1) as db:
            train_db = db.filter(femr_runner.split_subject_ids(fitted["splits"], "train", set(db)))
            val_db = db.filter(femr_runner.split_subject_ids(fitted["splits"], "tuning", set(db)))
            random.seed(random_state)
            if seed is None:  # femr 0.2.4 as femr_runner runs it
                return _digest(processor.convert_dataset(train_db, tokens_per_batch=512, min_subjects_per_batch=8, num_proc=num_proc))
            train, _ = femr_runner.build_batches(
                processor, train_db, val_db, tokens_per_batch=512, min_subjects_per_batch=8, num_proc=num_proc, seed=seed
            )
            return _digest(train)

    # The fixture subsamples (fewer labels kept than events) and femr's own draws follow whatever state
    # `random` happens to be in: the check below has something to catch.
    unseeded = [build(seed=None, random_state=state) for state in (1, 2)]
    assert unseeded[0] != unseeded[1]

    # Seeded: the process's `random` state no longer matters, whether the batches are built in the
    # parent (num_proc 4 -> datasets num_proc 1) or in two forked datasets workers (num_proc 8).
    for num_proc in (4, 8):
        first = build(seed=0, random_state=1, num_proc=num_proc)
        assert build(seed=0, random_state=2, num_proc=num_proc) == first, num_proc
        assert build(seed=1, random_state=1, num_proc=num_proc) != first, num_proc


def _ids_and_draws(subjects):
    """A meds_reader map function: the shard's subject ids and three draws from the worker's `random`."""
    return [int(subject.subject_id) for subject in subjects], [random.random() for _ in range(3)]


def test_database_maps_are_ordered_and_seeded(fitted):
    original = meds_reader.SubjectDatabase._map_fast
    with femr_runner.open_database(fitted["db"], num_threads=4) as db:
        # meds_reader's own workers keep their unseeded streams: the same map draws differently each time.
        assert list(db.map(_ids_and_draws)) != list(db.map(_ids_and_draws))

        state = random.getstate()
        runs = {}
        for seed in (0, 0, 1):
            with femr_runner.reproducible_maps(seed):
                runs.setdefault(seed, []).append(list(db.map(_ids_and_draws)))
                train = db.filter(femr_runner.split_subject_ids(fitted["splits"], "train", set(db)))
                runs[seed].append(list(train.map(_ids_and_draws)))
        assert random.getstate() == state and meds_reader.SubjectDatabase._map_fast is original

        assert runs[0][:2] == runs[0][2:], "the same seed must reproduce shards and draws, filtered or not"
        for shards in (runs[0][0], runs[0][1]):
            firsts = [ids[0] for ids, _ in shards if ids]
            assert len(firsts) > 1 and firsts == sorted(firsts), "shards must come back in subject order"
        assert [ids for ids, _ in runs[1][0]] == [ids for ids, _ in runs[0][0]]
        assert [draws for _, draws in runs[1][0]] != [draws for _, draws in runs[0][0]], "the seed must matter"

        # femr's tokenizer over a multi-process database, twice: identical dictionaries.
        dictionaries = []
        for _ in range(2):
            with femr_runner.reproducible_maps(0):
                train = db.filter(femr_runner.split_subject_ids(fitted["splits"], "train", set(db)))
                tokenizer = femr.models.tokenizer.HierarchicalTokenizer.train(
                    train, vocab_size=64, ontology=fitted["ontology"], min_fraction=1e-30
                )
            dictionaries.append(tokenizer.dictionary)
        assert dictionaries[0] == dictionaries[1]
