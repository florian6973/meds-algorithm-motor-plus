"""Measure femr 0.2.4 batch building per subject, with a pretrain run's fitted tokenizer and MOTOR task.

For each subject: event count, the labels femr generates (`convert_subject`, the first pass of
`convert_dataset`), the exact-windowing windows those labels need (`map_preliminary_batch_stats`'s
rule, or 1 with exact windowing off), and wall times of that first pass and of the whole `convert_dataset` on that subject alone.
Optionally times the held-out scoring batch build (LabeledSubjectTask, one label per index row).

    python scripts/measure_batching.py --data-dir <preprocess artifact> --motor-model <pretrain>/motor_model \
        --split train --first 2 [--exact-windowing] [--index <labels dir or parquet> --score-split held_out]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import polars as pl

from motor_plus import _femr_runner as femr_runner


def exact_windows(label_indices, max_length: int) -> int:
    """`map_preliminary_batch_stats`' exact branch: the windows that cover every label."""
    windows, start, end = 0, 0, None
    for index in label_indices:
        if index - start + 1 >= max_length:
            if end is not None:
                windows += 1
            start, end = index - max_length + 1, index
        else:
            end = index
    return windows + 1 if len(label_indices) else 0


def timed_convert(processor, db, *, tokens_per_batch: int, min_subjects_per_batch: int, num_proc: int):
    start = time.monotonic()
    batches = processor.convert_dataset(
        db, tokens_per_batch=tokens_per_batch, min_subjects_per_batch=min_subjects_per_batch, num_proc=num_proc
    )
    return len(batches), time.monotonic() - start


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--motor-model", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--first", type=int, default=1, help="the first N subjects of the split, by id")
    parser.add_argument("--tokens-per-batch", type=int, default=16384)
    parser.add_argument("--min-subjects-per-batch", type=int, default=64)
    parser.add_argument("--num-proc", type=int, default=16)
    parser.add_argument("--index", type=Path, help="label index (parquet file or dir) for the scoring build")
    parser.add_argument("--score-split", default="held_out")
    parser.add_argument("--exact-windowing", action="store_true", help="femr_runner's patch (motor+ default: off)")
    parser.add_argument("--skip-per-subject", action="store_true", help="only time the --first N subjects together")
    args = parser.parse_args()

    femr_runner.setup_multiprocessing()
    femr_runner.set_exact_windowing(args.exact_windowing)  # before the database's pool forks
    ontology = femr_runner.load_ontology(args.data_dir / femr_runner.ONTOLOGY_FILE)
    tokenizer = femr_runner.load_tokenizer(args.motor_model, ontology)
    motor_task = femr_runner.load_motor_task(args.motor_model / femr_runner.MOTOR_TASK_FILE)
    assert motor_task.needs_exact() == args.exact_windowing
    processor = femr_runner.femr.models.processor.FEMRBatchProcessor(tokenizer, motor_task)
    splits = pl.read_parquet(args.data_dir / femr_runner.SUBJECT_SPLITS_FILE)
    max_length = args.tokens_per_batch // args.min_subjects_per_batch
    sizes = dict(tokens_per_batch=args.tokens_per_batch, min_subjects_per_batch=args.min_subjects_per_batch, num_proc=args.num_proc)

    rows = []
    db = femr_runner.open_database(args.data_dir / femr_runner.DATABASE_SUBDIR, num_threads=args.num_proc)
    with db:
        available = set(db)
        all_ids = sorted(femr_runner.split_subject_ids(splits, args.split, available))
        split_events = sum(len(db[i].events) for i in all_ids)
        for subject_id in [] if args.skip_per_subject else all_ids[: args.first]:
            subject = db[subject_id]
            start = time.monotonic()
            data = processor.convert_subject(subject, actually_add=False)
            first_pass_s = time.monotonic() - start
            labels = data["transformer"]["label_indices"]
            batches, convert_s = timed_convert(processor, db.filter([subject_id]), **sizes)
            rows.append(
                {
                    "subject_id": subject_id,
                    "events": len(subject.events),
                    "tokens": int(len(data["transformer"]["ages"])) if "ages" in data["transformer"] else None,
                    "labels": int(len(labels)),
                    "windows": exact_windows(labels, max_length) if args.exact_windowing else int(len(labels) > 0),
                    "first_pass_s": round(first_pass_s, 2),
                    "convert_dataset_s": round(convert_s, 2),
                    "batches": batches,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        together = None
        if args.first > 1 or args.skip_per_subject:
            batches, convert_s = timed_convert(processor, db.filter(all_ids[: args.first]), **sizes)
            together = {"subjects": len(all_ids[: args.first]), "batches": batches, "convert_dataset_s": round(convert_s, 2)}
            print(json.dumps({"together": together}), flush=True)

        scoring = None
        if args.index is not None:
            index = pl.read_parquet(args.index if args.index.is_file() else args.index / "**/*.parquet")
            score_ids = set(femr_runner.split_subject_ids(splits, args.score_split, available))
            keys = index.filter(pl.col("subject_id").cast(pl.Int64).is_in(sorted(score_ids)))
            _, label_processor = femr_runner.build_label_processor(keys, tokenizer)
            subjects = sorted(set(keys["subject_id"].cast(pl.Int64).to_list()))
            batches, convert_s = timed_convert(label_processor, db.filter(subjects), **sizes)
            scoring = {
                "split": args.score_split, "subjects": len(subjects), "labels": keys.height,
                "events": sum(len(db[i].events) for i in subjects), "batches": batches,
                "convert_dataset_s": round(convert_s, 2),
            }
            print(json.dumps({"scoring": scoring}), flush=True)

    print(json.dumps({"split": args.split, "split_subjects": len(all_ids), "split_events": split_events, "exact_windowing": args.exact_windowing}), flush=True)


if __name__ == "__main__":
    main()
