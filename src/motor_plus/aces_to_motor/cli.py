"""Command-line entry points: ``ACES_to_MOTOR_encode`` and ``ACES_to_MOTOR_decode``.

Implementations live here (rather than ``__main__.py``) so their doctests are collected.

Both are Hydra applications; see ``configs/encode.yaml`` and ``configs/decode.yaml`` for their parameters.
"""

import json
from pathlib import Path

import hydra
import polars as pl
from omegaconf import DictConfig, OmegaConf

from .decode import decode
from .encode import encode
from .evaluate import DecodeOptions
from .model import ModelSpec
from .multi import decode_task, encode_tasks, task_costs
from .rebase import load_task_config

CONFIG_PATH = str(Path(__file__).parent / "configs")


def run_encode(cfg: DictConfig) -> Path:
    """Runs the encode pipeline from a resolved configuration.

    Args:
        cfg: A configuration matching ``configs/encode.yaml``.

    Returns:
        The output directory.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root = Path(tmp)
        ...     index.write_parquet(root / "index.parquet")
        ...     (root / "model").mkdir()
        ...     _ = (root / "model" / "metadata.json").write_text(json.dumps(
        ...         {"vocabulary": ["ICU_ADMISSION", "ICU_DISCHARGE", "MEDS_DEATH"]}
        ...     ))
        ...     cfg = DictConfig({
        ...         "task": {"criteria_fp": str(sample_task_criteria_fp), "predicates_fp": None},
        ...         "model_dir": str(root / "model"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_dir": str(root / "out"),
        ...         "options": {"unmatched": "marginal"},
        ...     })
        ...     out = run_encode(cfg)
        ...     print(sorted(p.name for p in out.iterdir()))
        ['index.parquet', 'metadata.json', 'query.json', 'relaxation_report.md', 'task_tree.txt']
    """
    model = ModelSpec.from_dir(cfg.model_dir)
    options = OmegaConf.to_container(cfg.options, resolve=True) if cfg.get("options") else {}
    options = {k: v for k, v in options.items() if v is not None}

    if cfg.get("tasks_fp"):
        # multi-task: a YAML mapping task name -> {criteria_fp, predicates_fp?, index_fp}
        import yaml

        specs = yaml.safe_load(Path(cfg.tasks_fp).read_text())
        task_cfgs = {
            name: load_task_config(spec["criteria_fp"], spec.get("predicates_fp"))
            for name, spec in specs.items()
        }
        index_dfs = {name: pl.read_parquet(spec["index_fp"]) for name, spec in specs.items()}
        bundle = encode_tasks(
            {name: loaded[0] for name, loaded in task_cfgs.items()},
            model,
            index_dfs,
            options,
            prepass_notes={name: loaded[1] for name, loaded in task_cfgs.items()},
        )
        return bundle.write(cfg.output_dir)

    task_cfg, prepass_notes = load_task_config(cfg.task.criteria_fp, cfg.task.get("predicates_fp"))
    index_df = pl.read_parquet(cfg.index_fp)
    encoded = encode(task_cfg, model, index_df, options, prepass_notes)
    return encoded.write(cfg.output_dir)


def run_decode(cfg: DictConfig) -> Path:
    """Runs the decode pipeline from a resolved configuration.

    Args:
        cfg: A configuration matching ``configs/decode.yaml``.

    Returns:
        The output predictions file.

    Examples:
        >>> index = pl.DataFrame({"subject_id": [1], "prediction_time": [datetime(2020, 1, 1)]})
        >>> scores = index.with_columns(pl.lit(0.75).alias("predicted_boolean_probability"))
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     root = Path(tmp)
        ...     index.write_parquet(root / "index.parquet")
        ...     scores.write_parquet(root / "raw.parquet")
        ...     cfg = DictConfig({
        ...         "inference_output_fp": str(root / "raw.parquet"),
        ...         "index_fp": str(root / "index.parquet"),
        ...         "output_fp": str(root / "predictions.parquet"),
        ...         "threshold": 0.5,
        ...     })
        ...     with patch(f"{__name__}.decode", side_effect=lambda fp, idx, threshold, options: scores):
        ...         out = run_decode(cfg)
        ...     print(pl.read_parquet(out))
        shape: (1, 3)
        ┌────────────┬─────────────────────┬───────────────────────────────┐
        │ subject_id ┆ prediction_time     ┆ predicted_boolean_probability │
        │ ---        ┆ ---                 ┆ ---                           │
        │ i64        ┆ datetime[μs]        ┆ f64                           │
        ╞════════════╪═════════════════════╪═══════════════════════════════╡
        │ 1          ┆ 2020-01-01 00:00:00 ┆ 0.75                          │
        └────────────┴─────────────────────┴───────────────────────────────┘
    """
    opts = OmegaConf.to_container(cfg.options, resolve=True) if cfg.get("options") else {}
    options = DecodeOptions(**{k: v for k, v in opts.items() if v is not None})
    if cfg.get("task"):
        predictions = decode_task(cfg.inference_output_fp, cfg.task, threshold=cfg.threshold, options=options)
        costs = task_costs(cfg.inference_output_fp)
        if costs is not None:
            costs_fp = Path(cfg.output_fp).with_suffix(".costs.json")
            costs_fp.write_text(json.dumps(costs, indent=2))
    else:
        index_df = pl.read_parquet(cfg.index_fp)
        predictions = decode(cfg.inference_output_fp, index_df, threshold=cfg.threshold, options=options)

    output_fp = Path(cfg.output_fp)
    output_fp.parent.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(output_fp)
    return output_fp


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="encode")
def encode_cli(cfg: DictConfig) -> None:
    """Encodes an ACES task over an index into the model's query format."""
    run_encode(cfg)


@hydra.main(version_base=None, config_path=CONFIG_PATH, config_name="decode")
def decode_cli(cfg: DictConfig) -> None:
    """Decodes model inference outputs into MEDS-style predictions over the index."""
    run_decode(cfg)
