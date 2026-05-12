import argparse
import math
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from reactive_diffusion_policy.common.wrench_preprocess import (
    is_wrench_key,
    preprocess_wrench_sequence,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot raw vs processed wrench for a selected episode."
    )
    parser.add_argument(
        "--task-config",
        default="reactive_diffusion_policy/config/task/unt_fold.yaml",
        help="Path to task yaml that contains dataset_dir and wrench_preprocess.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Optional dataset dir override. If omitted, use task config.",
    )
    parser.add_argument(
        "--wrench-key",
        default=None,
        help="Wrench key to plot. Defaults to the first key matched by wrench_preprocess.",
    )
    parser.add_argument(
        "--episode-index",
        type=int,
        required=True,
        help="Episode index to visualize.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output image path. Defaults to <repo>/debug_plots/wrench_episode_<idx>.png",
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=2000,
        help="Optional point cap for plotting. Use <=0 to disable downsampling.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.task_config)
    dataset_dir = pathlib.Path(args.dataset_dir or cfg.dataset.dataset_dir)
    wrench_preprocess_cfg = OmegaConf.to_container(
        cfg.get("wrench_preprocess"), resolve=True
    )

    shape_meta = OmegaConf.to_container(cfg.shape_meta, resolve=True)
    candidate_keys = list(shape_meta["extended_obs"].keys()) + list(shape_meta["obs"].keys())
    default_key = next(
        (key for key in candidate_keys if is_wrench_key(key, wrench_preprocess_cfg)),
        None,
    )
    wrench_key = args.wrench_key or default_key
    if wrench_key is None:
        raise ValueError("Cannot infer wrench key. Please pass --wrench-key explicitly.")

    raw_wrench, episode_ids = load_episode_column(dataset_dir, wrench_key)
    episode_mask = episode_ids == args.episode_index
    if not np.any(episode_mask):
        raise ValueError(f"Episode {args.episode_index} not found for key {wrench_key}.")

    raw_episode = raw_wrench[episode_mask]
    processed_episode = preprocess_wrench_sequence(raw_episode, wrench_preprocess_cfg)

    if args.max_points and args.max_points > 0 and raw_episode.shape[0] > args.max_points:
        sample_idx = np.linspace(0, raw_episode.shape[0] - 1, args.max_points).astype(int)
        raw_episode = raw_episode[sample_idx]
        processed_episode = processed_episode[sample_idx]
        time_axis = sample_idx
    else:
        time_axis = np.arange(raw_episode.shape[0])

    output_path = pathlib.Path(
        args.output
        or pathlib.Path("debug_plots") / f"wrench_episode_{args.episode_index:04d}.png"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plot_episode(
        time_axis=time_axis,
        raw_episode=raw_episode,
        processed_episode=processed_episode,
        output_path=output_path,
        title=f"{wrench_key} episode {args.episode_index}",
        preprocess_cfg=wrench_preprocess_cfg,
    )
    print(f"Saved plot to {output_path}")


def load_episode_column(dataset_dir: pathlib.Path, wrench_key: str):
    data_dir = dataset_dir / "data"
    parquet_files = sorted(data_dir.glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {data_dir}")

    columns = [wrench_key, "episode_index"]
    tables = []
    for parquet_path in parquet_files:
        schema_names = pq.read_schema(parquet_path).names
        missing = [col for col in columns if col not in schema_names]
        if missing:
            raise KeyError(f"{parquet_path} missing required columns: {missing}")
        tables.append(pq.read_table(parquet_path, columns=columns))

    table = pa.concat_tables(tables)
    raw_wrench = np.asarray(table.column(wrench_key).to_pylist(), dtype=np.float32)
    if raw_wrench.ndim == 1:
        raw_wrench = raw_wrench[:, None]
    episode_ids = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
    return raw_wrench, episode_ids


def plot_episode(time_axis, raw_episode, processed_episode, output_path, title, preprocess_cfg):
    feature_dim = raw_episode.shape[-1]
    n_cols = 2
    n_rows = int(math.ceil(feature_dim / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(14, max(3 * n_rows, 4)), sharex=True
    )
    axes = np.atleast_1d(axes).reshape(n_rows, n_cols)

    for dim in range(feature_dim):
        ax = axes[dim // n_cols, dim % n_cols]
        ax.plot(time_axis, raw_episode[:, dim], label="raw", alpha=0.7, linewidth=1.0)
        ax.plot(
            time_axis,
            processed_episode[:, dim],
            label="processed",
            alpha=0.9,
            linewidth=1.2,
        )
        ax.set_title(f"dim {dim}")
        ax.grid(True, alpha=0.3)

    for dim in range(feature_dim, n_rows * n_cols):
        axes[dim // n_cols, dim % n_cols].axis("off")

    axes[0, 0].legend(loc="upper right")
    fig.suptitle(f"{title}\npreprocess={preprocess_cfg}", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
