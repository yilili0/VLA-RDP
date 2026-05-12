import argparse
import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from omegaconf import OmegaConf


REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from reactive_diffusion_policy.common.wrench_preprocess import preprocess_wrench_sequence


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze whether wrench preprocessing suppresses contact peaks."
    )
    parser.add_argument(
        "--task-config",
        default="reactive_diffusion_policy/config/task/unt_fold.yaml",
        help="Task config path containing wrench_preprocess.",
    )
    parser.add_argument(
        "--dataset-dir",
        required=True,
        help="Dataset directory that contains the lerobot parquet data.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="*",
        default=None,
        help="Explicit episode ids to plot. If omitted, auto-select by strongest peak attenuation.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="How many episodes to auto-select when --episodes is omitted.",
    )
    parser.add_argument(
        "--peak-window",
        type=int,
        default=25,
        help="Half window size around the raw peak for zoomed plots.",
    )
    parser.add_argument(
        "--local-window",
        type=int,
        default=2,
        help="Half window used to search nearby processed peak around the raw peak.",
    )
    parser.add_argument(
        "--output-dir",
        default="debug_plots/wrench_peak_check",
        help="Directory for plots and summary json.",
    )
    return parser.parse_args()


def load_wrench(dataset_dir: pathlib.Path):
    parquet_files = sorted((dataset_dir / "data").glob("**/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under {(dataset_dir / 'data')}")
    tables = [pq.read_table(path, columns=["wrench", "episode_index"]) for path in parquet_files]
    table = pa.concat_tables(tables)
    wrench = np.asarray(table.column("wrench").to_pylist(), dtype=np.float32)
    episode_ids = np.asarray(table.column("episode_index").to_pylist(), dtype=np.int64)
    return wrench, episode_ids


def build_episode_metrics(raw_all, episode_ids, preprocess_cfg, local_window):
    episode_to_metrics = {}
    rows = []
    for episode in sorted(np.unique(episode_ids)):
        raw_episode = raw_all[episode_ids == episode]
        processed_episode = preprocess_wrench_sequence(raw_episode, preprocess_cfg)

        raw_abs = np.abs(raw_episode)
        peak_t, peak_dim = np.unravel_index(np.argmax(raw_abs), raw_abs.shape)
        raw_peak = float(raw_abs[peak_t, peak_dim])
        processed_same_index = float(np.abs(processed_episode[peak_t, peak_dim]))

        local_left = max(0, peak_t - local_window)
        local_right = min(raw_episode.shape[0], peak_t + local_window + 1)
        processed_local_abs = np.abs(processed_episode[local_left:local_right, peak_dim])
        processed_local_peak_offset = int(np.argmax(processed_local_abs))
        processed_local_peak_t = local_left + processed_local_peak_offset
        processed_local_peak = float(processed_local_abs[processed_local_peak_offset])

        processed_global_peak = float(np.abs(processed_episode).max())
        same_index_ratio = processed_same_index / raw_peak if raw_peak > 0 else 1.0
        local_peak_ratio = processed_local_peak / raw_peak if raw_peak > 0 else 1.0
        global_peak_ratio = processed_global_peak / raw_peak if raw_peak > 0 else 1.0

        row = {
            "episode": int(episode),
            "length": int(raw_episode.shape[0]),
            "peak_dim": int(peak_dim),
            "peak_t": int(peak_t),
            "raw_peak": raw_peak,
            "processed_same_index": processed_same_index,
            "processed_local_peak": processed_local_peak,
            "processed_local_peak_t": int(processed_local_peak_t),
            "local_peak_lag": int(processed_local_peak_t - peak_t),
            "processed_global_peak": processed_global_peak,
            "attenuation": raw_peak - processed_same_index,
            "same_index_ratio": same_index_ratio,
            "local_peak_ratio": local_peak_ratio,
            "global_peak_ratio": global_peak_ratio,
        }
        rows.append(row)
        episode_to_metrics[int(episode)] = {
            "raw_episode": raw_episode,
            "processed_episode": processed_episode,
            "metrics": row,
        }

    rows.sort(key=lambda item: (item["attenuation"], item["raw_peak"]), reverse=True)
    return rows, episode_to_metrics


def select_rows(rows, episodes, top_k):
    if episodes:
        episode_set = set(episodes)
        selected = [row for row in rows if row["episode"] in episode_set]
        missing = sorted(episode_set - {row["episode"] for row in selected})
        if missing:
            raise ValueError(f"Episode ids not found: {missing}")
        selected.sort(key=lambda item: episodes.index(item["episode"]))
        return selected
    return rows[:top_k]


def plot_episode(episode_record, output_path: pathlib.Path, peak_window: int):
    raw_episode = episode_record["raw_episode"]
    processed_episode = episode_record["processed_episode"]
    metrics = episode_record["metrics"]

    peak_t = metrics["peak_t"]
    peak_dim = metrics["peak_dim"]
    raw_peak = metrics["raw_peak"]
    local_peak_lag = metrics["local_peak_lag"]

    left = max(0, peak_t - peak_window)
    right = min(raw_episode.shape[0], peak_t + peak_window + 1)
    full_x = np.arange(raw_episode.shape[0])
    zoom_x = np.arange(left, right)
    aligned_zoom_x = zoom_x - local_peak_lag

    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=False)

    axes[0].plot(full_x, raw_episode[:, peak_dim], label="raw", linewidth=1.1, alpha=0.8)
    axes[0].plot(
        full_x,
        processed_episode[:, peak_dim],
        label="processed",
        linewidth=1.3,
        alpha=0.9,
    )
    axes[0].axvline(peak_t, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[0].set_title(
        f"Episode {metrics['episode']} dim {peak_dim} full sequence | "
        f"raw_peak={raw_peak:.3f}, same_idx_ratio={metrics['same_index_ratio']:.3f}, "
        f"local_ratio={metrics['local_peak_ratio']:.3f}, local_lag={local_peak_lag:+d}"
    )
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="best")

    axes[1].plot(zoom_x, raw_episode[left:right, peak_dim], label="raw", linewidth=1.4)
    axes[1].plot(
        zoom_x,
        processed_episode[left:right, peak_dim],
        label="processed (causal timing)",
        linewidth=1.5,
    )
    axes[1].plot(
        aligned_zoom_x,
        processed_episode[left:right, peak_dim],
        label=f"processed (lag compensated {local_peak_lag:+d})",
        linewidth=1.2,
        linestyle="--",
        alpha=0.9,
    )
    axes[1].axvline(peak_t, color="tab:red", linestyle="--", linewidth=1.0, alpha=0.8)
    axes[1].set_title(
        f"Peak neighborhood [{left}, {right}) | raw_peak_t={peak_t}, "
        f"processed_local_peak_t={metrics['processed_local_peak_t']}"
    )
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="best")
    axes[1].set_xlabel("frame")

    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main():
    args = parse_args()
    cfg = OmegaConf.load(args.task_config)
    preprocess_cfg = OmegaConf.to_container(cfg.get("wrench_preprocess"), resolve=True)
    dataset_dir = pathlib.Path(args.dataset_dir)
    output_dir = pathlib.Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_all, episode_ids = load_wrench(dataset_dir)
    rows, episode_to_metrics = build_episode_metrics(
        raw_all=raw_all,
        episode_ids=episode_ids,
        preprocess_cfg=preprocess_cfg,
        local_window=args.local_window,
    )
    selected_rows = select_rows(rows, args.episodes, args.top_k)

    for row in selected_rows:
        episode = row["episode"]
        plot_episode(
            episode_record=episode_to_metrics[episode],
            output_path=output_dir / f"episode_{episode:03d}_dim_{row['peak_dim']}.png",
            peak_window=args.peak_window,
        )

    summary = {
        "task_config": str(args.task_config),
        "dataset_dir": str(dataset_dir),
        "preprocess_cfg": preprocess_cfg,
        "selection": selected_rows,
        "top20_by_attenuation": rows[:20],
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Saved summary to {summary_path}")
    print("Selected episodes:")
    for row in selected_rows:
        print(
            "episode={episode} peak_dim={peak_dim} peak_t={peak_t} raw_peak={raw_peak:.3f} "
            "same_idx_ratio={same_index_ratio:.3f} local_ratio={local_peak_ratio:.3f}".format(
                **row
            )
        )


if __name__ == "__main__":
    main()
