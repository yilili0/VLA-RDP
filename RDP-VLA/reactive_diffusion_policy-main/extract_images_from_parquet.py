"""
把 lerobot parquet 里嵌入的 JPEG bytes 全部提取成独立文件。
提取后图像路径格式：
  {dataset_dir}/images_extracted/{camera_key}/{global_index:06d}.jpg

运行方式：
  python extract_images_from_parquet.py --dataset_dir /mnt/data/yili/data/lerobot/unt/Fold
"""

import argparse
import os
import glob
import io
from concurrent.futures import ThreadPoolExecutor, as_completed

import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

CAMERA_KEYS = ["top_head", "hand_left", "hand_right"]


def process_row(out_dirs, row, global_index):
    for cam in CAMERA_KEYS:
        img_bytes = row[cam]["bytes"]
        if img_bytes is None:
            continue
        out_path = os.path.join(out_dirs[cam], f"{global_index:06d}.jpg")
        if os.path.exists(out_path):
            continue
        with open(out_path, "wb") as f:
            f.write(bytes(img_bytes))


def extract_parquet_file(parquet_path, out_dirs):
    table = pq.read_table(parquet_path)
    records = table.to_pydict()
    n_rows = len(records["index"])

    tasks = []
    rows = [{cam: {"bytes": records[cam][i]["bytes"]} for cam in CAMERA_KEYS}
            for i in range(n_rows)]
    indices = [records["index"][i] for i in range(n_rows)]
    return rows, indices


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default="/mnt/data/yili/data/lerobot/unt/Fold")
    parser.add_argument("--num_workers", type=int, default=16)
    args = parser.parse_args()

    out_dirs = {}
    for cam in CAMERA_KEYS:
        d = os.path.join(args.dataset_dir, "images_extracted", cam)
        os.makedirs(d, exist_ok=True)
        out_dirs[cam] = d

    parquet_files = sorted(glob.glob(
        os.path.join(args.dataset_dir, "data", "**", "*.parquet"), recursive=True
    ))
    print(f"找到 {len(parquet_files)} 个 parquet 文件，开始提取...")

    all_rows = []
    all_indices = []
    for pf in tqdm(parquet_files, desc="读取 parquet"):
        rows, indices = extract_parquet_file(pf, out_dirs)
        all_rows.extend(rows)
        all_indices.extend(indices)

    print(f"共 {len(all_rows)} 帧，开始写图像文件...")

    with ThreadPoolExecutor(max_workers=args.num_workers) as executor:
        futures = {
            executor.submit(process_row, out_dirs, row, idx): idx
            for row, idx in zip(all_rows, all_indices)
        }
        for f in tqdm(as_completed(futures), total=len(futures), desc="写图像"):
            f.result()

    print("提取完成！")
    for cam in CAMERA_KEYS:
        n = len(os.listdir(out_dirs[cam]))
        print(f"  {cam}: {n} 张图像 -> {out_dirs[cam]}")


if __name__ == "__main__":
    main()
