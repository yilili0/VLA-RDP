import torch
import numpy as np
import tqdm
import pathlib
import io
import os
import hashlib
import pickle
import time
import datasets as hf_datasets_lib
import einops
import pyarrow.parquet as pq
import pyarrow as pa
from typing import Dict, Optional
from PIL import Image
from reactive_diffusion_policy.dataset.base_dataset import BaseImageDataset
from reactive_diffusion_policy.model.common.normalizer import LinearNormalizer, SingleFieldLinearNormalizer
from reactive_diffusion_policy.common.normalize_util import get_image_range_normalizer
from reactive_diffusion_policy.common.wrench_preprocess import preprocess_wrench_sequence
from lerobot.datasets.lerobot_dataset import LeRobotDataset

class LeRobotDPDataset(BaseImageDataset):
    def __init__(self,
                 dataset_dir: str = '/mnt/data/yili/data/lerobot/unt/Fold',
                 shape_meta: dict = None,
                 horizon: int = 16,
                 n_obs_steps: int = 2,
                 pad_before: int = 0,
                 pad_after: int = 0,
                 val_ratio: float = 0.0,
                 val_indices: list = None,
                 skip_images: bool = False,
                 preload_to_memory: bool = True,
                 **kwargs):
        super().__init__()
        self.dataset_dir = dataset_dir
        self.shape_meta = shape_meta
        self.horizon = horizon
        self.n_obs_steps = n_obs_steps
        self.val_ratio = val_ratio
        self.skip_images = skip_images
        self.wrench_preprocess_cfg = kwargs.get("wrench_preprocess")

        # 解析 YAML 中的键名（在 load 之前先确定）
        self.rgb_keys = [k for k, v in shape_meta['obs'].items() if v.get('type') == 'rgb']
        self.lowdim_keys = [k for k, v in shape_meta['obs'].items() if v.get('type') == 'low_dim']
        self.extended_lowdim_keys = [k for k, v in shape_meta['extended_obs'].items() if v.get('type') == 'low_dim']
        self.action_key = 'action'

        # -------------------------------------------------------
        # 数据加载策略：优先从 parquet 一次性读入内存，消灭 CPFS 网络 IO
        # -------------------------------------------------------
        all_lowdim_keys_needed = list(set(
            [self.action_key] + self.lowdim_keys + self.extended_lowdim_keys
        ))
        need_images = (not skip_images) and len(self.rgb_keys) > 0
        img_keys = self.rgb_keys if need_images else []

        data_dir = pathlib.Path(dataset_dir) / "data"
        parquet_files = sorted(data_dir.glob("**/*.parquet"))

        if preload_to_memory and parquet_files:
            # 确定低维列
            read_cols_lowdim = all_lowdim_keys_needed + ['frame_index', 'episode_index', 'index']
            sample_schema = pq.read_schema(parquet_files[0])
            all_parquet_cols = sample_schema.names
            cols_to_read_lowdim = [c for c in read_cols_lowdim if c in all_parquet_cols]
            cache_path = self._build_lowdim_cache_path(parquet_files, cols_to_read_lowdim)

            # 优先读取已经落盘的低维缓存，避免每次训练、每个 rank 都重复解析 parquet。
            if cache_path.is_file():
                print(f"[Dataset] 读取低维缓存: {cache_path}")
                with open(cache_path, "rb") as f:
                    payload = pickle.load(f)
                self._lowdim_np = payload["lowdim_np"]
                total_frames = payload["total_frames"]
            else:
                lock_path = cache_path.with_suffix(cache_path.suffix + ".lock")
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                lock_acquired = False
                try:
                    # 注释：首次训练只允许一个进程解析 parquet 并写缓存，其它 rank 等缓存生成完再读。
                    fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.close(fd)
                    lock_acquired = True
                except FileExistsError:
                    lock_acquired = False

                if lock_acquired:
                    try:
                        print(f"[Dataset] 正在将 {len(parquet_files)} 个 parquet 文件的低维数据加载到内存..."
                              f"（首次会解析 parquet，后续优先读取缓存）")
                        tables = []
                        for f in tqdm.tqdm(parquet_files, desc="加载 parquet（低维）"):
                            t = pq.read_table(f, columns=cols_to_read_lowdim)
                            tables.append(t)
                        arrow_table = pa.concat_tables(tables)
                        total_frames = len(arrow_table)

                        # 将低维列转为 python list 存在内存（极快访问，无需磁盘 IO）
                        self._lowdim_np = {}
                        for col in cols_to_read_lowdim:
                            if col in arrow_table.schema.names:
                                self._lowdim_np[col] = arrow_table.column(col).to_pylist()

                        with open(cache_path, "wb") as f:
                            pickle.dump(
                                {
                                    "total_frames": total_frames,
                                    "lowdim_np": self._lowdim_np,
                                },
                                f,
                                protocol=pickle.HIGHEST_PROTOCOL,
                            )
                        print(f"[Dataset] 低维缓存已写入: {cache_path}")
                    finally:
                        if os.path.exists(lock_path):
                            os.remove(lock_path)
                else:
                    print(f"[Dataset] 等待其它进程生成低维缓存: {cache_path}")
                    while not cache_path.is_file():
                        time.sleep(1)
                    with open(cache_path, "rb") as f:
                        payload = pickle.load(f)
                    self._lowdim_np = payload["lowdim_np"]
                    total_frames = payload["total_frames"]

            # 图像不预加载（3相机×17k帧的JPEG bytes占用数GB，容易OOM）
            # 图像走 images_extracted 目录或 HF lerobot_dataset 按需加载
            self._image_bytes = {}

            print(f"[Dataset] 内存加载完成：{total_frames} 帧，"
                  f"低维列 {list(self._lowdim_np.keys())}")

            self._preloaded = True
            self._total_frames = total_frames
            # 图像需要 HF 数据集（按需读 parquet 中的图像列）
            self.lerobot_dataset = LeRobotDataset(self.dataset_dir)

        else:
            # 回退到原有 HuggingFace 懒加载方式（慢，依赖 CPFS）
            print("[Dataset] 使用懒加载模式（未预加载到内存）")
            self._preloaded = False
            self.lerobot_dataset = LeRobotDataset(self.dataset_dir)
            hf_ds = self.lerobot_dataset.hf_dataset
            img_cols = [c for c, f in hf_ds.features.items() if isinstance(f, hf_datasets_lib.Image)]
            self._lowdim_hf = hf_ds.remove_columns(img_cols) if img_cols else hf_ds
            self._total_frames = len(self.lerobot_dataset)
            self._lowdim_np = {}
            self._image_bytes = {}

        # 根据 val_ratio 划分训练/验证索引
        total = max(0, self._total_frames - self.horizon)
        if val_indices is not None:
            self._indices = val_indices
            self._train_indices = val_indices
            self._val_indices = val_indices
        elif val_ratio > 0.0:
            n_val = max(1, int(total * val_ratio))
            self._train_indices = list(range(0, total - n_val))
            self._val_indices = list(range(total - n_val, total))
            self._indices = self._train_indices
        else:
            self._indices = list(range(total))
            self._train_indices = self._indices
            self._val_indices = self._indices

        # 预提取图像目录（优先使用；与内存预加载不冲突）
        images_dir = pathlib.Path(dataset_dir) / "images_extracted"
        self._use_image_cache = (
            images_dir.is_dir()
            and bool(self.rgb_keys)
            and all((images_dir / key).is_dir() for key in self.rgb_keys)
        )
        if self._use_image_cache:
            self._image_cache_dirs = {key: images_dir / key for key in self.rgb_keys}
            print(f"[Dataset] 使用预提取图像目录: {images_dir}")
        else:
            self._image_cache_dirs = {}

    def _build_lowdim_cache_path(self, parquet_files, cols_to_read_lowdim) -> pathlib.Path:
        cache_dir = pathlib.Path(self.dataset_dir) / ".rdp_cache"
        # 注释：把数据文件路径/大小/修改时间纳入 key，数据变更后会自动失效并重建缓存。
        hasher = hashlib.md5()
        hasher.update(str(self.dataset_dir).encode("utf-8"))
        hasher.update(",".join(sorted(cols_to_read_lowdim)).encode("utf-8"))
        for path in parquet_files:
            stat = path.stat()
            hasher.update(str(path).encode("utf-8"))
            hasher.update(str(stat.st_size).encode("utf-8"))
            hasher.update(str(int(stat.st_mtime)).encode("utf-8"))
        cache_name = f"lowdim_{hasher.hexdigest()[:16]}.pkl"
        return cache_dir / cache_name

    def _get_lowdim_frame(self, idx: int) -> dict:
        """从内存缓存或 HF 数据集取第 idx 帧的低维数据，返回 {col: tensor}。"""
        if self._preloaded:
            result = {}
            for col, arr in self._lowdim_np.items():
                val = arr[idx]
                if isinstance(val, list):
                    result[col] = torch.tensor(val, dtype=torch.float32)
                elif isinstance(val, (int, float)):
                    result[col] = torch.tensor([val], dtype=torch.float32)
                else:
                    result[col] = torch.tensor(val, dtype=torch.float32)
            return result
        else:
            return self._lowdim_hf[idx]

    def _get_image_tensor(self, key: str, idx: int) -> torch.Tensor:
        """获取图像 tensor [C, H, W] float32（0~1）。优先走预提取目录，否则 parquet。"""
        if self._use_image_cache:
            img_path = self._image_cache_dirs[key] / f"{idx:06d}.jpg"
            img = Image.open(img_path).convert('RGB')
            arr = np.array(img, dtype=np.uint8)
            return torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0
        else:
            frame = self.lerobot_dataset[idx]
            return frame[key].detach().float()

    def _build_sequence_sample(self, idx: int, include_images: bool) -> Dict[str, torch.Tensor]:
        active_rgb_keys = self.rgb_keys if include_images else []
        obs_dict = {k: [] for k in active_rgb_keys + self.lowdim_keys}
        extended_obs_dict = {k: [] for k in self.extended_lowdim_keys}
        action_seq = []

        for i in range(self.horizon):
            current_idx = min(idx + i, self._total_frames - 1)
            frame = self._get_lowdim_frame(current_idx)

            if i < self.n_obs_steps and include_images:
                for key in active_rgb_keys:
                    obs_dict[key].append(self._get_image_tensor(key, current_idx))

            if i < self.n_obs_steps:
                for key in self.lowdim_keys:
                    v = frame[key]
                    obs_dict[key].append(
                        v.detach().float().flatten()
                        if hasattr(v, "detach")
                        else torch.tensor(v, dtype=torch.float32).flatten()
                    )

            av = frame[self.action_key]
            action_seq.append(
                av.detach().float().flatten()
                if hasattr(av, "detach")
                else torch.tensor(av, dtype=torch.float32).flatten()
            )

            for key in self.extended_lowdim_keys:
                if key not in frame:
                    raise KeyError(f"Missing key '{key}' in frame. Available: {list(frame.keys())}")
                val = frame[key]
                extended_obs_dict[key].append(
                    val.detach().float().flatten()
                    if hasattr(val, "detach")
                    else torch.tensor(val, dtype=torch.float32).flatten()
                )

        for key in list(extended_obs_dict.keys()):
            extended_obs_dict[key] = torch.stack(extended_obs_dict[key])

        if (
            self.wrench_preprocess_cfg
            and self.wrench_preprocess_cfg.get("enabled", False)
            and "wrench" in extended_obs_dict
        ):
            extended_obs_dict["wrench"] = preprocess_wrench_sequence(
                extended_obs_dict["wrench"], self.wrench_preprocess_cfg
            )

        return {
            "obs": {k: torch.stack(v) for k, v in obs_dict.items()},
            "action": torch.stack(action_seq),
            "extended_obs": extended_obs_dict,
        }

    def get_normalizer(self, at=None, use_latent_action_before_vq: bool = False, **kwargs) -> LinearNormalizer:
        normalizer = LinearNormalizer()

        all_lowdim_keys = list(set(self.lowdim_keys + self.extended_lowdim_keys))

        data_cache = {self.action_key: []}
        for key in all_lowdim_keys:
            data_cache[key] = []

        # 从内存缓存计算归一化参数（内存预加载后无网络 IO）
        sample_stride = 10
        for i in tqdm.tqdm(range(0, len(self), sample_stride), desc="计算归一化参数"):
            data = self._build_sequence_sample(self._indices[i], include_images=False)
            act = data["action"]
            data_cache[self.action_key].append(
                act.reshape(-1, act.shape[-1]).cpu().numpy()
            )
            for key in all_lowdim_keys:
                if key in data["obs"]:
                    v = data["obs"][key]
                    data_cache[key].append(v.reshape(-1, v.shape[-1]).cpu().numpy())
                elif key in data["extended_obs"]:
                    v = data["extended_obs"][key]
                    data_cache[key].append(v.reshape(-1, v.shape[-1]).cpu().numpy())

        normalizer['action'] = SingleFieldLinearNormalizer.create_fit(
            np.concatenate(data_cache[self.action_key], axis=0)
        )
        for key in all_lowdim_keys:
            normalizer[key] = SingleFieldLinearNormalizer.create_fit(
                np.concatenate(data_cache[key], axis=0)
            )

        for key in self.rgb_keys:
            normalizer[key] = get_image_range_normalizer()

        # 若提供了 VAE（at），则额外计算 latent_action 的归一化参数
        # （Latent Diffusion Policy 的 compute_loss 需要此项）
        # 迭代完整数据集项（每项包含 horizon 步的 action 序列 [T, A]）
        if at is not None:
            action_normalizer = normalizer['action']
            latent_action_all = []
            at.eval()
            stride = max(1, len(self) // 500)  # 最多采样 500 个样本以控制时间
            with torch.no_grad():
                for i in tqdm.tqdm(range(0, len(self), stride), desc="计算 latent_action 归一化参数"):
                    data = self._build_sequence_sample(self._indices[i], include_images=False)
                    # data['action'] 形状: [horizon, action_dim]
                    action = data['action'].float().unsqueeze(0).to(at.device)  # [1, T, A]
                    naction = action_normalizer.normalize(action)
                    latent = at.encoder(at.preprocess(naction / at.act_scale))
                    if at.use_vq:
                        if not use_latent_action_before_vq:
                            latent, _, _ = at.quant_state_with_vq(latent)
                    else:
                        latent, _ = at.quant_state_without_vq(latent, sample=False)
                    if at.use_conv_encoder:
                        latent = einops.rearrange(latent, 'N (T A) -> N T A', T=at.downsampled_input_h)
                    else:
                        latent = einops.rearrange(latent, 'N (T A) -> N T A', T=1)
                    latent_action_all.append(latent[0].cpu().detach().numpy())

            latent_action_all = np.concatenate(latent_action_all, axis=0)
            normalizer['latent_action'] = SingleFieldLinearNormalizer.create_fit(latent_action_all)

        return normalizer

    def get_all_actions(self) -> torch.Tensor:
        return torch.zeros((1, self.shape_meta['action']['shape'][0]))

    def get_validation_dataset(self):
        if self.val_ratio <= 0.0:
            return self
        val_ds = LeRobotDPDataset(
            dataset_dir=self.dataset_dir,
            shape_meta=self.shape_meta,
            horizon=self.horizon,
            n_obs_steps=self.n_obs_steps,
            val_ratio=0.0,
            val_indices=self._val_indices,
            skip_images=self.skip_images,
            wrench_preprocess=self.wrench_preprocess_cfg,
        )
        return val_ds

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        idx = self._indices[idx]
        data = self._build_sequence_sample(idx, include_images=not self.skip_images)
        return data
