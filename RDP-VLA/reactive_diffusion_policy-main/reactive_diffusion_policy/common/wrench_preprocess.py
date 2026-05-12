from typing import Any, Mapping, Optional

import numpy as np
import torch
from scipy.signal import lfilter, lfilter_zi


def is_wrench_key(key: str, preprocess_cfg: Optional[Mapping[str, Any]] = None) -> bool:
    if preprocess_cfg is None:
        return "wrench" in key.lower()

    configured_keys = preprocess_cfg.get("keys")
    if configured_keys is not None:
        return key in configured_keys

    match_substring = preprocess_cfg.get("match_substring", True)
    return match_substring and ("wrench" in key.lower())


def preprocess_wrench_sequence(
    values: Any, preprocess_cfg: Optional[Mapping[str, Any]] = None
):
    if preprocess_cfg is None or not preprocess_cfg.get("enabled", False):
        return values

    if not isinstance(values, (np.ndarray, torch.Tensor)):
        raise TypeError(f"Unsupported wrench container type: {type(values)!r}")

    is_tensor = torch.is_tensor(values)
    if is_tensor:
        device = values.device
        dtype = values.dtype
        np_values = values.detach().cpu().numpy()
    else:
        np_values = np.asarray(values)

    if np_values.ndim < 2:
        raise ValueError(
            f"Wrench preprocessing expects at least 2 dims [T, D], got shape {np_values.shape}"
        )

    work = np_values.astype(np.float32, copy=True)
    sequence_view, restore_shape = _as_sequence_batch(work)
    feature_dim = sequence_view.shape[-1]

    if preprocess_cfg.get("subtract_initial_bias", False):
        bias_frames = max(1, int(preprocess_cfg.get("bias_frames", 1) or 1))
        bias = sequence_view[:, : min(sequence_view.shape[1], bias_frames), :].mean(axis=1, keepdims=True)
        sequence_view = sequence_view - bias

    outlier_clip_value = _resolve_limit(
        preprocess_cfg.get("outlier_clip_value"), feature_dim
    )
    if outlier_clip_value is not None:
        sequence_view = np.clip(sequence_view, -outlier_clip_value, outlier_clip_value)

    moving_average_window = int(preprocess_cfg.get("moving_average_window", 1) or 1)
    if moving_average_window > 1:
        sequence_view = _apply_causal_moving_average(sequence_view, moving_average_window)

    ewma_alpha = preprocess_cfg.get("ewma_alpha")
    if ewma_alpha is not None:
        ewma_alpha = float(ewma_alpha)
        if not 0.0 < ewma_alpha <= 1.0:
            raise ValueError(f"ewma_alpha must be in (0, 1], got {ewma_alpha}")
        sequence_view = _apply_ewma(sequence_view, ewma_alpha)

    delta_clip_value = _resolve_limit(preprocess_cfg.get("delta_clip_value"), feature_dim)
    if delta_clip_value is not None:
        for idx in range(1, sequence_view.shape[1]):
            delta = sequence_view[:, idx, :] - sequence_view[:, idx - 1, :]
            delta = np.clip(delta, -delta_clip_value, delta_clip_value)
            sequence_view[:, idx, :] = sequence_view[:, idx - 1, :] + delta

    clip_value = _resolve_limit(preprocess_cfg.get("clip_value"), feature_dim)
    if clip_value is not None:
        sequence_view = np.clip(sequence_view, -clip_value, clip_value)

    processed = restore_shape(sequence_view)
    if is_tensor:
        return torch.as_tensor(processed, dtype=dtype, device=device)
    return processed.astype(np_values.dtype, copy=False)


def get_wrench_history_length(
    preprocess_cfg: Optional[Mapping[str, Any]], requested_steps: int
) -> int:
    required_steps = max(1, int(requested_steps))
    if preprocess_cfg is None or not preprocess_cfg.get("enabled", False):
        return required_steps

    if preprocess_cfg.get("subtract_initial_bias", False):
        bias_frames = max(1, int(preprocess_cfg.get("bias_frames", 1) or 1))
        required_steps = max(required_steps, bias_frames)

    moving_average_window = int(preprocess_cfg.get("moving_average_window", 1) or 1)
    required_steps = max(required_steps, moving_average_window)

    ewma_alpha = preprocess_cfg.get("ewma_alpha")
    if ewma_alpha is not None:
        ewma_warmup_steps = preprocess_cfg.get("ewma_warmup_steps")
        if ewma_warmup_steps is None:
            ewma_warmup_steps = int(np.ceil(5.0 / float(ewma_alpha)))
        required_steps = max(required_steps, int(ewma_warmup_steps))

    return required_steps


def _resolve_limit(limit: Any, feature_dim: int):
    if limit is None:
        return None
    if np.isscalar(limit):
        return np.full((feature_dim,), float(limit), dtype=np.float32)

    values = np.asarray(limit, dtype=np.float32)
    if values.shape != (feature_dim,):
        raise ValueError(
            f"Expected per-dimension limit of shape {(feature_dim,)}, got {values.shape}"
        )
    return values


def _as_sequence_batch(values: np.ndarray):
    if values.ndim == 2:
        return values[None, ...], lambda arr: arr[0]
    if values.ndim == 3:
        return values, lambda arr: arr

    original_shape = values.shape
    reshaped = values.reshape(-1, values.shape[-2], values.shape[-1])
    return reshaped, lambda arr: arr.reshape(original_shape)


def _apply_causal_moving_average(values: np.ndarray, window: int) -> np.ndarray:
    kernel = np.ones(window, dtype=np.float32)
    numerator = lfilter(kernel, [1.0], values, axis=1)
    denominator = lfilter(
        kernel, [1.0], np.ones((1, values.shape[1], 1), dtype=np.float32), axis=1
    )
    return (numerator / denominator).astype(values.dtype, copy=False)


def _apply_ewma(values: np.ndarray, alpha: float) -> np.ndarray:
    b = np.array([alpha], dtype=np.float32)
    a = np.array([1.0, -(1.0 - alpha)], dtype=np.float32)
    zi = lfilter_zi(b, a).astype(np.float32)[:, None, None] * values[:, :1, :]
    filtered, _ = lfilter(b, a, values, axis=1, zi=zi)
    return filtered.astype(values.dtype, copy=False)
