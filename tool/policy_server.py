#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
独立版云端策略服务。

特点：
1. 与 Physical-Intelligence/openpi 的 WebsocketPolicyServer / WebsocketClientPolicy 使用相同的
   msgpack+numpy 编码（见 openpi_client.msgpack_numpy），可与 genie_client.py 的
   WebsocketClientPolicy 互通；此前若使用 PyPI 的 msgpack-numpy 包则与客户端不兼容。
2. 连接建立后先发送一帧 metadata；随后每帧为观测 dict -> 返回动作等字段。
3. 默认 mock：将当前 state 重复 chunk_size 次作为动作。

依赖：
    pip install websockets msgpack numpy

云服务器运行示例：
    python policy_server.py --host 0.0.0.0 --port 8003
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import http
import logging
import time
from typing import Any

import msgpack
import numpy as np
import websockets
from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request


RDP_STATE_DIM = 16
RDP_WRENCH_DIM = 12
RDP_ACTION_DIM = 16
DEFAULT_CHUNK_SIZE = 10
REQUIRED_CAMERA_KEYS = ("top_head", "hand_left", "hand_right")


# --- OpenPI 兼容的 numpy msgpack（与 openpi_client/msgpack_numpy.py 一致，避免与 PyPI msgpack-numpy 混用）


def _openpi_pack_array(obj: Any) -> Any:
    if (isinstance(obj, (np.ndarray, np.generic))) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _openpi_unpack_array(obj: Any) -> Any:
    if isinstance(obj, dict) and b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"],
            dtype=np.dtype(obj[b"dtype"]),
            shape=obj[b"shape"],
        )
    if isinstance(obj, dict) and b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


_OpenpiPacker = functools.partial(msgpack.Packer, default=_openpi_pack_array)


def unpack_msgpack(payload: bytes) -> dict[str, Any]:
    """解码客户端观测（与 WebsocketClientPolicy 发送格式一致）。"""
    obj = msgpack.unpackb(
        payload,
        object_hook=_openpi_unpack_array,
        raw=False,
        strict_map_key=False,
    )
    if not isinstance(obj, dict):
        raise TypeError(f"请求体必须是 dict，实际为 {type(obj).__name__}")
    return obj


def _health_check(connection: ServerConnection, request: Request) -> Any:
    """与 openpi serving 一致，避免裸 TCP/HTTP 探测刷 InvalidMessage 日志。"""
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


def as_vector(value: Any, name: str, expected_dim: int) -> np.ndarray:
    """校验并转成一维 float32 向量。"""
    if value is None:
        raise KeyError(f"缺少字段: {name}")
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.shape[0] != expected_dim:
        raise ValueError(f"{name} 维度错误，期望 {expected_dim}，实际为 {arr.shape[0]}")
    return arr


def validate_image(value: Any, name: str) -> np.ndarray:
    """校验图像是 HxWx3。"""
    if value is None:
        raise KeyError(f"缺少字段: {name}")
    arr = np.asarray(value)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        raise ValueError(f"{name} 图像格式错误，期望 HxWx3，实际为 {tuple(arr.shape)}")
    if arr.size == 0:
        raise ValueError(f"{name} 图像为空")
    return arr


def validate_observation(obs: dict[str, Any], require_cameras: bool) -> None:
    """校验客户端请求字段。"""
    as_vector(obs.get("state"), "state", RDP_STATE_DIM)
    as_vector(obs.get("wrench"), "wrench", RDP_WRENCH_DIM)

    if not require_cameras:
        return

    for key in REQUIRED_CAMERA_KEYS:
        validate_image(obs.get(key), key)


class PolicyModel:
    """
    模型推理入口。

    你后续只需要替换：
    1. __init__ 中的模型加载逻辑
    2. infer() 中的真实推理逻辑
    """

    def __init__(self, chunk_size: int) -> None:
        self.chunk_size = chunk_size
        logging.info("开始初始化策略模型...")
        # TODO: 在这里加载真实模型与权重
        # 例如：
        # self.model = load_model(...)
        # self.model.eval()
        logging.info("策略模型初始化完成，当前使用安全 mock 推理。")

    def infer(self, obs_dict: dict[str, Any]) -> np.ndarray:
        """
        默认 mock 策略：
        直接把当前 state 复制 chunk_size 次作为动作。

        对你当前 genie_client_yl.py 来说，这比返回全零动作更稳妥，
        因为 16 维动作本身就是末端位姿加夹爪信号。
        """
        state = as_vector(obs_dict.get("state"), "state", RDP_STATE_DIM)
        actions = np.repeat(state[None, :], self.chunk_size, axis=0).astype(np.float32)
        if actions.shape != (self.chunk_size, RDP_ACTION_DIM):
            raise ValueError(
                f"动作输出维度错误，期望 {(self.chunk_size, RDP_ACTION_DIM)}，实际为 {actions.shape}"
            )
        return actions


async def handle_client(
    websocket: ServerConnection,
    model: PolicyModel,
    require_cameras: bool,
) -> None:
    """处理一个客户端连接。"""
    client_addr = websocket.remote_address
    logging.info("客户端已连接: %s", client_addr)

    packer = _OpenpiPacker()

    metadata = {
        "server_name": "standalone_cloud_policy_server",
        "protocol": "openpi_websocket_msgpack_numpy",
        "action_key": "actions",
        "state_dim": RDP_STATE_DIM,
        "wrench_dim": RDP_WRENCH_DIM,
        "action_dim": RDP_ACTION_DIM,
        "chunk_size": model.chunk_size,
        "required_cameras": list(REQUIRED_CAMERA_KEYS) if require_cameras else [],
        "note": "first frame is metadata; subsequent frames are inference responses",
    }

    await websocket.send(packer.pack(metadata))

    prev_total_s: float | None = None
    try:
        async for message in websocket:
            loop_start = time.monotonic()

            if isinstance(message, str):
                response = {"error": "服务端期望接收二进制 msgpack，而不是文本帧"}
                await websocket.send(packer.pack(response))
                continue

            try:
                obs = unpack_msgpack(message)
                validate_observation(obs, require_cameras=require_cameras)

                infer_t0 = time.monotonic()
                actions = await asyncio.to_thread(model.infer, obs)
                infer_ms = (time.monotonic() - infer_t0) * 1000.0

                # 与 openpi WebsocketPolicyServer 一致；policy_timing 供 genie_client 读取 infer_ms
                server_timing: dict[str, float] = {"infer_ms": infer_ms}
                if prev_total_s is not None:
                    server_timing["prev_total_ms"] = prev_total_s * 1000.0
                response = {
                    "actions": actions,
                    "server_timing": server_timing,
                    "policy_timing": {"infer_ms": int(infer_ms)},
                }
            except Exception as exc:  # noqa: BLE001
                logging.exception("处理请求失败")
                response = {"error": f"{type(exc).__name__}: {exc}"}

            await websocket.send(packer.pack(response))
            prev_total_s = time.monotonic() - loop_start

    except ConnectionClosed:
        logging.info("客户端断开连接: %s", client_addr)
    except Exception:  # noqa: BLE001
        logging.exception("会话异常终止: %s", client_addr)


async def main_async(args: argparse.Namespace) -> None:
    model = PolicyModel(chunk_size=args.chunk_size)

    async def ws_handler(websocket: websockets.WebSocketServerProtocol) -> None:
        await handle_client(
            websocket,
            model=model,
            require_cameras=not args.no_require_cameras,
        )

    try:
        async with websockets.serve(
            ws_handler,
            args.host,
            args.port,
            max_size=None,
            compression=None,
            ping_interval=20,
            ping_timeout=20,
        ):
            logging.info("服务端已启动，正在监听 ws://%s:%d", args.host, args.port)
            await asyncio.Future()
    except OSError as exc:
        logging.error("服务端启动失败，无法绑定 ws://%s:%d: %s", args.host, args.port, exc)
        raise
    finally:
        logging.info("服务端已退出")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Standalone cloud websocket policy server")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址，云服务器建议 0.0.0.0")
    parser.add_argument("--port", type=int, default=8003, help="监听端口，需与客户端保持一致")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE, help="每次返回动作步数")
    parser.add_argument(
        "--no-require-cameras",
        action="store_true",
        help="关闭 top_head/hand_left/hand_right 三路图像校验",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
