"""SwiftWAM real-time async TCP policy server for Galbot G1 (46D state -> 35D action).

Speaks the exact ``SANAROBT`` binary TCP protocol (compatible with both
``deploy.galbot_g1.client`` and ``sana_robot.deploy.galbot_g1.client``) while preserving
100% parity with SwiftWAM's training and offline evaluation pipeline:

  1. Receives native-resolution RGB/JPEG frames (head_left 384x480, left_arm/right_arm 192x256)
     and resizes on the server with ``swiftwam.render_robotwin.to256`` (``cv2.INTER_AREA``).
  2. Passes raw physical 46D state and 35D actions straight through (no gripper closedness
     re-mapping), sanitizing finiteness and clamping gripper width to ``[0.0, 0.1] m``.
  3. Runs a single serialized CUDA worker thread so ``push_frame()`` returns immediately (<1 ms
     TCP ACK) and drives SwiftWAM's 15 Hz (``video_frame_stride=2``) rolling world model cleanly.
  4. Decouples 15 Hz WM rolling from Flow-IDM chunk generation (every ``n_action_steps = P``
     control steps) with ``async_delay_steps = d`` (``P + d <= 16``), and truly splits
     SwiftWAM-Async (``idm_stale="obs"``): ``rolling_pre + Flow-IDM`` resolves ``next_plan()``
     immediately while ``roll_commit()`` updates the rolling WM cache afterward on the worker.
  5. Optional raised-cosine chunk-boundary cross-fade over overlapping timestamps eliminates
     stochastic Flow-IDM chunk-switch impulses on the physical robot.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import gc
import json
import logging
import math
from pathlib import Path
import socket
import sys
import time
import traceback
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deploy.galbot_g1.protocol import (  # noqa: E402
    EXPECTED_CAMERAS_GALBOT_G1,
    EXPECTED_COMMAND_FIELDS_35,
    EXPECTED_STATE_FIELDS_46,
    decode_camera_array,
    receive_message,
    send_message,
)
from swiftwam import idm as sw_idm  # noqa: E402
from swiftwam.policy import Policy, policy_args  # noqa: E402
from swiftwam.render_robotwin import to256  # noqa: E402

logger = logging.getLogger("swiftwam_g1_server")

CAMERA_ORDER: tuple[str, str, str] = ("head_left", "left_arm", "right_arm")
DEFAULT_RUN_DIR = Path("/mnt/data3/jiangxirui/train_outputs/swiftwam_move_packages_apart_156_5")
DEFAULT_DATA_ROOT = Path("/mnt/data3/jiangxirui/datasets/swiftwam_roots/move_the_packages_apart_156_5")

# Wire camera resolution presets (all downsampled by client via cv2.INTER_AREA):
#   - native  : 384x480 + 2x 192x256 (~83 KB @ JPEG q=92; LAN / high-bandwidth)
#   - 256     : 3x 256x256           (~35 KB @ JPEG q=70)
#   - 224     : 3x 224x224           (~25 KB @ JPEG q=65; native DINOv2-S input size)
#   - compact : head 224x224 + wrists 160x160 (~19 KB @ JPEG q=65, ~14 KB @ WebP q=65; best for WAN SSH tunnels!)
WIRE_SIZE_PRESETS: dict[str, dict[str, list[int]]] = {
    "native": {"head_left": [384, 480], "left_arm": [192, 256], "right_arm": [192, 256]},
    "256": {"head_left": [256, 256], "left_arm": [256, 256], "right_arm": [256, 256]},
    "224": {"head_left": [224, 224], "left_arm": [224, 224], "right_arm": [224, 224]},
    "compact": {"head_left": [224, 224], "left_arm": [160, 160], "right_arm": [160, 160]},
}

# Named real-time profiles calibrated from RTX 6000D + WAN SSH tunnel measurements with 3-seed Flow-IDM:
#   - wan          : stride=4 (7.5Hz), compact wire (~19KB -> ~145 KB/s), P=8, d=4, fsteps=4, rolling+repeat_odd
#   - wan_scratch4 : stride=4 (7.5Hz), compact wire (~19KB -> ~145 KB/s), P=8, d=8 (267ms lookahead!), fsteps=4, scratch4
#   - fast         : stride=2 (15Hz),  224 wire (~25KB), P=6, d=4, fsteps=4, blend=3 (LAN / fast tunnel)
#   - smooth       : stride=2 (15Hz),  native wire (~83KB), P=8, d=4, fsteps=10, blend=3 (LAN)
#   - sync         : stride=2 (15Hz),  native wire, P=8, d=0, fsteps=10, blend=3 (blocking debug mode)
PROFILES: dict[str, dict[str, Any]] = {
    "wan": {
        "video_frame_stride": 4,
        "n_action_steps": 8,
        "async_delay_steps": 4,
        "fsteps": 4,
        "blend_steps": 3,
        "idm_stale": "obs",
        "wire_size": "compact",
        "wm_mode": "rolling",
    },
    "wan_scratch4": {
        "video_frame_stride": 4,
        "n_action_steps": 8,
        "async_delay_steps": 8,
        "fsteps": 4,
        "blend_steps": 3,
        "idm_stale": "",
        "wire_size": "compact",
        "wm_mode": "scratch4",
    },
    "fast": {
        "video_frame_stride": 2,
        "n_action_steps": 6,
        "async_delay_steps": 4,
        "fsteps": 4,
        "blend_steps": 3,
        "idm_stale": "obs",
        "wire_size": "224",
        "wm_mode": "rolling",
    },
    "smooth": {
        "video_frame_stride": 2,
        "n_action_steps": 8,
        "async_delay_steps": 4,
        "fsteps": 10,
        "blend_steps": 3,
        "idm_stale": "obs",
        "wire_size": "native",
        "wm_mode": "rolling",
    },
    "sync": {
        "video_frame_stride": 2,
        "n_action_steps": 8,
        "async_delay_steps": 0,
        "fsteps": 10,
        "blend_steps": 3,
        "idm_stale": "",
        "wire_size": "native",
        "wm_mode": "rolling",
    },
}


@dataclass
class ChunkPlan:
    index: int
    commands: np.ndarray  # float32 [n, 35]
    generate_ms: float
    commit_ms: float = 0.0


def sanitize_action_chunk(acts: np.ndarray, *, max_abs_wz: float = 0.65) -> np.ndarray:
    """Validate finiteness and clamp physical actuator bounds on a ``(T, 35)`` chunk."""
    arr = np.asarray(acts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] != 35:
        raise ValueError(f"Expected action chunk shape (T, 35), got {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("SwiftWAM predicted non-finite (NaN/Inf) actions")
    out = arr.copy()
    # Physical gripper opening width in meters [0.0, 0.1].
    out[:, 7] = np.clip(out[:, 7], 0.0, 0.10)
    out[:, 15] = np.clip(out[:, 15], 0.0, 0.10)
    if max_abs_wz > 0.0:
        out[:, 34] = np.clip(out[:, 34], -float(max_abs_wz), float(max_abs_wz))
    return out


def crossfade_overlapping_chunk(
    cur_full: np.ndarray,
    prev_full: np.ndarray | None,
    *,
    n_action_steps: int,
    async_delay_steps: int,
    blend_steps: int,
) -> np.ndarray:
    """Blend the start of ``cur_full[d : d + P]`` with timestamp-aligned ``prev_full[P + d :]``.

    Chunk ``k-1`` covers timestamps ``[(k-1)P .. (k-1)P + 15]`` and was executed through
    ``(k-1)P + P + d - 1 = kP + d - 1``. Chunk ``k`` covers ``[kP .. kP + 15]`` and starts
    executing at ``kP + d`` (row ``d`` of ``cur_full``), which aligns exactly with row ``P + d``
    of ``prev_full``. A raised-cosine fade over ``B`` steps removes boundary impulses without
    adding temporal-ensemble lag.
    """
    if prev_full is None or blend_steps <= 0:
        return cur_full
    prev_start = int(n_action_steps) + int(async_delay_steps)
    cur_start = int(async_delay_steps)
    avail = min(int(blend_steps), int(n_action_steps), len(prev_full) - prev_start, len(cur_full) - cur_start)
    if avail <= 0:
        return cur_full

    out = cur_full.copy()
    for j in range(avail):
        w_new = 0.5 * (1.0 - math.cos(math.pi * float(j + 1) / float(avail + 1)))
        out[cur_start + j] = (1.0 - w_new) * prev_full[prev_start + j] + w_new * cur_full[cur_start + j]
    return out


class SwiftWAMGalbotRunner:
    """Single-worker CUDA execution engine driving ``swiftwam.policy.Policy`` for Galbot G1."""

    def __init__(
        self,
        pol: Policy,
        *,
        fps: float = 30.0,
        video_frame_stride: int = 2,
        n_action_steps: int = 6,
        async_delay_steps: int = 4,
        blend_steps: int = 3,
        max_abs_wz: float = 0.65,
        wm_mode: str = "rolling",
        wire_cameras: dict[str, list[int]] | None = None,
        task_lookup: dict[str, int] | None = None,
    ) -> None:
        if video_frame_stride not in (2, 4):
            raise ValueError(f"SwiftWAM supports video_frame_stride in (2, 4), got {video_frame_stride}")
        if wm_mode not in ("rolling", "scratch4"):
            raise ValueError(f"wm_mode must be 'rolling' or 'scratch4', got {wm_mode!r}")
        horizon = int(2 * pol.na.H)
        if n_action_steps <= 0 or n_action_steps % video_frame_stride != 0:
            raise ValueError(f"n_action_steps ({n_action_steps}) must be a positive multiple of stride ({video_frame_stride})")
        if async_delay_steps < 0 or async_delay_steps % 2 != 0:
            raise ValueError(f"async_delay_steps ({async_delay_steps}) must be a non-negative even integer")
        if n_action_steps + async_delay_steps > horizon:
            raise ValueError(
                f"n_action_steps ({n_action_steps}) + async_delay_steps ({async_delay_steps}) "
                f"exceeds SwiftWAM IDM horizon ({horizon})"
            )

        self.pol = pol
        self.dev = pol.dev
        self.fps = float(fps)
        self.stride = int(video_frame_stride)
        self.wm_substeps = self.stride // 2  # 1 for stride=2 (15Hz), 2 for stride=4 (7.5Hz -> repeat odd step)
        self.n_action_steps = int(n_action_steps)
        self.async_delay_steps = int(async_delay_steps)
        self.blend_steps = int(blend_steps)
        self.max_abs_wz = float(max_abs_wz)
        self.wm_mode = str(wm_mode)
        self.wire_cameras = (
            {cam: list(hw) for cam, hw in wire_cameras.items()}
            if wire_cameras is not None
            else {cam: list(hw) for cam, hw in EXPECTED_CAMERAS_GALBOT_G1.items()}
        )
        self.horizon = horizon

        # Map canonical training instructions directly to pre-encoded table rows (avoids loading Flan-T5).
        self._task_lookup: dict[str, int] = dict(task_lookup or {})
        self._slot_t = torch.tensor([0], dtype=torch.long, device=self.dev)
        self._fresh_true = torch.tensor([True], dtype=torch.bool, device=self.dev)
        self._fresh_false = torch.tensor([False], dtype=torch.bool, device=self.dev)

        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="swiftwam-cuda")
        self._reset_episode_tracking()

    def _reset_episode_tracking(self) -> None:
        self.step: int = 0
        self.generated: int = 0
        self.running: int = 0
        self.lang_row: int = 0
        self.plans: dict[int, Future[ChunkPlan]] = {}
        self.observe_futures: list[Future[Any]] = []
        self._prev_full: np.ndarray | None = None
        self._last_observe_ms: float = 0.0
        self._last_commit_ms: float = 0.0

    def _resolve_lang_row(self, instruction: str) -> int:
        key = instruction.strip()
        if key in self._task_lookup:
            return self._task_lookup[key]
        low = key.lower()
        for k, row in self._task_lookup.items():
            if k.lower() == low:
                return row
        logger.info("[SwiftWAM] Encoding custom instruction via Flan-T5: %r", key)
        row = int(self.pol.text_row(key))
        self._task_lookup[key] = row
        return row

    def _clear_policy_state(self) -> None:
        pol = self.pol
        pol.hist = pol.whist = pol.phist = pol.rw = pol.rv = pol.chist = pol._pend = None
        pol._ens = [[] for _ in range(pol.a.n_env)]

    def _push_encoded_history(
        self,
        z: torch.Tensor,
        zw: torch.Tensor | None,
        state46: np.ndarray,
        *,
        fresh: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        pol = self.pol
        dev = self.dev
        if pol.hist is None:
            T, D = pol.dims
            pol.hist = torch.zeros(pol.a.n_env, pol.K, T, D, dtype=torch.float16, device=dev)
            pol.whist = (
                torch.zeros(pol.a.n_env, pol.nw, getattr(pol, "wT", 0) or T, D, dtype=torch.float16, device=dev)
                if pol.nw
                else None
            )
            pol.phist = torch.zeros(pol.a.n_env, pol.npf, pol.na.pdim, dtype=torch.float32, device=dev) if pol.npf else None

        if fresh:
            h = z[:, None].expand(-1, pol.K, -1, -1).contiguous()
            pol.hist[0:1] = h
            wh = ph = None
            if pol.nw:
                assert zw is not None
                wh = zw[:, None].expand(-1, pol.nw, -1, -1).contiguous()
                pol.whist[0:1] = wh
            if pol.npf:
                pv = torch.from_numpy(np.asarray(state46, dtype=np.float32).reshape(1, -1)).to(dev)
                ph = pv[:, None].expand(-1, pol.npf, -1).contiguous()
                pol.phist[0:1] = ph
            return h, wh, ph

        h = torch.cat([pol.hist[0:1, 1:], z[:, None]], dim=1)
        pol.hist[0:1] = h
        wh = ph = None
        if pol.nw:
            assert zw is not None
            wh = torch.cat([pol.whist[0:1, 1:], zw[:, None]], dim=1)
            pol.whist[0:1] = wh
        if pol.npf:
            pv = torch.from_numpy(np.asarray(state46, dtype=np.float32).reshape(1, -1)).to(dev)
            ph = torch.cat([pol.phist[0:1, 1:], pv[:, None]], dim=1)
            pol.phist[0:1] = ph
        return h, wh, ph

    def _encode_obs(self, obs_256: tuple[np.ndarray, np.ndarray, np.ndarray]) -> tuple[torch.Tensor, torch.Tensor | None]:
        enc_out = self.pol.encode([obs_256])
        return enc_out if self.pol.nw else (enc_out, None)

    def _advance_wm_only(self, h: torch.Tensor, lang_row: int) -> None:
        pol = self.pol
        ti = torch.tensor([lang_row], dtype=torch.long, device=self.dev)
        txt, tm = pol.temb[ti], pol.tmask[ti]
        kw = sw_idm.SAMPLERS[pol.a.sampler]
        with pol.ac():
            p = pol.rolling(h, txt, tm, self._slot_t, self._fresh_false, kw)
            if pol.cslot:
                if pol.chist is None:
                    pol.chist = torch.zeros(
                        pol.a.n_env, h.shape[1], p.shape[2], h.shape[3], dtype=h.dtype, device=h.device
                    )
                cur = p[:, 0, : h.shape[2]].to(h.dtype)
                pol.chist[0:1] = torch.cat([pol.chist[0:1, 1:], cur[:, None]], dim=1)

    def _decode_idm(
        self,
        h: torch.Tensor,
        p: torch.Tensor,
        wh: torch.Tensor | None,
        ph: torch.Tensor | None,
        *,
        fresh: bool,
    ) -> np.ndarray:
        pol = self.pol
        hc = None
        if pol.cslot:
            if pol.chist is None:
                pol.chist = torch.zeros(
                    pol.a.n_env, h.shape[1], p.shape[2], h.shape[3], dtype=h.dtype, device=h.device
                )
            cur = p[:, 0, : h.shape[2]].to(h.dtype)
            if pol.stl == "obs" and not fresh:
                cur = h[:, -1, : cur.shape[1]]
            hc = cur[:, None].expand(-1, h.shape[1], -1, -1).contiguous() if fresh else torch.cat([pol.chist[0:1, 1:], cur[:, None]], dim=1)
            pol.chist[0:1] = hc
            p = p[:, 1:]

        seq = torch.cat([(h if hc is None else hc)[:, :, : p.shape[2]], p.to(h.dtype)], dim=1)
        x = seq[:, pol.K - 1 - pol.na.ih : pol.K + pol.na.H]
        out = pol.net(x, zw=wh, zp=ph).float()
        if pol.enets:
            out = torch.stack([out] + [en(x, zw=wh, zp=ph).float() for en in pol.enets]).mean(0)
        acts = sw_idm.clip(sw_idm.decode(out.float(), pol.st), pol.st)
        return acts[0].cpu().numpy()

    @torch.inference_mode()
    def _worker_start(
        self,
        obs_256: tuple[np.ndarray, np.ndarray, np.ndarray],
        state46: np.ndarray,
        lang_row: int,
        plan_future: Future[ChunkPlan],
    ) -> None:
        pol = self.pol
        try:
            t0 = time.perf_counter()
            self._clear_policy_state()
            self._prev_full = None

            z, zw = self._encode_obs(obs_256)
            h, wh, ph = self._push_encoded_history(z, zw, state46, fresh=True)
            ti = torch.tensor([lang_row], dtype=torch.long, device=self.dev)
            txt, tm = pol.temb[ti], pol.tmask[ti]
            kw = sw_idm.SAMPLERS[pol.a.sampler]

            with pol.ac():
                p = pol.rolling(h, txt, tm, self._slot_t, self._fresh_true, kw)
                acts_raw = self._decode_idm(h, p, wh, ph, fresh=True)

            acts_full = sanitize_action_chunk(acts_raw, max_abs_wz=self.max_abs_wz)
            self._prev_full = acts_full
            n_rows = self.n_action_steps + self.async_delay_steps
            gen_ms = (time.perf_counter() - t0) * 1000.0
            plan_future.set_result(ChunkPlan(index=0, commands=acts_full[:n_rows].copy(), generate_ms=gen_ms))

            # For stride=4 (7.5 Hz upload), pre-advance the odd 15 Hz WM substep after returning chunk 0
            # so the rolling cache & history stay time-aligned at 15 Hz when obs_4 arrives!
            if self.wm_substeps > 1:
                h_odd, _, _ = self._push_encoded_history(z, zw, state46, fresh=False)
                if self.wm_mode == "rolling":
                    self._advance_wm_only(h_odd, lang_row)
                    if self.dev.type == "cuda":
                        torch.cuda.synchronize()
        except BaseException as exc:
            if not plan_future.done():
                plan_future.set_exception(exc)
            raise

    @torch.inference_mode()
    def _worker_observe_only(
        self,
        obs_256: tuple[np.ndarray, np.ndarray, np.ndarray],
        state46: np.ndarray,
        lang_row: int,
    ) -> float:
        """Advance 15 Hz WM history (and rolling cache when wm_mode=='rolling') without running Flow-IDM."""
        t0 = time.perf_counter()
        z, zw = self._encode_obs(obs_256)
        for _ in range(self.wm_substeps):
            h, _wh, _ph = self._push_encoded_history(z, zw, state46, fresh=False)
            if self.wm_mode == "rolling":
                self._advance_wm_only(h, lang_row)
        if self.dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000.0
        self._last_observe_ms = ms
        return ms

    @torch.inference_mode()
    def _worker_generate(
        self,
        chunk_idx: int,
        obs_256: tuple[np.ndarray, np.ndarray, np.ndarray],
        state46: np.ndarray,
        lang_row: int,
        plan_future: Future[ChunkPlan],
    ) -> None:
        """Generate chunk ``chunk_idx``; resolves ``plan_future`` BEFORE background ``roll_commit`` / odd substep."""
        pol = self.pol
        try:
            t0 = time.perf_counter()
            z, zw = self._encode_obs(obs_256)
            h, wh, ph = self._push_encoded_history(z, zw, state46, fresh=False)
            ti = torch.tensor([lang_row], dtype=torch.long, device=self.dev)
            txt, tm = pol.temb[ti], pol.tmask[ti]
            kw = sw_idm.SAMPLERS[pol.a.sampler]

            with pol.ac():
                if self.wm_mode == "scratch4":
                    p = pol.rolling(h, txt, tm, self._slot_t, self._fresh_true, kw)
                elif pol.stl:
                    p = pol.rolling_pre(h, txt, tm, self._slot_t, self._fresh_false, kw)
                else:
                    p = pol.rolling(h, txt, tm, self._slot_t, self._fresh_false, kw)
                acts_raw = self._decode_idm(h, p, wh, ph, fresh=(self.wm_mode == "scratch4"))

            acts_full = sanitize_action_chunk(acts_raw, max_abs_wz=self.max_abs_wz)
            acts_blended = crossfade_overlapping_chunk(
                acts_full,
                self._prev_full,
                n_action_steps=self.n_action_steps,
                async_delay_steps=self.async_delay_steps,
                blend_steps=self.blend_steps,
            )
            self._prev_full = acts_blended

            start_row = self.async_delay_steps
            end_row = start_row + self.n_action_steps
            cmds = acts_blended[start_row:end_row].copy()
            gen_ms = (time.perf_counter() - t0) * 1000.0

            # Resolve next_plan() IMMEDIATELY so the client gets minimal frame-to-action latency!
            plan_future.set_result(ChunkPlan(index=chunk_idx, commands=cmds, generate_ms=gen_ms))

            # Background WM cache maintenance on the serialized CUDA worker before the next frame:
            tc0 = time.perf_counter()
            did_bg = False
            if pol._pend is not None:
                with pol.ac():
                    pol.roll_commit()
                did_bg = True
            if self.wm_substeps > 1:
                h_odd, _, _ = self._push_encoded_history(z, zw, state46, fresh=False)
                if self.wm_mode == "rolling":
                    self._advance_wm_only(h_odd, lang_row)
                    did_bg = True
            if did_bg:
                if self.dev.type == "cuda":
                    torch.cuda.synchronize()
                self._last_commit_ms = (time.perf_counter() - tc0) * 1000.0
        except BaseException as exc:
            pol._pend = None
            if not plan_future.done():
                plan_future.set_exception(exc)
            raise

    def _drain_completed_observes(self) -> None:
        still_running: list[Future[Any]] = []
        for fut in self.observe_futures:
            if fut.done():
                fut.result()  # Surface any background CUDA error immediately.
            else:
                still_running.append(fut)
        self.observe_futures = still_running

    def start(self, instruction: str, obs_256: tuple[np.ndarray, np.ndarray, np.ndarray], state46: np.ndarray) -> ChunkPlan:
        self.wait()
        self._reset_episode_tracking()
        self.lang_row = self._resolve_lang_row(instruction)
        plan_future: Future[ChunkPlan] = Future()
        self.plans[0] = plan_future
        work_fut = self.worker.submit(
            self._worker_start, obs_256, np.asarray(state46, dtype=np.float32), self.lang_row, plan_future
        )
        self.observe_futures.append(work_fut)
        return plan_future.result()

    def push_frame(self, obs_256: tuple[np.ndarray, np.ndarray, np.ndarray], state46: np.ndarray) -> None:
        self._drain_completed_observes()
        self.step += self.stride
        st32 = np.asarray(state46, dtype=np.float32)
        if self.step % self.n_action_steps == 0:
            self.generated += 1
            chunk_idx = self.generated
            plan_future: Future[ChunkPlan] = Future()
            self.plans[chunk_idx] = plan_future
            work_fut = self.worker.submit(self._worker_generate, chunk_idx, obs_256, st32, self.lang_row, plan_future)
            self.observe_futures.append(work_fut)
        else:
            obs_fut = self.worker.submit(self._worker_observe_only, obs_256, st32, self.lang_row)
            self.observe_futures.append(obs_fut)

    def next_plan(self) -> ChunkPlan:
        self.running += 1
        fut = self.plans.get(self.running)
        if fut is None:
            raise RuntimeError(
                f"Protocol order error: next_plan() requested chunk {self.running}, but only chunks "
                f"0..{self.generated} have been scheduled (step={self.step}, stride={self.stride}, "
                f"n_action_steps={self.n_action_steps}, async_delay_steps={self.async_delay_steps})."
            )
        plan = fut.result()
        self.plans = {k: v for k, v in self.plans.items() if k >= self.running}
        self._drain_completed_observes()
        return plan

    def wait(self) -> None:
        self.worker.submit(lambda: None).result()
        self._drain_completed_observes()

    def close(self) -> None:
        self.worker.shutdown(wait=True)

    def warmup(self, instruction: str, steps: int = 24) -> None:
        """Run a short black-frame episode so CUDA kernels / optional torch.compile graphs are warmed."""
        logger.info("[SwiftWAM] Running warmup (%d control steps, instruction=%r)...", steps, instruction)
        t0 = time.perf_counter()
        zero_obs = (
            np.zeros((256, 256, 3), dtype=np.uint8),
            np.zeros((256, 256, 3), dtype=np.uint8),
            np.zeros((256, 256, 3), dtype=np.uint8),
        )
        zero_state = np.zeros(46, dtype=np.float32)
        plan = self.start(instruction, zero_obs, zero_state)
        queue_len = len(plan.commands)
        for s in range(int(steps)):
            if queue_len == 0:
                plan = self.next_plan()
                queue_len = len(plan.commands)
            queue_len -= 1
            if (s + 1) % self.stride == 0 and (s + 1) < int(steps):
                self.push_frame(zero_obs, zero_state)
        self.wait()
        self._reset_episode_tracking()
        gc.collect()
        gc.freeze()
        logger.info(
            "[SwiftWAM] Warmup complete in %.2fs (last gen=%.1fms, obs_wm=%.1fms, commit=%.1fms)",
            time.perf_counter() - t0,
            plan.generate_ms,
            self._last_observe_ms,
            self._last_commit_ms,
        )


class SwiftWAMPolicyServer:
    """SANAROBT TCP RPC handler wrapping ``SwiftWAMGalbotRunner``."""

    def __init__(self, runner: SwiftWAMGalbotRunner) -> None:
        self.runner = runner

    def description(self) -> dict[str, Any]:
        return {
            "fps": float(self.runner.fps),
            "video_frame_stride": int(self.runner.stride),
            "cameras": {cam: list(hw) for cam, hw in self.runner.wire_cameras.items()},
            "resize": "stretch",
            "async_delay_steps": int(self.runner.async_delay_steps),
            "n_action_steps": int(self.runner.n_action_steps),
            "image_encodings": ["raw", "jpeg", "webp"],
            "push_no_ack": True,
            "state_fields": EXPECTED_STATE_FIELDS_46,
            "command_fields": EXPECTED_COMMAND_FIELDS_35,
            "policy_name": "swiftwam",
        }

    @staticmethod
    def _unpack_observation(arrays: dict[str, np.ndarray]) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], np.ndarray]:
        imgs = []
        for cam in CAMERA_ORDER:
            img = decode_camera_array(arrays, cam)
            # Keep 224x224 directly (native DINOv2-S input size) to avoid redundant 224->256->224 blur;
            # resize any other resolution to 256x256 with cv2.INTER_AREA (matching build_galbot_g1_root.py).
            imgs.append(img if img.shape[:2] == (224, 224) else to256(img, 256))
        state = np.asarray(arrays["state"], dtype=np.float32).reshape(-1)
        if state.size != 46 or not np.all(np.isfinite(state)):
            raise ValueError(f"Expected finite 46D state vector, got shape={state.shape}")
        return tuple(imgs), state  # type: ignore[return-value]

    def handle(self, method: str, arguments: dict[str, Any], arrays: dict[str, np.ndarray]) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if method == "describe":
            return self.description(), {}
        if method == "start":
            instruction = str(arguments.get("instruction", "")).strip()
            if not instruction:
                raise ValueError("start() requires a non-empty 'instruction'")
            obs_256, state46 = self._unpack_observation(arrays)
            plan = self.runner.start(instruction, obs_256, state46)
            logger.info(
                "[Episode] start(instruction=%r) -> chunk 0 (%d steps) in %.1f ms",
                instruction,
                len(plan.commands),
                plan.generate_ms,
            )
            return (
                {"chunk": plan.index, "generate_ms": plan.generate_ms},
                {"commands": plan.commands},
            )
        if method == "push_frame":
            obs_256, state46 = self._unpack_observation(arrays)
            self.runner.push_frame(obs_256, state46)
            return {}, {}
        if method == "next_plan":
            t0 = time.perf_counter()
            plan = self.runner.next_plan()
            wait_ms = (time.perf_counter() - t0) * 1000.0
            if plan.index <= 3 or plan.index % 15 == 0 or wait_ms > 20.0:
                logger.info(
                    "[Episode] next_plan -> chunk %d (%d steps) gen=%.1fms wait=%.1fms obs_wm=%.1fms commit=%.1fms",
                    plan.index,
                    len(plan.commands),
                    plan.generate_ms,
                    wait_ms,
                    self.runner._last_observe_ms,
                    self.runner._last_commit_ms,
                )
            return (
                {"chunk": plan.index, "generate_ms": plan.generate_ms},
                {"commands": plan.commands},
            )
        raise ValueError(f"Unknown SANAROBT method: {method!r}")


def serve_connection(connection: socket.socket, server: SwiftWAMPolicyServer) -> None:
    """Serve one client connection until it disconnects (supports pipelined ``push_frame_noack``)."""
    pending_error: str | None = None
    while True:
        try:
            request, arrays = receive_message(connection)
        except (ConnectionError, OSError):
            return
        method = request["method"]
        if method == "push_frame_noack":
            if pending_error is None:
                try:
                    server.handle("push_frame", request.get("arguments") or {}, arrays)
                except Exception:
                    pending_error = traceback.format_exc()
                    logger.error("[Server] push_frame_noack error:\n%s", pending_error)
            continue

        if method == "start":
            pending_error = None

        if pending_error is not None and method != "describe":
            reply, reply_arrays = {"error": pending_error}, {}
            pending_error = None
        else:
            try:
                result, reply_arrays = server.handle(method, request.get("arguments") or {}, arrays)
                reply = {"result": result}
            except Exception:
                reply, reply_arrays = {"error": traceback.format_exc()}, {}
                logger.error("[Server] RPC error:\n%s", reply["error"])
        try:
            send_message(connection, reply, reply_arrays)
        except (ConnectionError, OSError):
            return


def load_task_lookup(data_root: Path) -> tuple[dict[str, int], str]:
    tasks_path = data_root / "meta" / "tasks.json"
    if not tasks_path.is_file():
        return {}, ""
    tasks = json.loads(tasks_path.read_text(encoding="utf-8"))
    lookup = {str(t["language"]).strip(): int(i) for i, t in enumerate(tasks)}
    default_lang = str(tasks[0]["language"]).strip() if tasks else ""
    return lookup, default_lang


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    p.add_argument("--port", type=int, default=8000, help="TCP port (default: 8000)")
    p.add_argument(
        "--profile",
        choices=tuple(PROFILES.keys()),
        default="wan",
        help="Real-time cadence preset: wan (7.5Hz compact P=8 d=4 f4), wan_scratch4 (7.5Hz compact P=8 d=8 f4), fast (15Hz 224 P=6 d=4 f4), smooth (15Hz native P=8 d=4 f10), sync",
    )
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR, help="SwiftWAM training output directory")
    p.add_argument("--wm", type=str, default="", help="Override WM checkpoint path (default: <run-dir>/wm_stage2/ckpt.pt)")
    p.add_argument("--idm", type=str, default="", help="Override primary Flow-IDM checkpoint (default: <run-dir>/idm_s0.pt)")
    p.add_argument(
        "--idm-ens",
        type=str,
        default="auto",
        help="Comma-separated extra IDM seed checkpoints, 'auto' (load idm_s1.pt,idm_s2.pt if present), or '' (single IDM)",
    )
    p.add_argument("--wm-data", type=Path, default=DEFAULT_DATA_ROOT, help="SwiftWAM feature root (for info.json & text table)")
    p.add_argument("--video-frame-stride", type=int, choices=(2, 4), default=None, help="Override client upload stride (2=15Hz, 4=7.5Hz)")
    p.add_argument("--wire-size", choices=tuple(WIRE_SIZE_PRESETS.keys()), default=None, help="Override wire camera resolution preset")
    p.add_argument("--wm-mode", choices=("rolling", "scratch4"), default=None, help="Override WM sampling mode")
    p.add_argument("--n-action-steps", type=int, default=None, help="Override actions executed per chunk P (P+d<=16)")
    p.add_argument("--async-delay-steps", type=int, default=None, help="Override async lookahead steps d (even, 0=sync)")
    p.add_argument("--fsteps", type=int, default=None, help="Override Flow-IDM Euler steps (e.g., 2, 4, 10)")
    p.add_argument("--cfg", type=float, default=3.0, help="WM language classifier-free guidance weight (default: 3.0)")
    p.add_argument("--roll", type=str, default="1,0,8", help="WM rolling denoising k,delta,W (default: 1,0,8)")
    p.add_argument("--sampler", type=str, default="scratch4", help="Episode-start WM sampler (default: scratch4)")
    p.add_argument("--idm-stale", type=str, choices=("", "obs"), default=None, help="Override SwiftWAM-Async mode ('' or 'obs')")
    p.add_argument("--blend-steps", type=int, default=None, help="Chunk-boundary raised-cosine cross-fade steps (0 disables)")
    p.add_argument("--max-abs-wz", type=float, default=0.65, help="Server-side chassis wz safety clamp rad/s (default: 0.65)")
    p.add_argument("--compile", action="store_true", help="Compile WM and Flow-IDM forward passes with torch.compile")
    p.add_argument("--warmup-steps", type=int, default=24, help="Control steps for startup warmup (0 disables; default: 24)")
    p.add_argument("--device", type=str, default="cuda", help="Torch device (default: cuda)")
    return p


def build_server_from_args(args: argparse.Namespace) -> SwiftWAMPolicyServer:
    prof = PROFILES[args.profile]
    video_frame_stride = int(prof["video_frame_stride"] if args.video_frame_stride is None else args.video_frame_stride)
    n_action_steps = int(prof["n_action_steps"] if args.n_action_steps is None else args.n_action_steps)
    async_delay_steps = int(prof["async_delay_steps"] if args.async_delay_steps is None else args.async_delay_steps)
    fsteps = int(prof["fsteps"] if args.fsteps is None else args.fsteps)
    blend_steps = int(prof["blend_steps"] if args.blend_steps is None else args.blend_steps)
    idm_stale = str(prof["idm_stale"] if args.idm_stale is None else args.idm_stale)
    wire_size = str(prof["wire_size"] if args.wire_size is None else args.wire_size)
    wm_mode = str(prof["wm_mode"] if args.wm_mode is None else args.wm_mode)
    if async_delay_steps == 0 and args.idm_stale is None:
        idm_stale = ""
    if wm_mode == "scratch4":
        idm_stale = ""

    run_dir = Path(args.run_dir)
    wm_path = args.wm or str(run_dir / "wm_stage2" / "ckpt.pt")
    idm_path = args.idm or str(run_dir / "idm_s0.pt")
    if args.idm_ens == "auto":
        cands = [str(run_dir / f"idm_s{k}.pt") for k in (1, 2) if (run_dir / f"idm_s{k}.pt").is_file()]
        idm_ens = ",".join(cands)
    else:
        idm_ens = args.idm_ens

    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(1)

    logger.info(
        "[SwiftWAM] Loading Policy | profile=%s stride=%d P=%d d=%d fsteps=%d blend=%d wire=%s wm_mode=%s idm_stale=%r cfg=%.1f | wm=%s idm=%s ens=%s",
        args.profile,
        video_frame_stride,
        n_action_steps,
        async_delay_steps,
        fsteps,
        blend_steps,
        wire_size,
        wm_mode,
        idm_stale,
        args.cfg,
        wm_path,
        idm_path,
        idm_ens or "<none>",
    )
    pa = policy_args(
        wm=wm_path,
        idm=idm_path,
        idm_ens=idm_ens,
        wm_data=str(args.wm_data),
        n_env=1,
        fsteps=fsteps,
        cfg=float(args.cfg),
        roll=str(args.roll),
        sampler=str(args.sampler),
        idm_stale=idm_stale,
        ensemble=-1.0,
    )
    pol = Policy(pa, dev)

    if args.compile and dev.type == "cuda":
        logger.info("[SwiftWAM] Compiling WM and Flow-IDM models with torch.compile...")
        pol.wm = torch.compile(pol.wm)
        pol.net = torch.compile(pol.net)
        pol.enets = [torch.compile(en) for en in pol.enets]

    task_lookup, default_lang = load_task_lookup(Path(args.wm_data))
    runner = SwiftWAMGalbotRunner(
        pol,
        fps=30.0,
        video_frame_stride=video_frame_stride,
        n_action_steps=n_action_steps,
        async_delay_steps=async_delay_steps,
        blend_steps=blend_steps,
        max_abs_wz=float(args.max_abs_wz),
        wm_mode=wm_mode,
        wire_cameras=WIRE_SIZE_PRESETS[wire_size],
        task_lookup=task_lookup,
    )
    if args.warmup_steps > 0 and default_lang:
        runner.warmup(default_lang, steps=int(args.warmup_steps))
    return SwiftWAMPolicyServer(runner)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(asctime)s %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    args = build_arg_parser().parse_args(argv)
    server = build_server_from_args(args)

    with socket.create_server((args.host, int(args.port)), reuse_port=False) as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        desc = server.description()
        logger.info(
            "[SwiftWAM] Policy server listening on %s:%d | fps=%.0f stride=%d P=%d d=%d jpeg=on",
            args.host,
            int(args.port),
            desc["fps"],
            desc["video_frame_stride"],
            desc["n_action_steps"],
            desc["async_delay_steps"],
        )
        try:
            while True:
                conn, addr = listener.accept()
                with conn:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    logger.info("[SwiftWAM] Client %s:%d connected", addr[0], addr[1])
                    serve_connection(conn, server)
                    server.runner.wait()
                    logger.info("[SwiftWAM] Client %s:%d disconnected", addr[0], addr[1])
        except KeyboardInterrupt:
            logger.info("[SwiftWAM] Shutting down server...")
        finally:
            server.runner.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
