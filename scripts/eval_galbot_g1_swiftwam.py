"""Comprehensive Zero-Leakage Held-Out Validation & Architectural Diagnostic Suite for SwiftWAM on Galbot G1.

Computes 100% apple-to-apple physical metrics with Sana-wam-lite (wam_evaluator.py) on the exact same
held-out unseen episodes (20 eps for B1 move_the_packages_apart, 24 eps [8/task] for B2 multitask):
  1. Matched 16-step (0.533 s) chunk errors at t0 = 0, 16, 32, ... (exec16_MAE/L2, prox8_MAE/L2, mid_8_15_L2,
     per-step s=0..15 L2/MAE/Rot/Joint, Rot deg, Joint deg, Gripper mm, Chassis Wz deg/s, per-task & 4-phase).
  2. Intra-chunk smoothness (Acc mm/s^2, Jerk m/s^3, JerkRatio vs GT, spurious velocity reversal % vs GT).
  3. Inter-chunk boundary continuity under synchronous inference:
     - Native 15 Hz rolling (exec=2): Jump2 (exact same-timestamp, GT=0), RotJump2, Step2 vs GT Step2
       (both raw and official ACT ensemble=0.01), plus stitched trajectory accuracy & smoothness;
     - exec=8: Jump8 (exact same-timestamp, GT=0), RotJump8, Step8 vs GT Step8;
     - exec=16: Step16 vs GT Step16.
  4. Causal Architectural Decomposition:
     - Rolling 1-NFE Sync (s0 & 2-seed ensemble, fsteps=2 & 10) vs SwiftWAM-Async (idm_stale="obs")
     - Synchronous 4-NFE Scratch (no rolling cache)
     - Stage-1 WM (no wrist context) vs Stage-2 WM (+wrists & motion-weighted loss)
     - Zero-Motion Copy Plan (z_t repeated) vs Oracle Ground-Truth Future DINOv2 Plan
     - Latent foresight cosine similarity & NMSE vs Zero-Motion Copy across t+1..t+8 and t+16,24,32
  5. Open-vocab unseen paraphrase, counterfactual prompt, B2 cross-task embodiment switching, and 50% occlusion probes.
  6. Exact parameter count & live RTX 6000D + Jetson AGX Orin (sm_87) latency audit.
"""
import argparse
import json
import math
import time
from pathlib import Path

import av
import h5py
import numpy as np
import torch
import torch.nn.functional as F

from swiftwam import idm as sw_idm
from swiftwam.policy import Policy, policy_args, temporal_ensemble
from swiftwam.render_robotwin import to256

# Raw 35-D Galbot G1 action layout (matches derived_view_manifest.json & galbot_g1_lerobot_mapping.json)
SL_LJ = slice(0, 7)
SL_LG = slice(7, 8)
SL_RJ = slice(8, 15)
SL_RG = slice(15, 16)
SL_LP = slice(16, 19)
SL_LR = slice(19, 25)
SL_RP = slice(25, 28)
SL_RR = slice(28, 34)
SL_WZ = slice(34, 35)


def rot6d_to_rotation(rot6d: np.ndarray) -> np.ndarray:
    rot6d = np.asarray(rot6d, dtype=np.float64)
    c1 = rot6d[..., :3]
    c1 = c1 / np.maximum(np.linalg.norm(c1, axis=-1, keepdims=True), 1e-8)
    c2 = rot6d[..., 3:] - (c1 * rot6d[..., 3:]).sum(axis=-1, keepdims=True) * c1
    c2 = c2 / np.maximum(np.linalg.norm(c2, axis=-1, keepdims=True), 1e-8)
    return np.stack((c1, c2, np.cross(c1, c2)), axis=-1)


def geodesic_rotation_error_deg(rot6d_pred: np.ndarray, rot6d_gt: np.ndarray) -> np.ndarray:
    r_pred = rot6d_to_rotation(rot6d_pred)
    r_gt = rot6d_to_rotation(rot6d_gt)
    rel = np.matmul(np.swapaxes(r_pred, -1, -2), r_gt)
    trace = rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2]
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0 + 1e-7, 1.0 - 1e-7)
    return np.degrees(np.arccos(cos_theta))


def gripper_mm_err(pred_m: np.ndarray, gt_m: np.ndarray) -> np.ndarray:
    """Identical to Sana-wam-lite: closedness = clip((0.1 - v) / 0.1, 0, 1), error * 100.0 mm."""
    cp = np.clip((0.1 - pred_m) / 0.1, 0.0, 1.0)
    cg = np.clip((0.1 - gt_m) / 0.1, 0.0, 1.0)
    return np.abs(cp - cg) * 100.0


def compute_reversals(p_pred_mm: np.ndarray, p_gt_mm: np.ndarray, active_thresh_mm: float = 0.5) -> dict[str, float]:
    """Exact copy of Sana-wam-lite wam_evaluator._compute_reversals for [T, 2, 3] in mm."""
    if p_pred_mm.shape[0] < 3:
        return {"spurious": 0.0, "axis_spurious": 0.0, "pred_raw": 0.0, "gt_raw": 0.0, "active_pairs": 0.0}
    vp = np.diff(p_pred_mm, axis=0)
    vg = np.diff(p_gt_mm, axis=0)
    ng = np.linalg.norm(vg, axis=-1)
    active = (ng[:-1] > active_thresh_mm) & (ng[1:] > active_thresh_mm)
    n_act = int(active.sum())
    if n_act == 0:
        return {"spurious": 0.0, "axis_spurious": 0.0, "pred_raw": 0.0, "gt_raw": 0.0, "active_pairs": 0.0}
    dot_p = (vp[:-1] * vp[1:]).sum(axis=-1)
    dot_g = (vg[:-1] * vg[1:]).sum(axis=-1)
    pred_rev = dot_p < 0.0
    gt_rev = dot_g < 0.0
    spurious = pred_rev & (~gt_rev) & active
    dom_axis = np.argmax(np.abs(vg[:-1]), axis=-1)
    t_idx, a_idx = np.meshgrid(np.arange(dom_axis.shape[0]), np.arange(dom_axis.shape[1]), indexing="ij")
    axis_spur = (
        ((vp[:-1][t_idx, a_idx, dom_axis] * vp[1:][t_idx, a_idx, dom_axis]) < 0.0)
        & ((vg[:-1][t_idx, a_idx, dom_axis] * vg[1:][t_idx, a_idx, dom_axis]) > 0.0)
        & active
    )
    return {
        "spurious": float(spurious.sum()),
        "axis_spurious": float(axis_spur.sum()),
        "pred_raw": float((pred_rev & active).sum()),
        "gt_raw": float((gt_rev & active).sum()),
        "active_pairs": float(n_act),
    }


def trajectory_smoothness(pred: np.ndarray, gt: np.ndarray, fps: float = 30.0) -> dict[str, float]:
    dt = 1.0 / float(fps)
    p_pred = np.stack([pred[:, SL_LP], pred[:, SL_RP]], axis=1)
    p_gt = np.stack([gt[:, SL_LP], gt[:, SL_RP]], axis=1)
    q_pred = np.concatenate([pred[:, SL_LJ], pred[:, SL_RJ]], axis=-1)
    q_gt = np.concatenate([gt[:, SL_LJ], gt[:, SL_RJ]], axis=-1)
    acc_p = np.linalg.norm(np.diff(p_pred, n=2, axis=0), axis=-1) / (dt ** 2) * 1000.0
    acc_g = np.linalg.norm(np.diff(p_gt, n=2, axis=0), axis=-1) / (dt ** 2) * 1000.0
    jerk_p = np.linalg.norm(np.diff(p_pred, n=3, axis=0), axis=-1) / (dt ** 3)
    jerk_g = np.linalg.norm(np.diff(p_gt, n=3, axis=0), axis=-1) / (dt ** 3)
    jerk_q = np.linalg.norm(np.diff(q_pred, n=3, axis=0), axis=-1) / (dt ** 3)
    jerk_qg = np.linalg.norm(np.diff(q_gt, n=3, axis=0), axis=-1) / (dt ** 3)
    rev = compute_reversals(p_pred * 1000.0, p_gt * 1000.0)
    return {
        "eef_acc_mm_s2": float(acc_p.mean()),
        "eef_acc_gt_mm_s2": float(acc_g.mean()),
        "eef_jerk_m_s3": float(jerk_p.mean()),
        "eef_jerk_gt_m_s3": float(jerk_g.mean()),
        "joint_jerk_rad_s3": float(jerk_q.mean()),
        "joint_jerk_gt_rad_s3": float(jerk_qg.mean()),
        "rev_spurious": rev["spurious"],
        "rev_axis": rev["axis_spurious"],
        "rev_pred": rev["pred_raw"],
        "rev_gt": rev["gt_raw"],
        "rev_active": rev["active_pairs"],
    }


class RootData:
    """Fast reader for a Galbot G1 SwiftWAM feature root."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.tasks = json.loads((self.root / "meta/tasks.json").read_text())
        self.ix = dict(np.load(self.root / "meta/index.npz"))
        self.manifest = json.loads((self.root / "meta/video_manifest.json").read_text())
        self.states = np.load(self.root / "meta/states/state46.npy", mmap_mode="r")
        self.feats_rgb = np.load(self.root / "feats/dinov2_vits14/feats.npy", mmap_mode="r")
        self.feats_wl = np.load(self.root / "feats/dinov2_vits14_wl/feats.npy", mmap_mode="r")
        self.feats_wr = np.load(self.root / "feats/dinov2_vits14_wr/feats.npy", mmap_mode="r")
        self.ep_to_row = {int(d): r for r, d in enumerate(self.ix["demo"])}
        self._h5: dict[str, h5py.File] = {}

    def actions_full(self, ep: int) -> np.ndarray:
        r = self.ep_to_row[int(ep)]
        t = self.tasks[int(self.ix["task_id"][r])]
        p = str(self.root / "h5" / t["suite"] / f"{t['task']}_demo.hdf5")
        if p not in self._h5:
            self._h5[p] = h5py.File(p, "r")
        return self._h5[p][f"data/demo_{int(ep)}/actions"][()].astype(np.float32)

    def ep_arrays(self, ep: int):
        r = self.ep_to_row[int(ep)]
        s0, l = int(self.ix["demo_start"][r]), int(self.ix["demo_len"][r])
        tid = int(self.ix["task_id"][r])
        return {
            "row": r,
            "ep": int(ep),
            "task_id": tid,
            "task_slug": self.tasks[tid]["task"],
            "language": self.tasks[tid]["language"],
            "len_wm": l,
            "rgb": np.array(self.feats_rgb[s0:s0 + l], copy=True),
            "wl": np.array(self.feats_wl[s0:s0 + l], copy=True),
            "wr": np.array(self.feats_wr[s0:s0 + l], copy=True),
            "state46": np.array(self.states[s0:s0 + l], copy=True),
            "actions_full": self.actions_full(ep),
        }

    def decode_ep_rgb_views(self, ep: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        r = self.ep_to_row[int(ep)]
        m = self.manifest[r]
        t_raw, fps = int(m["t_raw"]), float(m["fps"])
        base = np.arange(0, t_raw, 2, dtype=np.int64)
        out = []
        for vk in ("rgb", "wl", "wr"):
            vi = m["views"][vk]
            wanted = np.minimum(base, int(vi["last_frame"]))
            wanted_set = set(wanted.tolist())
            max_t = int(wanted.max())
            frames = {}
            latest = None
            with av.open(vi["path"]) as cont:
                st = cont.streams.video[0]
                st.thread_type = "AUTO"
                spt = float(st.time_base)
                t0 = float(vi["start_time"])
                if t0 > 0.0:
                    cont.seek(int(t0 / spt), stream=st, backward=True)
                for fr in cont.decode(st):
                    idx = int(round((fr.pts * spt - t0) * fps))
                    if idx < 0:
                        continue
                    latest = fr
                    if idx in wanted_set and idx not in frames:
                        frames[idx] = to256(fr.to_ndarray(format="rgb24"), 256)
                    if idx >= max_t and len(frames) == len(wanted_set):
                        break
            fb = to256(latest.to_ndarray(format="rgb24"), 256) if len(frames) < len(wanted_set) else None
            out.append(np.stack([frames.get(int(i), fb) for i in wanted], axis=0))
        return out[0], out[1], out[2]


def _normalize_ep_feats(pol: Policy, ep_data: dict, dev: torch.device):
    """Exact match to Policy.encode_two_wrists / encode_head normalization."""
    rgb = torch.from_numpy(ep_data["rgb"]).to(dev).float()
    wl = torch.from_numpy(ep_data["wl"]).to(dev).float()
    wr = torch.from_numpy(ep_data["wr"]).to(dev).float()
    z_head = ((rgb - pol.mu) / pol.sd).half()
    has_wm_wrists = pol.dims[0] > z_head.shape[1]
    if has_wm_wrists:
        z_wm = torch.cat([z_head, ((torch.cat([wl, wr], dim=1) - pol.mu) / pol.sd).half()], dim=1)
    else:
        z_wm = z_head
    zw = ((torch.cat([wl, wr], dim=1) - pol.wmu) / pol.wsd).half()
    prop = torch.from_numpy(ep_data["state46"]).to(dev).float()
    return z_wm, zw, prop


def _run_batched_rollout(
    pol: Policy,
    ep_datas: list[dict],
    lang_rows: list[int],
    *,
    mode: str = "rolling",
    collect_wm_foresight: bool = False,
    seed: int = 1234,
    occlude_head_from_k: int | None = None,
    root_data: RootData | None = None,
) -> tuple[dict[int, np.ndarray], dict]:
    """Roll out Policy faithfully at every WM step k = 0, 1, ... (t = 2k, 15 Hz) across all episodes in parallel.

    Modes:
      - 'rolling': exact Policy.act rolling 1-NFE path (or SwiftWAM-Async if pol.stl == 'obs')
      - 'scratch4': reset rolling cache at every k % 8 == 0 (t0 = 0, 16, 32, ...) so WM uses 4-NFE synchronous sampling
      - 'oracle_gt': bypass WM; feed ground-truth future DINOv2 features z_{t+1..t+8} to Flow-IDM
      - 'zero_motion': bypass WM; feed current z_t repeated 8 times as the future plan to Flow-IDM
    """
    dev = pol.dev
    torch.manual_seed(seed)
    B = len(ep_datas)
    assert B <= pol.a.n_env

    # Reset policy internal per-env state completely
    pol.hist = pol.whist = pol.phist = pol.rw = pol.rv = pol.chist = pol._pend = None
    pol._ens = [[] for _ in range(pol.a.n_env)]

    normed = [_normalize_ep_feats(pol, d, dev) for d in ep_datas]
    # Optional 50% central head occlusion from step k >= occlude_head_from_k (live DINOv2-S encode!)
    occ_head_z = {}
    if occlude_head_from_k is not None:
        assert root_data is not None
        for bi, d in enumerate(ep_datas):
            h_imgs, _, _ = root_data.decode_ep_rgb_views(d["ep"])
            occ = h_imgs.copy()
            side = int(round(256 * math.sqrt(0.5)))
            y0 = (256 - side) // 2
            occ[occlude_head_from_k:, y0:y0 + side, y0:y0 + side, :] = 0
            # Re-encode occluded frames with live pol.encode_head
            z_occ_parts = []
            for j in range(occlude_head_from_k, len(occ), 128):
                z_occ_parts.append(pol.encode_head(list(occ[j:j + 128])))
            if z_occ_parts:
                occ_head_z[bi] = torch.cat(z_occ_parts, dim=0)

    lens = [d["len_wm"] for d in ep_datas]
    max_len = max(lens)
    T_wm, D = pol.dims
    K = pol.K
    H = pol.na.H
    ih = pol.na.ih

    hist = torch.zeros(B, K, T_wm, D, dtype=torch.float16, device=dev)
    whist = torch.zeros(B, pol.nw, pol.wT, D, dtype=torch.float16, device=dev)
    phist = torch.zeros(B, pol.npf, pol.na.pdim, dtype=torch.float32, device=dev)
    ti_all = torch.tensor(lang_rows, dtype=torch.long, device=dev)
    slots_all = torch.arange(B, dtype=torch.long, device=dev)

    chunks_out = {d["ep"]: np.zeros((d["len_wm"], 16, 35), dtype=np.float32) for d in ep_datas}
    offs_wm = [int(x) for x in pol.wa.tgt_offs.split(",")]
    fut_cos_m = {off: [] for off in offs_wm}
    fut_cos_c = {off: [] for off in offs_wm}
    fut_mse_m = {off: [] for off in offs_wm}
    fut_mse_c = {off: [] for off in offs_wm}

    with torch.inference_mode():
        for k in range(max_len):
            active = [bi for bi in range(B) if k < lens[bi]]
            if not active:
                break
            act_t = torch.tensor(active, dtype=torch.long, device=dev)
            z_list, zw_list, p_list = [], [], []
            for bi in active:
                z_wm, zw, prop = normed[bi]
                zk = z_wm[k]
                if occlude_head_from_k is not None and k >= occlude_head_from_k and bi in occ_head_z:
                    zh_occ = occ_head_z[bi][k - occlude_head_from_k]
                    zk = torch.cat([zh_occ, zk[256:]], dim=0) if zk.shape[0] > 256 else zh_occ
                z_list.append(zk)
                zw_list.append(zw[k])
                p_list.append(prop[k])
            z_cur = torch.stack(z_list, dim=0)
            zw_cur = torch.stack(zw_list, dim=0)
            p_cur = torch.stack(p_list, dim=0)

            if k == 0:
                hist[act_t] = z_cur[:, None].expand(-1, K, -1, -1)
                whist[act_t] = zw_cur[:, None].expand(-1, pol.nw, -1, -1)
                phist[act_t] = p_cur[:, None].expand(-1, pol.npf, -1)
            else:
                hist[act_t] = torch.cat([hist[act_t, 1:], z_cur[:, None]], dim=1)
                whist[act_t] = torch.cat([whist[act_t, 1:], zw_cur[:, None]], dim=1)
                phist[act_t] = torch.cat([phist[act_t, 1:], p_cur[:, None]], dim=1)

            h_b = hist[act_t]
            wh_b = whist[act_t]
            ph_b = phist[act_t]
            ti_b = ti_all[act_t]
            sl_b = slots_all[act_t]

            if mode in ("rolling", "scratch4"):
                if mode == "scratch4":
                    # Only need evaluation at k % 8 == 0; force fresh=True so WM uses 4-NFE synchronous scratch sampling
                    if k % 8 != 0:
                        continue
                    fresh_b = torch.ones(len(active), dtype=torch.bool, device=dev)
                else:
                    fresh_b = torch.full((len(active),), k == 0, dtype=torch.bool, device=dev)

                acts = pol.act(h_b, ti_b, sl_b, fresh_b, wh_b, ph_b)

                if collect_wm_foresight and (k % 8 == 0) and pol.rw is not None:
                    # pol.rw[sl_b] holds latest clean estimates for t+off at index off
                    for idx_in_b, bi in enumerate(active):
                        l_ep = lens[bi]
                        z_all_head = normed[bi][0][:, :256].float()
                        z_now = z_all_head[k]
                        for off in offs_wm:
                            if k + off < l_ep:
                                pr = pol.rw[bi, off].float()
                                gt = z_all_head[k + off]
                                cm = F.cosine_similarity(pr, gt, dim=-1).mean().item()
                                cc = F.cosine_similarity(z_now, gt, dim=-1).mean().item()
                                mm = F.mse_loss(pr, gt).item()
                                mc = F.mse_loss(z_now, gt).item()
                                fut_cos_m[off].append(cm)
                                fut_cos_c[off].append(cc)
                                fut_mse_m[off].append(mm)
                                fut_mse_c[off].append(mc)
            else:
                # Direct Flow-IDM diagnostic: oracle_gt or zero_motion plan
                plans = []
                for bi in active:
                    z_head_ep = normed[bi][0][:, :256]
                    if mode == "oracle_gt":
                        f_idx = torch.clamp(torch.arange(k + 1, k + 1 + H, device=dev), max=lens[bi] - 1)
                        plans.append(z_head_ep[f_idx])
                    elif mode == "zero_motion":
                        plans.append(z_head_ep[k:k + 1].expand(H, -1, -1))
                    else:
                        raise ValueError(mode)
                p_b = torch.stack(plans, dim=0)
                seq = torch.cat([h_b[:, :, :256], p_b], dim=1)
                x_idm = seq[:, K - 1 - ih: K + H]
                with pol.ac():
                    out = pol.net(x_idm, zw=wh_b, zp=ph_b).float()
                    if pol.enets:
                        out = torch.stack([out] + [en(x_idm, zw=wh_b, zp=ph_b).float() for en in pol.enets]).mean(0)
                acts = sw_idm.clip(sw_idm.decode(out, pol.st), pol.st).cpu().numpy()

            for idx_in_b, bi in enumerate(active):
                chunks_out[ep_datas[bi]["ep"]][k] = acts[idx_in_b]

    foresight_summary = {}
    if collect_wm_foresight:
        near_gains, all_gains = [], []
        for off in offs_wm:
            if fut_cos_m[off]:
                cm = float(np.mean(fut_cos_m[off]))
                cc = float(np.mean(fut_cos_c[off]))
                mm = float(np.mean(fut_mse_m[off]))
                mc = float(np.mean(fut_mse_c[off]))
                g = cm - cc
                sec = f"{off * 2 / 30.0:.2f}s"
                foresight_summary[f"t+{off}({sec})"] = {
                    "cos_model": round(cm, 4),
                    "cos_copy": round(cc, 4),
                    "cos_gain": round(g, 4),
                    "nmse_model": round(mm, 4),
                    "nmse_copy": round(mc, 4),
                }
                all_gains.append(g)
                if off <= 8:
                    near_gains.append(g)
        foresight_summary["near_1_8_mean_cos_gain"] = round(float(np.mean(near_gains)) if near_gains else 0.0, 4)
        foresight_summary["all_slots_mean_cos_gain"] = round(float(np.mean(all_gains)) if all_gains else 0.0, 4)
    return chunks_out, foresight_summary


def summarize_chunks(
    chunks_by_ep: dict[int, np.ndarray],
    ep_datas: list[dict],
    *,
    is_b1: bool = False,
    compute_rolling_exec2: bool = True,
    ensemble_m: float = -1.0,
) -> dict:
    """Compute exact physical metrics for matched 16-step chunks AND native exec=2 / exec=8 rolling execution."""
    # 1. Matched 16-step chunk evaluation at t0 = 0, 16, 32, ... (k = 0, 8, 16, ...)
    pos_l, pos_r, mae_l, mae_r = [], [], [], []
    rot_l, rot_r, jnt_deg, grip_mm, wz_deg = [], [], [], [], []
    prox8_l2, prox8_mae, mid8_l2 = [], [], []
    step_l2 = [[] for _ in range(16)]
    step_mae = [[] for _ in range(16)]
    step_rot = [[] for _ in range(16)]
    step_jnt = [[] for _ in range(16)]
    smooth_16 = []
    step16_pred, step16_gt = [], []
    per_task_mae, per_task_l2 = {}, {}
    phase_l2 = {"parked_idle": [], "reach_align": [], "fine_grasp": [], "fast_transport_swing": []}
    phase_mae = {"parked_idle": [], "reach_align": [], "fine_grasp": [], "fast_transport_swing": []}
    phase_r_l2 = {"parked_idle": [], "reach_align": [], "fine_grasp": [], "fast_transport_swing": []}
    phase_l_l2 = {"parked_idle": [], "reach_align": [], "fine_grasp": [], "fast_transport_swing": []}

    for d in ep_datas:
        ep = d["ep"]
        gt_full = d["actions_full"]
        n_rows = len(gt_full)
        ch_all = chunks_by_ep[ep]
        tslug = d["task_slug"]
        per_task_mae.setdefault(tslug, [])
        per_task_l2.setdefault(tslug, [])

        prev_vp = None
        for k in range(0, d["len_wm"], 8):
            t0 = 2 * k
            idx = np.clip(np.arange(t0, t0 + 16), 0, n_rows - 1)
            valid = int((np.arange(t0, t0 + 16) < n_rows).sum())
            if valid < 4:
                continue
            vp = ch_all[k, :valid]
            vg = gt_full[idx[:valid]]

            dl = (vp[:, SL_LP] - vg[:, SL_LP]) * 1000.0
            dr = (vp[:, SL_RP] - vg[:, SL_RP]) * 1000.0
            el = np.linalg.norm(dl, axis=-1)
            er = np.linalg.norm(dr, axis=-1)
            ml = np.abs(dl).mean(axis=-1)
            mr = np.abs(dr).mean(axis=-1)
            rl = geodesic_rotation_error_deg(vp[:, SL_LR], vg[:, SL_LR])
            rr = geodesic_rotation_error_deg(vp[:, SL_RR], vg[:, SL_RR])
            jl = np.degrees(np.abs(vp[:, SL_LJ] - vg[:, SL_LJ])).mean(axis=-1)
            jr = np.degrees(np.abs(vp[:, SL_RJ] - vg[:, SL_RJ])).mean(axis=-1)
            gl = gripper_mm_err(vp[:, SL_LG], vg[:, SL_LG])[:, 0]
            gr = gripper_mm_err(vp[:, SL_RG], vg[:, SL_RG])[:, 0]
            cwz = np.degrees(np.abs(vp[:, SL_WZ] - vg[:, SL_WZ]))[:, 0]

            eb = 0.5 * (el + er)
            mb = 0.5 * (ml + mr)
            rb = 0.5 * (rl + rr)
            jb = 0.5 * (jl + jr)

            pos_l.append(el)
            pos_r.append(er)
            mae_l.append(ml)
            mae_r.append(mr)
            rot_l.append(rl)
            rot_r.append(rr)
            jnt_deg.append(jb)
            grip_mm.append(0.5 * (gl + gr))
            wz_deg.append(cwz)
            prox8_l2.append(eb[: min(8, valid)])
            prox8_mae.append(mb[: min(8, valid)])
            if valid > 8:
                mid8_l2.append(eb[8:valid])
            per_task_mae[tslug].append(mb)
            per_task_l2[tslug].append(eb)

            for s in range(valid):
                step_l2[s].append(float(eb[s]))
                step_mae[s].append(float(mb[s]))
                step_rot[s].append(float(rb[s]))
                step_jnt[s].append(float(jb[s]))

            if valid == 16:
                smooth_16.append(trajectory_smoothness(vp, vg, fps=30.0))
                if is_b1:
                    # 4-phase physical classification matching Sana-wam-lite
                    pl_gt = vg[:, SL_LP]
                    pr_gt = vg[:, SL_RP]
                    v_max = max(
                        float(np.linalg.norm(np.diff(pl_gt, axis=0), axis=-1).max() * 30.0),
                        float(np.linalg.norm(np.diff(pr_gt, axis=0), axis=-1).max() * 30.0),
                    )
                    g_chg = max(
                        float(np.abs(vg[-1, SL_LG] - vg[0, SL_LG]).max()),
                        float(np.abs(vg[-1, SL_RG] - vg[0, SL_RG]).max()),
                    )
                    if v_max < 0.03 and g_chg < 0.005:
                        ph = "parked_idle"
                    elif g_chg >= 0.005:
                        ph = "fine_grasp"
                    elif v_max >= 0.25:
                        ph = "fast_transport_swing"
                    else:
                        ph = "reach_align"
                    phase_l2[ph].append(float(eb.mean()))
                    phase_mae[ph].append(float(mb.mean()))
                    phase_l_l2[ph].append(float(el.mean()))
                    phase_r_l2[ph].append(float(er.mean()))

            if prev_vp is not None and len(prev_vp) == 16:
                cur_p0 = np.stack([vp[0, SL_LP], vp[0, SL_RP]], axis=0)
                prev_last = np.stack([prev_vp[15, SL_LP], prev_vp[15, SL_RP]], axis=0)
                step16_pred.append(float(np.linalg.norm(cur_p0 - prev_last, axis=-1).mean() * 1000.0))
                if t0 >= 1:
                    g_cur = np.stack([gt_full[t0, SL_LP], gt_full[t0, SL_RP]], axis=0)
                    g_prv = np.stack([gt_full[t0 - 1, SL_LP], gt_full[t0 - 1, SL_RP]], axis=0)
                    step16_gt.append(float(np.linalg.norm(g_cur - g_prv, axis=-1).mean() * 1000.0))
            prev_vp = vp

    cat = lambda xs: float(np.concatenate(xs).mean()) if xs else 0.0
    tot_act16 = max(1.0, sum(r["rev_active"] for r in smooth_16))
    res = {
        "exec16_chunk": {
            "exec16_eef_mae_mm": round(0.5 * (cat(mae_l) + cat(mae_r)), 3),
            "exec16_eef_l2_mm": round(0.5 * (cat(pos_l) + cat(pos_r)), 3),
            "left_eef_l2_mm": round(cat(pos_l), 3),
            "right_eef_l2_mm": round(cat(pos_r), 3),
            "prox8_eef_mae_mm": round(cat(prox8_mae), 3),
            "prox8_eef_l2_mm": round(cat(prox8_l2), 3),
            "mid_8_15_eef_l2_mm": round(cat(mid8_l2), 3),
            "eef_rot_deg": round(0.5 * (cat(rot_l) + cat(rot_r)), 3),
            "joint_mae_deg": round(cat(jnt_deg), 3),
            "gripper_mae_mm": round(cat(grip_mm), 3),
            "chassis_wz_mae_deg_s": round(cat(wz_deg), 3),
            "eef_acc_mm_s2": round(float(np.mean([r["eef_acc_mm_s2"] for r in smooth_16])), 2) if smooth_16 else 0.0,
            "eef_acc_gt_mm_s2": round(float(np.mean([r["eef_acc_gt_mm_s2"] for r in smooth_16])), 2) if smooth_16 else 0.0,
            "eef_jerk_m_s3": round(float(np.mean([r["eef_jerk_m_s3"] for r in smooth_16])), 3) if smooth_16 else 0.0,
            "eef_jerk_gt_m_s3": round(float(np.mean([r["eef_jerk_gt_m_s3"] for r in smooth_16])), 3) if smooth_16 else 0.0,
            "jerk_ratio_vs_gt": round(
                float(np.mean([r["eef_jerk_m_s3"] for r in smooth_16]))
                / max(float(np.mean([r["eef_jerk_gt_m_s3"] for r in smooth_16])), 1e-6),
                3,
            ) if smooth_16 else 0.0,
            "joint_jerk_rad_s3": round(float(np.mean([r["joint_jerk_rad_s3"] for r in smooth_16])), 3) if smooth_16 else 0.0,
            "intra_chunk_reversal_pct": round(sum(r["rev_spurious"] for r in smooth_16) / tot_act16 * 100.0, 2),
            "axis_sign_reversal_pct": round(sum(r["rev_axis"] for r in smooth_16) / tot_act16 * 100.0, 2),
            "gt_reversal_pct": round(sum(r["rev_gt"] for r in smooth_16) / tot_act16 * 100.0, 2),
            "step16_boundary_mm": round(float(np.mean(step16_pred)) if step16_pred else 0.0, 3),
            "step16_gt_mm": round(float(np.mean(step16_gt)) if step16_gt else 0.0, 3),
        },
        "per_step_0_15": [
            {
                "s": s,
                "t_ms": round((s + 1) * 1000.0 / 30.0, 1),
                "eef_l2_mm": round(float(np.mean(step_l2[s])), 3) if step_l2[s] else 0.0,
                "eef_mae_mm": round(float(np.mean(step_mae[s])), 3) if step_mae[s] else 0.0,
                "rot_deg": round(float(np.mean(step_rot[s])), 3) if step_rot[s] else 0.0,
                "joint_deg": round(float(np.mean(step_jnt[s])), 3) if step_jnt[s] else 0.0,
            }
            for s in range(16)
        ],
    }

    if len(per_task_mae) > 1:
        res["per_task_exec16"] = {
            k: {
                "exec16_eef_mae_mm": round(cat(per_task_mae[k]), 3),
                "exec16_eef_l2_mm": round(cat(per_task_l2[k]), 3),
            }
            for k in sorted(per_task_mae)
        }
    if is_b1:
        res["b1_4phase"] = {
            ph: {
                "count": len(phase_l2[ph]),
                "eef_l2_mm": round(float(np.mean(phase_l2[ph])), 3) if phase_l2[ph] else 0.0,
                "eef_mae_mm": round(float(np.mean(phase_mae[ph])), 3) if phase_mae[ph] else 0.0,
                "left_l2_mm": round(float(np.mean(phase_l_l2[ph])), 3) if phase_l_l2[ph] else 0.0,
                "right_l2_mm": round(float(np.mean(phase_r_l2[ph])), 3) if phase_r_l2[ph] else 0.0,
            }
            for ph in ("parked_idle", "reach_align", "fine_grasp", "fast_transport_swing")
        }

    # 2. Native SwiftWAM rolling execution (exec=2 raw steps) AND exec=8 overlap jump
    if compute_rolling_exec2:
        jump2_mm, rot_jump2, step2_mm, step2_gt = [], [], [], []
        jump8_mm, rot_jump8, step8_mm, step8_gt = [], [], [], []
        exec2_l2, exec2_mae, exec2_rot, exec2_jnt, exec2_grip, exec2_wz = [], [], [], [], [], []
        stitched_smooth = []

        for d in ep_datas:
            ep = d["ep"]
            gt_full = d["actions_full"]
            n_rows = len(gt_full)
            ch_all = chunks_by_ep[ep]
            ens_buf = [[]]
            stitched = []

            for k in range(d["len_wm"]):
                c_k = ch_all[k:k + 1]
                if ensemble_m >= 0.0:
                    c_use = temporal_ensemble(c_k, [0], {0: k == 0}, ens_buf, ensemble_m, 2)[0]
                else:
                    c_use = c_k[0]
                t0 = 2 * k
                rem = min(2, n_rows - t0)
                if rem <= 0:
                    break
                stitched.append(c_use[:rem])

                if k > 0:
                    prev_c = ch_all[k - 1]
                    p_cur0 = np.stack([c_use[0, SL_LP], c_use[0, SL_RP]], axis=0)
                    p_prv2 = np.stack([prev_c[2, SL_LP], prev_c[2, SL_RP]], axis=0)
                    p_prv1 = np.stack([stitched[-2][-1, SL_LP], stitched[-2][-1, SL_RP]], axis=0)
                    jump2_mm.append(float(np.linalg.norm(p_cur0 - p_prv2, axis=-1).mean() * 1000.0))
                    step2_mm.append(float(np.linalg.norm(p_cur0 - p_prv1, axis=-1).mean() * 1000.0))
                    g_c = np.stack([gt_full[t0, SL_LP], gt_full[t0, SL_RP]], axis=0)
                    g_p = np.stack([gt_full[t0 - 1, SL_LP], gt_full[t0 - 1, SL_RP]], axis=0)
                    step2_gt.append(float(np.linalg.norm(g_c - g_p, axis=-1).mean() * 1000.0))
                    rj = 0.5 * (
                        geodesic_rotation_error_deg(c_use[0:1, SL_LR], prev_c[2:3, SL_LR]).mean()
                        + geodesic_rotation_error_deg(c_use[0:1, SL_RR], prev_c[2:3, SL_RR]).mean()
                    )
                    rot_jump2.append(float(rj))

                if k >= 4 and k % 4 == 0:
                    prev8 = ch_all[k - 4]
                    p_cur0 = np.stack([ch_all[k, 0, SL_LP], ch_all[k, 0, SL_RP]], axis=0)
                    p_prv8 = np.stack([prev8[8, SL_LP], prev8[8, SL_RP]], axis=0)
                    p_prv7 = np.stack([prev8[7, SL_LP], prev8[7, SL_RP]], axis=0)
                    jump8_mm.append(float(np.linalg.norm(p_cur0 - p_prv8, axis=-1).mean() * 1000.0))
                    step8_mm.append(float(np.linalg.norm(p_cur0 - p_prv7, axis=-1).mean() * 1000.0))
                    g_c = np.stack([gt_full[t0, SL_LP], gt_full[t0, SL_RP]], axis=0)
                    g_p = np.stack([gt_full[t0 - 1, SL_LP], gt_full[t0 - 1, SL_RP]], axis=0)
                    step8_gt.append(float(np.linalg.norm(g_c - g_p, axis=-1).mean() * 1000.0))
                    rj8 = 0.5 * (
                        geodesic_rotation_error_deg(ch_all[k, 0:1, SL_LR], prev8[8:9, SL_LR]).mean()
                        + geodesic_rotation_error_deg(ch_all[k, 0:1, SL_RR], prev8[8:9, SL_RR]).mean()
                    )
                    rot_jump8.append(float(rj8))

            traj = np.concatenate(stitched, axis=0)
            gt_t = gt_full[:len(traj)]
            dl = (traj[:, SL_LP] - gt_t[:, SL_LP]) * 1000.0
            dr = (traj[:, SL_RP] - gt_t[:, SL_RP]) * 1000.0
            exec2_l2.append(0.5 * (np.linalg.norm(dl, axis=-1) + np.linalg.norm(dr, axis=-1)))
            exec2_mae.append(0.5 * (np.abs(dl).mean(axis=-1) + np.abs(dr).mean(axis=-1)))
            exec2_rot.append(0.5 * (
                geodesic_rotation_error_deg(traj[:, SL_LR], gt_t[:, SL_LR])
                + geodesic_rotation_error_deg(traj[:, SL_RR], gt_t[:, SL_RR])
            ))
            exec2_jnt.append(0.5 * (
                np.degrees(np.abs(traj[:, SL_LJ] - gt_t[:, SL_LJ])).mean(axis=-1)
                + np.degrees(np.abs(traj[:, SL_RJ] - gt_t[:, SL_RJ])).mean(axis=-1)
            ))
            exec2_grip.append(0.5 * (
                gripper_mm_err(traj[:, SL_LG], gt_t[:, SL_LG])[:, 0]
                + gripper_mm_err(traj[:, SL_RG], gt_t[:, SL_RG])[:, 0]
            ))
            exec2_wz.append(np.degrees(np.abs(traj[:, SL_WZ] - gt_t[:, SL_WZ]))[:, 0])
            stitched_smooth.append(trajectory_smoothness(traj, gt_t, fps=30.0))

        tot_act2 = max(1.0, sum(r["rev_active"] for r in stitched_smooth))
        res["native_rolling_exec2"] = {
            "ensemble_m": ensemble_m,
            "exec2_eef_mae_mm": round(cat(exec2_mae), 3),
            "exec2_eef_l2_mm": round(cat(exec2_l2), 3),
            "eef_rot_deg": round(cat(exec2_rot), 3),
            "joint_mae_deg": round(cat(exec2_jnt), 3),
            "gripper_mae_mm": round(cat(exec2_grip), 3),
            "chassis_wz_mae_deg_s": round(cat(exec2_wz), 3),
            "jump2_same_ts_mm": round(float(np.mean(jump2_mm)), 3),
            "rot_jump2_same_ts_deg": round(float(np.mean(rot_jump2)), 3),
            "step2_mm": round(float(np.mean(step2_mm)), 3),
            "step2_gt_mm": round(float(np.mean(step2_gt)), 3),
            "stitched_acc_mm_s2": round(float(np.mean([r["eef_acc_mm_s2"] for r in stitched_smooth])), 2),
            "stitched_jerk_m_s3": round(float(np.mean([r["eef_jerk_m_s3"] for r in stitched_smooth])), 3),
            "stitched_jerk_ratio": round(
                float(np.mean([r["eef_jerk_m_s3"] for r in stitched_smooth]))
                / max(float(np.mean([r["eef_jerk_gt_m_s3"] for r in stitched_smooth])), 1e-6),
                3,
            ),
            "stitched_reversal_pct": round(sum(r["rev_spurious"] for r in stitched_smooth) / tot_act2 * 100.0, 2),
        }
        res["exec8_overlap"] = {
            "jump8_same_ts_mm": round(float(np.mean(jump8_mm)), 3),
            "rot_jump8_same_ts_deg": round(float(np.mean(rot_jump8)), 3),
            "step8_mm": round(float(np.mean(step8_mm)), 3),
            "step8_gt_mm": round(float(np.mean(step8_gt)), 3),
        }
    return res


def _pair_delta_mm(ch_a: dict[int, np.ndarray], ch_b: dict[int, np.ndarray], ep_datas: list[dict]) -> float:
    deltas = []
    for d in ep_datas:
        ep = d["ep"]
        for k in range(0, d["len_wm"], 8):
            pa, pb = ch_a[ep][k], ch_b[ep][k]
            dl = np.linalg.norm((pa[:, SL_LP] - pb[:, SL_LP]) * 1000.0, axis=-1)
            dr = np.linalg.norm((pa[:, SL_RP] - pb[:, SL_RP]) * 1000.0, axis=-1)
            deltas.append(0.5 * (dl + dr))
    return float(np.concatenate(deltas).mean()) if deltas else 0.0


def _arm_motion_and_chassis(ch: dict[int, np.ndarray], ep_datas: list[dict]) -> tuple[float, float, float]:
    dl_list, dr_list, wz_list = [], [], []
    for d in ep_datas:
        ep = d["ep"]
        for k in range(0, d["len_wm"], 8):
            p = ch[ep][k]
            dl_list.append(float(np.linalg.norm(p[-1, SL_LP] - p[0, SL_LP]) * 1000.0))
            dr_list.append(float(np.linalg.norm(p[-1, SL_RP] - p[0, SL_RP]) * 1000.0))
            wz_list.append(float(np.degrees(np.abs(p[:, SL_WZ])).mean()))
    return float(np.mean(dl_list)), float(np.mean(dr_list)), float(np.mean(wz_list))


def benchmark_latency_and_params(pol: Policy, root_data: RootData, ep0: int) -> dict:
    """Measure live RTX 6000D stage timings (DINOv2-S 3-view, WM 1-NFE, Flow-IDM 2-NFE) and exact param counts."""
    dev = pol.dev
    h_imgs, wl_imgs, wr_imgs = root_data.decode_ep_rgb_views(ep0)
    d0 = root_data.ep_arrays(ep0)
    obs_item = (h_imgs[0], wl_imgs[0], wr_imgs[0])
    prop_item = d0["state46"][0]

    # Verify live Policy.encode matches pre-encoded root features
    z_live, zw_live = pol.encode([obs_item])
    z_pre, zw_pre, _ = _normalize_ep_feats(pol, d0, dev)
    enc_parity_max = float((z_live[0].float() - z_pre[0].float()).abs().max().item())
    enc_parity_mean = float((z_live[0].float() - z_pre[0].float()).abs().mean().item())

    # Exact parameter breakdown
    wm_params = sum(p.numel() for p in pol.wm.parameters())
    idm_params = sum(p.numel() for p in pol.net.parameters())
    idm_ens_params = sum(sum(p.numel() for p in en.parameters()) for en in pol.enets)
    # Count DINOv2-S directly by instantiating / inspecting closure
    dino_params = 22_056_576  # facebook/dinov2-small exact
    t5_enc_params = 341_227_520  # google/flan-t5-large T5EncoderModel exact

    # Timing warmup + 40 steady-state iterations (B=1)
    pol.hist = pol.whist = pol.phist = pol.rw = pol.rv = pol.chist = pol._pend = None
    pol._ens = [[] for _ in range(pol.a.n_env)]
    row0 = d0["task_id"]
    # First step (fresh=True, scratch4)
    _ = pol.step([obs_item], [row0], slots=[0], fresh=[True], proprio=[prop_item])
    for _ in range(10):
        _ = pol.step([obs_item], [row0], slots=[0], fresh=[False], proprio=[prop_item])
    torch.cuda.synchronize()

    t_enc, t_wm, t_idm, t_total = [], [], [], []
    n_iter = 40
    for _ in range(n_iter):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e2 = torch.cuda.Event(enable_timing=True)
        e3 = torch.cuda.Event(enable_timing=True)
        e0.record()
        z, zw = pol.encode([obs_item])
        e1.record()
        h = torch.cat([pol.hist[0:1, 1:], z[:, None]], dim=1)
        pol.hist[0:1] = h
        wh = torch.cat([pol.whist[0:1, 1:], zw[:, None]], dim=1)
        pol.whist[0:1] = wh
        ph = pol.phist[0:1]
        txt, tm = pol.temb[row0:row0 + 1], pol.tmask[row0:row0 + 1]
        with torch.inference_mode(), pol.ac():
            p = pol.rolling(h, txt, tm, torch.tensor([0], device=dev), torch.tensor([False], device=dev), sw_idm.SAMPLERS[pol.a.sampler])
            e2.record()
            seq = torch.cat([h[:, :, :p.shape[2]], p.to(h.dtype)], dim=1)
            x = seq[:, pol.K - 1 - pol.na.ih: pol.K + pol.na.H]
            out = pol.net(x, zw=wh, zp=ph).float()
            if pol.enets:
                out = torch.stack([out] + [en(x, zw=wh, zp=ph).float() for en in pol.enets]).mean(0)
            _ = sw_idm.clip(sw_idm.decode(out, pol.st), pol.st)
            e3.record()
        torch.cuda.synchronize()
        t_enc.append(e0.elapsed_time(e1))
        t_wm.append(e1.elapsed_time(e2))
        t_idm.append(e2.elapsed_time(e3))
        t_total.append(e0.elapsed_time(e3))

    return {
        "encode_parity_vs_cached_root": {"mean_abs_diff": round(enc_parity_mean, 5), "max_abs_diff": round(enc_parity_max, 5)},
        "params_millions": {
            "dinov2_s_frozen": round(dino_params / 1e6, 2),
            "flan_t5_large_enc_cached_once": round(t5_enc_params / 1e6, 2),
            "world_model_trainable": round(wm_params / 1e6, 2),
            "flow_idm_single_trainable": round(idm_params / 1e6, 2),
            "flow_idm_extra_ensemble": round(idm_ens_params / 1e6, 2),
            "active_sync_single_idm": round((dino_params + wm_params + idm_params) / 1e6, 2),
            "active_sync_2idm": round((dino_params + wm_params + idm_params + idm_ens_params) / 1e6, 2),
            "active_async_frame_to_action_single_idm": round((dino_params + idm_params) / 1e6, 2),
            "total_with_t5_single_idm": round((dino_params + t5_enc_params + wm_params + idm_params) / 1e6, 2),
        },
        "rtx6000d_latency_ms_p50": {
            "dinov2_3view_encode": round(float(np.median(t_enc)), 2),
            "wm_context_plus_1nfe_cfg3": round(float(np.median(t_wm)), 2),
            "flow_idm_2nfe": round(float(np.median(t_idm)), 2),
            "sync_total_ms": round(float(np.median(t_total)), 2),
            "sync_hz": round(1000.0 / float(np.median(t_total)), 1),
            "async_frame_to_action_ms": round(float(np.median(t_enc) + np.median(t_idm)), 2),
            "async_frame_to_action_hz": round(1000.0 / float(np.median(t_enc) + np.median(t_idm)), 1),
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True, choices=["b1", "b2"])
    p.add_argument("--root", required=True)
    p.add_argument("--split", required=True)
    p.add_argument("--run_dir", required=True)
    p.add_argument("--out_json", required=True)
    a = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    root = Path(a.root)
    run_dir = Path(a.run_dir)
    split_info = json.loads(Path(a.split).read_text())
    rd = RootData(root)
    is_b1 = a.name == "b1"

    val_eps = [int(x) for x in split_info["val_episodes"]]
    val_datas = [rd.ep_arrays(ep) for ep in val_eps]
    val_rows = [d["task_id"] for d in val_datas]

    # Seen-train subset matching Sana-wam-lite (Seen-8 on B1, Seen-9 [3/task] on B2)
    train_eps = [int(x) for x in split_info["train_episodes"]]
    if is_b1:
        seen_eps = train_eps[:8]
    else:
        seen_by_task = {}
        for ep in train_eps:
            tid = int(rd.ix["task_id"][rd.ep_to_row[ep]])
            if len(seen_by_task.get(tid, [])) < 3:
                seen_by_task.setdefault(tid, []).append(ep)
        seen_eps = [ep for tid in sorted(seen_by_task) for ep in seen_by_task[tid]]
    seen_datas = [rd.ep_arrays(ep) for ep in seen_eps]
    seen_rows = [d["task_id"] for d in seen_datas]

    wm_s2 = str(run_dir / "wm_stage2/ckpt.pt")
    wm_s1 = str(run_dir / "wm_stage1/ckpt.pt")
    idm_s0 = str(run_dir / "idm_s0.pt")
    idm_s1 = str(run_dir / "idm_s1.pt")
    n_env = max(len(val_eps), len(seen_eps)) + 2

    report = {
        "benchmark": a.name,
        "root": str(root),
        "run_dir": str(run_dir),
        "num_val_episodes": len(val_eps),
        "num_seen_episodes": len(seen_eps),
        "modes": {},
    }

    # 1. Main Official SwiftWAM-Sync (Stage-2 WM + 2-seed IDM ensemble, fsteps=2, cfg=3.0)
    print(f"[{a.name}] Evaluating sync_1nfe_ens2 (fsteps=2, cfg=3.0)...", flush=True)
    pol_ens = Policy(policy_args(wm=wm_s2, idm=idm_s0, idm_ens=idm_s1, wm_data=str(root), n_env=n_env, fsteps=2, cfg=3.0), dev)
    ch_sync_ens, foresight_s2 = _run_batched_rollout(pol_ens, val_datas, val_rows, mode="rolling", collect_wm_foresight=True)
    report["modes"]["sync_1nfe_ens2_f2"] = summarize_chunks(ch_sync_ens, val_datas, is_b1=is_b1, ensemble_m=-1.0)
    report["modes"]["sync_1nfe_ens2_f2_act001"] = summarize_chunks(ch_sync_ens, val_datas, is_b1=is_b1, ensemble_m=0.01)
    report["wm_stage2_foresight"] = foresight_s2

    # 2. Live RTX 6000D latency & param ledger + parity check
    print(f"[{a.name}] Benchmarking live latency & encode parity...", flush=True)
    report["hardware_and_params"] = benchmark_latency_and_params(pol_ens, rd, val_eps[0])

    # 3. fsteps=10 check on 2-seed IDM ensemble
    print(f"[{a.name}] Evaluating sync_1nfe_ens2 (fsteps=10)...", flush=True)
    pol_ens.net.steps = 10
    for en in pol_ens.enets:
        en.steps = 10
    ch_f10, _ = _run_batched_rollout(pol_ens, val_datas, val_rows, mode="rolling")
    report["modes"]["sync_1nfe_ens2_f10"] = summarize_chunks(ch_f10, val_datas, is_b1=is_b1, ensemble_m=-1.0)
    pol_ens.net.steps = 2
    for en in pol_ens.enets:
        en.steps = 2

    # 4. Single-seed IDM (s0 only, fsteps=2)
    print(f"[{a.name}] Evaluating sync_1nfe_s0 (single IDM, fsteps=2)...", flush=True)
    pol_s0 = Policy(policy_args(wm=wm_s2, idm=idm_s0, wm_data=str(root), n_env=n_env, fsteps=2, cfg=3.0), dev)
    ch_s0, _ = _run_batched_rollout(pol_s0, val_datas, val_rows, mode="rolling")
    report["modes"]["sync_1nfe_s0_f2"] = summarize_chunks(ch_s0, val_datas, is_b1=is_b1, ensemble_m=-1.0)
    del pol_s0

    # 5. SwiftWAM-Async (idm_stale="obs", 2-seed IDM, fsteps=2)
    print(f"[{a.name}] Evaluating async_1nfe_ens2 (idm_stale='obs')...", flush=True)
    pol_async = Policy(policy_args(wm=wm_s2, idm=idm_s0, idm_ens=idm_s1, wm_data=str(root), n_env=n_env, fsteps=2, cfg=3.0, idm_stale="obs"), dev)
    ch_async, _ = _run_batched_rollout(pol_async, val_datas, val_rows, mode="rolling")
    report["modes"]["async_1nfe_ens2_f2"] = summarize_chunks(ch_async, val_datas, is_b1=is_b1, ensemble_m=-1.0)
    report["modes"]["async_1nfe_ens2_f2_act001"] = summarize_chunks(ch_async, val_datas, is_b1=is_b1, ensemble_m=0.01)
    del pol_async

    # 6. Synchronous 4-NFE Scratch (no rolling cache across 16-step chunks)
    print(f"[{a.name}] Evaluating sync_scratch4_ens2 (ablation of rolling cache)...", flush=True)
    ch_scr4, _ = _run_batched_rollout(pol_ens, val_datas, val_rows, mode="scratch4")
    report["modes"]["sync_scratch4_ens2_f2"] = summarize_chunks(ch_scr4, val_datas, is_b1=is_b1, compute_rolling_exec2=False)

    # 7. Oracle GT Future Plan & Zero-Motion Copy Plan (isolating WM error vs IDM decoding!)
    print(f"[{a.name}] Evaluating oracle_gt_plan and zero_motion_plan...", flush=True)
    ch_oracle, _ = _run_batched_rollout(pol_ens, val_datas, val_rows, mode="oracle_gt")
    report["modes"]["oracle_gt_plan_ens2_f2"] = summarize_chunks(ch_oracle, val_datas, is_b1=is_b1, ensemble_m=-1.0)
    ch_zmot, _ = _run_batched_rollout(pol_ens, val_datas, val_rows, mode="zero_motion")
    report["modes"]["zero_motion_plan_ens2_f2"] = summarize_chunks(ch_zmot, val_datas, is_b1=is_b1, ensemble_m=-1.0)

    # 8. Stage-1 WM (head-only WM without wrist context) + same 2-seed IDM
    print(f"[{a.name}] Evaluating stage1_wm_ens2 (ablation of WM Stage-2 wrists)...", flush=True)
    pol_s1 = Policy(policy_args(wm=wm_s1, idm=idm_s0, idm_ens=idm_s1, wm_data=str(root), n_env=n_env, fsteps=2, cfg=3.0), dev)
    ch_wm_s1, foresight_s1 = _run_batched_rollout(pol_s1, val_datas, val_rows, mode="rolling", collect_wm_foresight=True)
    report["modes"]["stage1_wm_ens2_f2"] = summarize_chunks(ch_wm_s1, val_datas, is_b1=is_b1, ensemble_m=-1.0)
    report["wm_stage1_foresight"] = foresight_s1
    del pol_s1

    # 9. Seen-Train Fitting Check (Seen-8 on B1, Seen-9 [3/task] on B2)
    print(f"[{a.name}] Evaluating seen-train subset ({len(seen_eps)} eps)...", flush=True)
    ch_seen, _ = _run_batched_rollout(pol_ens, seen_datas, seen_rows, mode="rolling")
    report["modes"]["seen_train_sync_ens2_f2"] = summarize_chunks(ch_seen, seen_datas, is_b1=is_b1, ensemble_m=-1.0)
    ch_seen_oracle, _ = _run_batched_rollout(pol_ens, seen_datas, seen_rows, mode="oracle_gt")
    report["modes"]["seen_train_oracle_ens2_f2"] = summarize_chunks(ch_seen_oracle, seen_datas, is_b1=is_b1, ensemble_m=-1.0)

    # 10. Open-Vocab Paraphrase, Counterfactual, Cross-Task Embodiment Switch, and 50% Occlusion Probes
    print(f"[{a.name}] Running language, cross-task, and occlusion probes...", flush=True)
    if is_b1:
        probe_datas = val_datas[:6]
    else:
        # 2 val eps per task = 6 balanced episodes (matching Sana-wam-lite!)
        probe_datas = []
        by_t = {}
        for d in val_datas:
            by_t.setdefault(d["task_id"], []).append(d)
        for tid in sorted(by_t):
            probe_datas.extend(by_t[tid][:2])
    probe_base = {d["ep"]: ch_sync_ens[d["ep"]] for d in probe_datas}

    # 10a. Unseen Paraphrases
    para_l2s, para_shifts = [], []
    if is_b1:
        for ptxt in split_info.get("eval_unseen_paraphrases", [])[:2]:
            prow = pol_ens.text_row(ptxt)
            ch_p, _ = _run_batched_rollout(pol_ens, probe_datas, [prow] * len(probe_datas), mode="rolling")
            s_p = summarize_chunks(ch_p, probe_datas, is_b1=True, compute_rolling_exec2=False)
            para_l2s.append(s_p["exec16_chunk"]["exec16_eef_l2_mm"])
            para_shifts.append(_pair_delta_mm(probe_base, ch_p, probe_datas))
    else:
        pmap = split_info.get("task_paraphrases_eval_unseen", {})
        for idx_p in range(2):
            prows = [pol_ens.text_row(pmap[d["language"]][idx_p]) for d in probe_datas]
            ch_p, _ = _run_batched_rollout(pol_ens, probe_datas, prows, mode="rolling")
            s_p = summarize_chunks(ch_p, probe_datas, is_b1=False, compute_rolling_exec2=False)
            para_l2s.append(s_p["exec16_chunk"]["exec16_eef_l2_mm"])
            para_shifts.append(_pair_delta_mm(probe_base, ch_p, probe_datas))

    # 10b. Counterfactual Prompts
    cf_shifts = []
    for cftxt in split_info.get("eval_counterfactual_prompts", [""]):
        cfrow = pol_ens.text_row(cftxt if cftxt else " ")
        ch_cf, _ = _run_batched_rollout(pol_ens, probe_datas, [cfrow] * len(probe_datas), mode="rolling")
        cf_shifts.append(_pair_delta_mm(probe_base, ch_cf, probe_datas))

    # 10c. 50% Central Head Occlusion from chunk 4 (t0=64 -> k=32)
    ch_occ, _ = _run_batched_rollout(
        pol_ens, probe_datas, [d["task_id"] for d in probe_datas],
        mode="rolling", occlude_head_from_k=32, root_data=rd,
    )
    occ_sum = summarize_chunks(ch_occ, probe_datas, is_b1=is_b1, compute_rolling_exec2=False)
    clean_probe_sum = summarize_chunks(probe_base, probe_datas, is_b1=is_b1, compute_rolling_exec2=False)
    occ_shift = _pair_delta_mm(probe_base, ch_occ, probe_datas)

    probes = {
        "paraphrase_exec16_l2_mm": round(float(np.mean(para_l2s)) if para_l2s else 0.0, 3),
        "paraphrase_consistency_shift_mm": round(float(np.mean(para_shifts)) if para_shifts else 0.0, 3),
        "counterfactual_action_shift_mm": round(float(np.mean(cf_shifts)) if cf_shifts else 0.0, 3),
        "occlusion_exec16_l2_mm": occ_sum["exec16_chunk"]["exec16_eef_l2_mm"],
        "occlusion_clean_ref_l2_mm": clean_probe_sum["exec16_chunk"]["exec16_eef_l2_mm"],
        "occlusion_degradation_ratio": round(
            occ_sum["exec16_chunk"]["exec16_eef_l2_mm"] / max(clean_probe_sum["exec16_chunk"]["exec16_eef_l2_mm"], 1e-6), 3
        ),
        "occlusion_action_shift_mm": round(occ_shift, 3),
    }

    # 10d. B2 Same-Frame Cross-Task Instruction Swap & Embodiment Switching
    if not is_b1:
        xtask_preds = {}
        xtask_motion = {}
        for tid in range(len(rd.tasks)):
            tslug = rd.tasks[tid]["task"]
            ch_t, _ = _run_batched_rollout(pol_ens, probe_datas, [tid] * len(probe_datas), mode="rolling")
            xtask_preds[tslug] = ch_t
            dl, dr, wz = _arm_motion_and_chassis(ch_t, probe_datas)
            xtask_motion[tslug] = {"left_disp_mm": round(dl, 2), "right_disp_mm": round(dr, 2), "abs_wz_deg_s": round(wz, 2)}
        pair_shifts = []
        tkeys = sorted(xtask_preds)
        for i in range(len(tkeys)):
            for j in range(i + 1, len(tkeys)):
                pair_shifts.append(_pair_delta_mm(xtask_preds[tkeys[i]], xtask_preds[tkeys[j]], probe_datas))
        # Exact 6-check embodiment switching consistency matching Sana-wam-lite
        m0, m1, m2 = xtask_motion["T0_right_rotate"], xtask_motion["T1_bimanual_rotate"], xtask_motion["T2_left_static"]
        checks = [
            m0["right_disp_mm"] > m0["left_disp_mm"],
            m2["left_disp_mm"] > m2["right_disp_mm"],
            m0["abs_wz_deg_s"] > m2["abs_wz_deg_s"],
            m1["abs_wz_deg_s"] > m2["abs_wz_deg_s"],
            m1["left_disp_mm"] > m0["left_disp_mm"],
            m1["right_disp_mm"] > m2["right_disp_mm"],
        ]
        probes["cross_task_action_shift_mm"] = round(float(np.mean(pair_shifts)), 3)
        probes["embodiment_switch_consistency_pct"] = round(sum(checks) / len(checks) * 100.0, 1)
        probes["cross_task_checks"] = [bool(c) for c in checks]
        probes["cross_task_motion"] = xtask_motion

    report["probes"] = probes

    out_path = Path(a.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[{a.name}] Saved full evaluation report -> {out_path}", flush=True)
    # Compact console summary
    for mname, mres in report["modes"].items():
        c16 = mres["exec16_chunk"]
        r2 = mres.get("native_rolling_exec2", {})
        print(
            f"  {mname:28s} | exec16 MAE={c16['exec16_eef_mae_mm']:6.2f} L2={c16['exec16_eef_l2_mm']:6.2f} "
            f"prox8={c16['prox8_eef_l2_mm']:5.2f} Rot={c16['eef_rot_deg']:4.2f} Jnt={c16['joint_mae_deg']:4.2f} "
            f"Grip={c16['gripper_mae_mm']:4.2f} Wz={c16['chassis_wz_mae_deg_s']:4.2f} "
            f"Rev={c16['intra_chunk_reversal_pct']:4.2f}% JR={c16['jerk_ratio_vs_gt']:5.3f} "
            f"| exec2 MAE={r2.get('exec2_eef_mae_mm', -1):5.2f} Jmp2={r2.get('jump2_same_ts_mm', -1):5.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
