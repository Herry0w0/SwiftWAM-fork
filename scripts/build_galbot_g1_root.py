"""Build a zero-leakage SwiftWAM feature root directly from a Galbot G1 LeRobot v3.0 dataset.

Layout matches docs/DATA.md, swiftwam/data.py, swiftwam/encode.py, and swiftwam/idm.py:
  <out>/meta/tasks.json
  <out>/meta/index.npz               (demo_start, demo_len, task_id, demo, split)
  <out>/meta/actions.npy             float32 (N, 35)   actions at stride 2 (15 Hz)
  <out>/meta/states/state46.npy      float32 (N, 46)   46-D proprioception at stride 2 (15 Hz)
  <out>/meta/paraphrases_train.json  training-only paraphrases (never eval_unseen!)
  <out>/h5/galbot_g1/<task>_demo.hdf5  data/demo_<ep>/actions float32 (T_raw, 35) full 30 Hz actions
  <out>/feats/dinov2_vits14{,_wl,_wr}/feats.npy + info.json + done_*.txt
  <out>/feats/dinov2_vits14hwf/info.json  (via `python -m swiftwam.encode --views wl,wr --view_name hwf --mmap_parts`)
  <out>/text/flan-t5-large_para64.pt      (via `python -m swiftwam.encode --text ...`)

Usage:
  python scripts/build_galbot_g1_root.py meta   --dataset <dir> --split <split.json> --out <root>
  python scripts/build_galbot_g1_root.py alloc  --out <root>
  python scripts/build_galbot_g1_root.py encode --dataset <dir> --out <root> --shard 0 --nshard 2
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
import torch

from swiftwam.encode import ENCODERS
from swiftwam.render_robotwin import to256

SUITE = "galbot_g1"
STRIDE = 2
ENC = "dinov2_vits14"
IMG = 224
LAYERS = [3, 6, 9, 12]
VIEW_COLS = {
    "rgb": "observation.images.head_left",
    "wl": "observation.images.left_arm",
    "wr": "observation.images.right_arm",
}
VIDEO_LOC_FIELDS = ("chunk_index", "file_index", "from_timestamp", "to_timestamp")


def _read_episodes_v3(dataset: Path) -> list[dict]:
    cols = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index"]
    for col in VIEW_COLS.values():
        cols += [f"videos/{col}/{f}" for f in VIDEO_LOC_FIELDS]
    entries = []
    for p in sorted((dataset / "meta" / "episodes").glob("chunk-*/file-*.parquet")):
        entries.extend(pq.read_table(p, columns=cols).to_pylist())
    return sorted(entries, key=lambda e: int(e["episode_index"]))


def _col_matrix(table, col: str) -> np.ndarray:
    c = table[col].combine_chunks()
    vals = c.flatten() if hasattr(c, "flatten") else c
    return np.asarray(vals, dtype=np.float32).reshape(len(c), -1)


def _decode_strided_frames(video_path: Path, frame_indices: np.ndarray, fps: float, start_time: float) -> np.ndarray:
    """Decode sorted uint8 RGB frames [n, 256, 256, 3] resized via render_robotwin.to256 (cv2.INTER_AREA)."""
    wanted = np.asarray(frame_indices, dtype=np.int64)
    wanted_set = set(wanted.tolist())
    max_target = int(wanted.max())
    frames: dict[int, np.ndarray] = {}
    latest = None
    with av.open(str(video_path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        sec_per_tick = float(stream.time_base)
        if start_time > 0.0:
            container.seek(int(start_time / sec_per_tick), stream=stream, backward=True)
        for frame in container.decode(stream):
            idx = int(round((frame.pts * sec_per_tick - start_time) * fps))
            if idx < 0:
                continue
            latest = frame
            if idx in wanted_set and idx not in frames:
                frames[idx] = to256(frame.to_ndarray(format="rgb24"), 256)
            if idx >= max_target and len(frames) == len(wanted_set):
                break
    fallback = to256(latest.to_ndarray(format="rgb24"), 256) if len(frames) < len(wanted_set) else None
    out = np.stack([frames.get(int(i), fallback) for i in wanted], axis=0)
    assert out.dtype == np.uint8 and out.shape == (len(wanted), 256, 256, 3), out.shape
    return out


def cmd_meta(a):
    dataset = Path(a.dataset)
    out = Path(a.out)
    split_info = json.loads(Path(a.split).read_text())
    layout = json.loads((dataset / "meta" / "info.json").read_text())
    fps = float(layout["fps"])
    entries = _read_episodes_v3(dataset)

    train_set = {int(x) for x in split_info["train_episodes"]}
    val_set = {int(x) for x in split_info["val_episodes"]}
    assert train_set.isdisjoint(val_set), f"Train/Val overlap: {train_set & val_set}"
    ep_indices = [int(e["episode_index"]) for e in entries]
    assert set(ep_indices) == (train_set | val_set), (len(ep_indices), len(train_set | val_set))

    # Build task table and training-only paraphrases (strictly zero eval paraphrase leakage!)
    if "canonical_tasks" in split_info:
        tasks = [
            {"suite": SUITE, "task": slug, "language": lang.strip()}
            for slug, lang in sorted(split_info["canonical_tasks"].items())
        ]
        lang_to_tid = {t["language"]: i for i, t in enumerate(tasks)}
        para_src = split_info.get("task_paraphrases_train", {})
        paraphrases_train = {
            t["task"]: [p.strip() for p in para_src.get(t["language"], []) if p.strip().lower() != t["language"].lower()]
            for t in tasks
        }
    else:
        canon_lang = str(split_info["canonical_instruction"]).strip()
        tasks = [{"suite": SUITE, "task": "move_the_packages_apart", "language": canon_lang}]
        lang_to_tid = {canon_lang: 0}
        para_src = split_info.get("train_paraphrases", [])
        paraphrases_train = {
            "move_the_packages_apart": [p.strip() for p in para_src if p.strip().lower() != canon_lang.lower()]
        }

    mdir = out / "meta"
    sdir = mdir / "states"
    hdir = out / "h5" / SUITE
    for d in (mdir, sdir, hdir):
        d.mkdir(parents=True, exist_ok=True)

    # Read parquet files once per (chunk_index, file_index)
    parquet_cache = {}
    demo_len, task_id, demo_id, split_arr = [], [], [], []
    actions_strided, states_strided = [], []
    h5_actions_by_task: dict[int, list[tuple[int, np.ndarray]]] = {i: [] for i in range(len(tasks))}
    video_manifest = []

    for entry in entries:
        ep = int(entry["episode_index"])
        cidx, fidx = int(entry["data/chunk_index"]), int(entry["data/file_index"])
        pkey = (cidx, fidx)
        if pkey not in parquet_cache:
            ppath = dataset / layout["data_path"].format(chunk_index=cidx, file_index=fidx)
            parquet_cache[pkey] = pq.read_table(ppath, columns=["episode_index", "observation.state", "action"])
        tab = parquet_cache[pkey]
        ep_col = np.asarray(tab["episode_index"].combine_chunks())
        mask = ep_col == ep
        sub = tab.filter(mask.tolist())
        st_full = _col_matrix(sub, "observation.state")
        ac_full = _col_matrix(sub, "action")
        t_raw = int(entry["length"])
        assert len(st_full) == t_raw and len(ac_full) == t_raw, (ep, len(st_full), t_raw)
        assert st_full.shape[1] == 46 and ac_full.shape[1] == 35, (st_full.shape, ac_full.shape)

        idx = np.arange(0, t_raw, STRIDE, dtype=np.int64)
        l = len(idx)
        assert l == math.ceil(t_raw / STRIDE)

        inst = str(entry["tasks"][0]).strip() if entry["tasks"] else tasks[0]["language"]
        if len(tasks) == 1:
            tid = 0
        else:
            assert inst in lang_to_tid, f"Unknown task instruction for ep {ep}: {inst!r}"
            tid = lang_to_tid[inst]

        sp = 0 if ep in train_set else 1
        demo_len.append(l)
        task_id.append(tid)
        demo_id.append(ep)
        split_arr.append(sp)
        actions_strided.append(ac_full[idx])
        states_strided.append(st_full[idx])
        h5_actions_by_task[tid].append((ep, ac_full))

        vinfo = {}
        for vk, vcol in VIEW_COLS.items():
            vc = int(entry[f"videos/{vcol}/chunk_index"])
            vf = int(entry[f"videos/{vcol}/file_index"])
            t0 = float(entry[f"videos/{vcol}/from_timestamp"])
            t1 = float(entry[f"videos/{vcol}/to_timestamp"])
            vpath = str(dataset / layout["video_path"].format(video_key=vcol, chunk_index=vc, file_index=vf))
            last_f = max(0, int(round((t1 - t0) * fps)) - 1)
            vinfo[vk] = {"path": vpath, "start_time": t0, "last_frame": last_f}
        video_manifest.append({"ep": ep, "t_raw": t_raw, "len": l, "fps": fps, "views": vinfo})

    ln = np.asarray(demo_len, dtype=np.int64)
    st = np.concatenate([[0], np.cumsum(ln)[:-1]]).astype(np.int64)
    np.savez(
        mdir / "index.npz",
        demo_start=st,
        demo_len=ln,
        task_id=np.asarray(task_id, dtype=np.int32),
        demo=np.asarray(demo_id, dtype=np.int32),
        split=np.asarray(split_arr, dtype=np.int8),
    )
    (mdir / "tasks.json").write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n")
    (mdir / "paraphrases_train.json").write_text(json.dumps(paraphrases_train, indent=2, ensure_ascii=False) + "\n")
    (mdir / "video_manifest.json").write_text(json.dumps(video_manifest) + "\n")
    np.save(mdir / "actions.npy", np.concatenate(actions_strided, axis=0).astype(np.float32))
    np.save(sdir / "state46.npy", np.concatenate(states_strided, axis=0).astype(np.float32))

    for tid, tinfo in enumerate(tasks):
        h5_path = hdir / f"{tinfo['task']}_demo.hdf5"
        with h5py.File(h5_path, "w") as hf:
            for ep, ac_full in h5_actions_by_task[tid]:
                hf[f"data/demo_{ep}/actions"] = ac_full

    n_tr_ep = int((np.asarray(split_arr) == 0).sum())
    n_va_ep = int((np.asarray(split_arr) == 1).sum())
    n_tr_fr = int(ln[np.asarray(split_arr) == 0].sum())
    n_va_fr = int(ln[np.asarray(split_arr) == 1].sum())
    print(
        f"[meta] {out}: tasks={len(tasks)} demos={len(ln)} (train={n_tr_ep}/{n_tr_fr}fr, val={n_va_ep}/{n_va_fr}fr) "
        f"total_frames={int(ln.sum())} stride={STRIDE}",
        flush=True,
    )


def cmd_alloc(a):
    root = Path(a.out)
    idx = np.load(root / "meta/index.npz")
    st, ln = idx["demo_start"], idx["demo_len"]
    assert (st == np.concatenate([[0], np.cumsum(ln)[:-1]])).all()
    N = int(ln.sum())
    g, D = 16, 384
    info = {"encoder": ENC, "layers": LAYERS, "grid": [g, g], "dim": D, "img": IMG}
    for vk in ("rgb", "wl", "wr"):
        d = root / "feats" / (ENC if vk == "rgb" else f"{ENC}_{vk}")
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("done_*.txt"):
            old.unlink()
        fp = d / "feats.npy"
        if not fp.exists():
            np.lib.format.open_memmap(fp, mode="w+", dtype=np.float16, shape=(N, g * g, D)).flush()
        (d / "info.json").write_text(json.dumps(info))
        print(f"[alloc] {fp} shape={(N, g * g, D)} ({N * g * g * D * 2 / 1e9:.2f} GB)", flush=True)


def cmd_encode(a):
    root = Path(a.out)
    idx = np.load(root / "meta/index.npz")
    st, ln = idx["demo_start"], idx["demo_len"]
    manifest = json.loads((root / "meta/video_manifest.json").read_text())
    assert len(manifest) == len(st)

    dirs = {vk: root / "feats" / (ENC if vk == "rgb" else f"{ENC}_{vk}") for vk in ("rgb", "wl", "wr")}
    done = {int(s) for f in dirs["rgb"].glob("done_*.txt") for s in f.read_text().split()}
    todo = [i for i in range(len(st)) if i % a.nshard == a.shard and i not in done]
    total_fr = int(ln[todo].sum()) if todo else 0
    print(f"[encode shard {a.shard}/{a.nshard}] {len(todo)} demos / {total_fr} frames per view ({len(done)} done)", flush=True)
    if not todo:
        return

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    hf_id, loader = ENCODERS[ENC]
    fwd = loader(hf_id, LAYERS, IMG, dev)

    mmaps = {vk: np.load(dirs[vk] / "feats.npy", mmap_mode="r+") for vk in ("rgb", "wl", "wr")}
    fds = {vk: open(dirs[vk] / f"done_{a.shard}of{a.nshard}.txt", "a") for vk in ("rgb", "wl", "wr")}

    def _decode_ep(i: int):
        m = manifest[i]
        t_raw = int(m["t_raw"])
        fps = float(m["fps"])
        base_idx = np.arange(0, t_raw, STRIDE, dtype=np.int64)
        out_views = {}
        for vk in ("rgb", "wl", "wr"):
            vi = m["views"][vk]
            wanted = np.minimum(base_idx, int(vi["last_frame"]))
            out_views[vk] = _decode_strided_frames(Path(vi["path"]), wanted, fps, float(vi["start_time"]))
        return i, out_views

    t0 = time.time()
    nf = 0
    with ThreadPoolExecutor(max_workers=a.workers) as pool, \
            torch.inference_mode(), \
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        futs = [pool.submit(_decode_ep, i) for i in todo]
        for k_done, fut in enumerate(futs, 1):
            i, views_np = fut.result()
            s0, l = int(st[i]), int(ln[i])
            for vk in ("rgb", "wl", "wr"):
                arr = views_np[vk]
                assert len(arr) == l, (i, vk, len(arr), l)
                outs = []
                for j in range(0, l, a.bs):
                    xb = torch.from_numpy(arr[j:j + a.bs]).to(dev, non_blocking=True)
                    yb = fwd(xb)
                    assert torch.isfinite(yb).all(), f"Non-finite features ep={i} view={vk}"
                    outs.append(yb.cpu().numpy())
                mmaps[vk][s0:s0 + l] = np.concatenate(outs, axis=0)
                fds[vk].write(f"{i}\n")
                fds[vk].flush()
            nf += l
            if k_done % 10 == 0 or k_done == len(todo):
                dt = max(time.time() - t0, 1e-6)
                print(
                    f"[encode shard {a.shard}/{a.nshard}] {k_done}/{len(todo)} demos, "
                    f"{nf}/{total_fr} fr/view ({3 * nf / dt:.0f} total img/s)",
                    flush=True,
                )

    for mm in mmaps.values():
        mm.flush()
    for fd in fds.values():
        fd.close()
    print(f"[encode shard {a.shard}/{a.nshard}] DONE in {time.time() - t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description="Build SwiftWAM feature root from Galbot G1 LeRobot v3.0 dataset.")
    p.add_argument("cmd", choices=["meta", "alloc", "encode"])
    p.add_argument("--dataset", default="")
    p.add_argument("--split", default="")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--nshard", type=int, default=1)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    {"meta": cmd_meta, "alloc": cmd_alloc, "encode": cmd_encode}[a.cmd](a)


if __name__ == "__main__":
    main()
