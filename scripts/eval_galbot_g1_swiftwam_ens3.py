#!/usr/bin/env python3
"""3-seed Flow-IDM ensemble (s0+s1+s2) evaluation addon for SwiftWAM on Galbot G1.

Reuses exact physical metrics from scripts/eval_galbot_g1_swiftwam.py without modifying it.
"""
import argparse
import json
import sys
from pathlib import Path

import torch

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
for p in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_galbot_g1_swiftwam import RootData, _run_batched_rollout, summarize_chunks  # noqa: E402
from swiftwam.policy import Policy, policy_args  # noqa: E402


def main():
    p = argparse.ArgumentParser()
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
    val_eps = [int(x) for x in split_info["val_episodes"]]
    val_datas = [rd.ep_arrays(ep) for ep in val_eps]
    val_rows = [d["task_id"] for d in val_datas]

    wm_s2 = str(run_dir / "wm_stage2/ckpt.pt")
    idm_s0 = str(run_dir / "idm_s0.pt")
    idm_ens = ",".join([str(run_dir / "idm_s1.pt"), str(run_dir / "idm_s2.pt")])
    n_env = len(val_eps) + 2

    report = {"val_episodes": val_eps, "run_dir": str(run_dir), "modes": {}}

    pol_sync = Policy(policy_args(wm=wm_s2, idm=idm_s0, idm_ens=idm_ens, wm_data=str(root), n_env=n_env, fsteps=2, cfg=3.0), dev)
    ch_sync, foresight = _run_batched_rollout(pol_sync, val_datas, val_rows, mode="rolling", collect_wm_foresight=True)
    report["modes"]["sync_1nfe_ens3_f2"] = summarize_chunks(ch_sync, val_datas, is_b1=True, ensemble_m=-1.0)
    report["modes"]["sync_1nfe_ens3_f2_act001"] = summarize_chunks(ch_sync, val_datas, is_b1=True, ensemble_m=0.01)
    report["wm_stage2_foresight"] = foresight
    del pol_sync

    pol_async = Policy(policy_args(wm=wm_s2, idm=idm_s0, idm_ens=idm_ens, wm_data=str(root), n_env=n_env, fsteps=2, cfg=3.0, idm_stale="obs"), dev)
    ch_async, _ = _run_batched_rollout(pol_async, val_datas, val_rows, mode="rolling")
    report["modes"]["async_1nfe_ens3_f2"] = summarize_chunks(ch_async, val_datas, is_b1=True, ensemble_m=-1.0)
    report["modes"]["async_1nfe_ens3_f2_act001"] = summarize_chunks(ch_async, val_datas, is_b1=True, ensemble_m=0.01)

    out_path = Path(a.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(f"[eval_ens3] Saved 3-seed report -> {out_path}", flush=True)
    for mname, mres in report["modes"].items():
        c16 = mres["exec16_chunk"]
        r2 = mres.get("native_rolling_exec2", {})
        print(
            f"  {mname:28s} | exec16 MAE={c16['exec16_eef_mae_mm']:6.2f} L2={c16['exec16_eef_l2_mm']:6.2f} "
            f"prox8={c16['prox8_eef_l2_mm']:5.2f} Rot={c16['eef_rot_deg']:4.2f} Jnt={c16['joint_mae_deg']:4.2f} "
            f"Grip={c16['gripper_mae_mm']:4.2f} Wz={c16['chassis_wz_mae_deg_s']:4.2f} "
            f"| exec2 MAE={r2.get('exec2_eef_mae_mm', -1):5.2f} Jmp2={r2.get('jump2_same_ts_mm', -1):5.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
