"""Composite checkpoint selection over per-epoch snapshots (wave-5 recipe).

Floor calibration peaks early, embedding margins grow late, and min-val_total
picks neither well. This scores EVERY epoch snapshot on the real frames and
ranks by an explicit composite:

  1. mean AUC pipe-vs-rest >= --min-auc (hard filter; semantic must transfer)
  2. more frames with floor p50 <= --floor-gate first
  3. then lower mean floor p50
  4. then higher mean adjacent-pair margin p10 (tie-break)

Classical pseudo-GT and the floor plane depend only on the frame, so they are
computed once and reused across all checkpoints (the expensive part).

    python scripts/select_checkpoint.py \
        --experiment experiments/<run> --frames 0000,0003,0005 --tag <name>
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from real_stage_probe import embedding_margins  # noqa: E402
from run_gates import (  # noqa: E402
    ModelRunner,
    json_ready,
    load_project_src,
    load_real_frame,
    load_yaml_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", required=True, help="Experiment dir containing checkpoints/epoch_*.pt")
    parser.add_argument("--frames", default="0000,0003,0005",
                        help="Selection frames (default: sparse + held-out pile + the stubborn-floor frame).")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--floor-gate", type=float, default=0.01, dest="floor_gate")
    parser.add_argument("--min-auc", type=float, default=0.85, dest="min_auc")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml_config()
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    load_project_src()

    from sklearn.metrics import roc_auc_score

    from src.data.pointnet2_processing import voxel_sample_indices  # parent
    from src.inference.classical_segmentation import segment_scene_classical  # parent
    from src.inference.workspace_crop import fit_floor_plane  # parent

    experiment = Path(args.experiment)
    snapshots = sorted((experiment / "checkpoints").glob("epoch_*.pt"))
    if not snapshots:
        print(f"no epoch_*.pt snapshots under {experiment}/checkpoints "
              f"(run scripts/snapshot_epochs.py alongside training)")
        return 1

    # Checkpoint-independent per-frame context, computed once.
    real_set = parent / config["real_eval"]["bending"]
    frames = []
    for suffix in args.frames.split(","):
        frame_dir = next(p for p in sorted(real_set.iterdir())
                         if p.name.endswith(f"{suffix}-points_intensity"))
        frame = load_real_frame(frame_dir)
        points_full, normals_full = frame["points"], frame["normals"]
        classical = segment_scene_classical(points_full, None)
        plane = fit_floor_plane(points_full)
        rng = np.random.default_rng(7)
        idx = np.asarray(voxel_sample_indices(points_full, num_points=16384, voxel_size_m=0.002, rng=rng))
        points = points_full[idx]
        normals = None if normals_full is None else normals_full[idx]
        center = points.mean(axis=0, keepdims=True).astype(np.float32)
        model_input = (points - center).astype(np.float32)
        if normals is not None:
            model_input = np.concatenate([model_input, normals], axis=1)
        labels = classical.instance_labels[idx]
        pipe = labels > 0
        floor = (np.abs(plane.signed_height(points_full)[idx]) < 0.004) & ~pipe
        frames.append({"suffix": suffix, "model_input": model_input, "labels": labels,
                       "pipe": pipe, "floor": floor})
        print(f"[select] cached frame {suffix}: pipe {int(pipe.sum())} floor {int(floor.sum())}")

    rows = []
    for snapshot in snapshots:
        epoch = int(snapshot.stem.split("_")[1])
        runner = ModelRunner(snapshot, args.device)
        per_frame = {}
        floors, aucs, margins = [], [], []
        for fr in frames:
            forward = runner.forward(fr["model_input"])
            probs = forward["object_probabilities"]
            floor_p50 = float(np.median(probs[fr["floor"]])) if fr["floor"].any() else None
            auc = float(roc_auc_score(fr["pipe"].astype(np.int64), probs)) if fr["pipe"].any() else None
            margin = embedding_margins(forward["embeddings"], probs, fr["labels"])
            per_frame[fr["suffix"]] = {
                "floor_p50": None if floor_p50 is None else round(floor_p50, 4),
                "auc": None if auc is None else round(auc, 4),
                "margin_p10": None if margin is None else margin["between_p10"],
            }
            if floor_p50 is not None:
                floors.append(floor_p50)
            if auc is not None:
                aucs.append(auc)
            if margin is not None:
                margins.append(margin["between_p10"])
        row = {
            "epoch": epoch,
            "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "frames_floor_pass": sum(1 for f in floors if f <= args.floor_gate),
            "mean_floor_p50": round(float(np.mean(floors)), 4) if floors else None,
            "mean_margin_p10": round(float(np.mean(margins)), 3) if margins else None,
            "per_frame": per_frame,
        }
        rows.append(row)
        print(f"  ep{epoch:>2}: auc={row['mean_auc']} floor_pass={row['frames_floor_pass']} "
              f"floor_mean={row['mean_floor_p50']} margin_p10={row['mean_margin_p10']}")

    eligible = [r for r in rows if r["mean_auc"] is not None and r["mean_auc"] >= args.min_auc]
    pool = eligible if eligible else rows
    ranked = sorted(pool, key=lambda r: (
        -r["frames_floor_pass"],
        r["mean_floor_p50"] if r["mean_floor_p50"] is not None else 1.0,
        -(r["mean_margin_p10"] or 0.0),
    ))
    best = ranked[0] if ranked else None

    report = {
        "tag": args.tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "experiment": str(experiment),
        "selection_frames": args.frames,
        "rule": f"AUC >= {args.min_auc} filter; max frames floor<= {args.floor_gate}; "
                f"min mean floor p50; tie-break max margin p10",
        "epochs": rows,
        "selected_epoch": None if best is None else best["epoch"],
        "selected": best,
        "auc_filter_satisfied": bool(eligible),
    }
    out_path = PROJECT_ROOT / "reports" / f"{args.tag}.json"
    out_path.write_text(json.dumps(json_ready(report), indent=2), encoding="utf-8")
    if best:
        print(f"[select] epoch {best['epoch']} -> {experiment}/checkpoints/epoch_{best['epoch']:02d}.pt")
        if not eligible:
            print(f"[select] WARNING: no epoch met the AUC >= {args.min_auc} filter; ranked all epochs instead")
    print(f"[select] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
