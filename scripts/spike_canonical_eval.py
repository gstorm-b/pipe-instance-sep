"""Tier-3 spike verdict: does canonical-coordinate regression transfer to real?

Metrics per checkpoint:
  synthetic (wave-4 test + wave-3 test): per-GT-instance
    - canonical_err_mm: |pred - gt| * diameter (absolute head quality)
    - kabsch_mm: residual of the best rigid fit between predicted canonical
      coords and camera points (correspondence-field consistency)
  real (classical pseudo-GT instances, sparse frames + held-out pile):
    - kabsch_mm computed identically (needs no canonical GT)
  transfer_ratio = real kabsch p50 / synthetic kabsch p50   (gate <= 1.5)
  separation: cluster_canonical (pose-consensus RANSAC) matched-vs-GT /
  matched-vs-classical through the standard metrics.

    python scripts/spike_canonical_eval.py --checkpoint <pt> --tag spike_eval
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

from run_gates import (  # noqa: E402
    ModelRunner,
    json_ready,
    load_project_src,
    load_real_frame,
    load_yaml_config,
)

DIAMETER = 0.1391


def kabsch_residual_mm(canonical_pred: np.ndarray, points: np.ndarray) -> float | None:
    """p50 residual (mm) of the best rigid fit canonical*diameter -> camera."""

    clustering = importlib.import_module("pis_src.inference.instance_clustering")
    if canonical_pred.shape[0] < 16:
        return None
    fit = clustering._kabsch(canonical_pred.astype(np.float64) * DIAMETER, points.astype(np.float64))
    if fit is None:
        return None
    rotation, translation = fit
    residual = np.linalg.norm(canonical_pred * DIAMETER @ rotation.T + translation - points, axis=1)
    return float(np.median(residual) * 1000.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--synthetic-samples", type=int, default=12, dest="synthetic_samples")
    parser.add_argument("--frames", default="0000,0003,0005")
    parser.add_argument("--ratio-gate", type=float, default=1.5, dest="ratio_gate")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    config = load_yaml_config()
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    load_project_src()
    clustering = importlib.import_module("pis_src.inference.instance_clustering")

    from src.data.augmentation import PointCloudAugmentationConfig  # parent
    from src.data.pointnet2_instance_dataset import PointNet2InstanceSegDataset  # parent
    from src.data.pointnet2_processing import voxel_sample_indices  # parent
    from src.inference.classical_segmentation import segment_scene_classical  # parent
    from src.inference.workspace_crop import WorkspaceCropConfig, crop_workspace  # parent

    runner = ModelRunner(Path(args.checkpoint), args.device)
    canonical_params = {"object_diameter_m": DIAMETER, "min_inliers": 150, "inlier_m": 0.008}

    # ------------------------------------------------------------- synthetic
    synthetic_rows = []
    for dataset_key, split in (("wave4_sgm", "test"), ("wave3_raycast", "test")):
        root = parent / config["datasets"][dataset_key]
        dataset = PointNet2InstanceSegDataset(
            root, split, use_normals=True, normalize="scene_center",
            augment=PointCloudAugmentationConfig(enabled=False), seed=7,
        )
        n = min(args.synthetic_samples, len(dataset.files))
        for index in range(n):
            item = dataset[index]
            path = Path(item["path"])
            sidecar = path.parent / "canonical" / path.name
            if not sidecar.exists():
                continue
            with np.load(sidecar) as d:
                gt_canonical = np.asarray(d["canonical"], dtype=np.float32)
                gt_valid = np.asarray(d["valid"], dtype=np.bool_)
            points = item["points_camera_normalized"].numpy()
            instances = item["instance_labels"].numpy().astype(np.int64)
            forward = runner.forward(item["model_input"].numpy())
            pred = forward["canonical"]
            errors, residuals = [], []
            for iid in (int(v) for v in np.unique(instances) if int(v) > 0):
                mask = (instances == iid) & gt_valid
                if int(mask.sum()) < 64:
                    continue
                errors.append(float(np.median(np.linalg.norm(pred[mask] - gt_canonical[mask], axis=1)) * DIAMETER * 1000))
                r = kabsch_residual_mm(pred[mask], points[mask])
                if r is not None:
                    residuals.append(r)
            # Separation through pose consensus vs GT labels.
            result = clustering.cluster_canonical(
                points, forward["object_probabilities"], pred, canonical_params)
            metrics = clustering.evaluate_instance_predictions(
                instances, np.asarray(result["instance_labels"]), runner.metrics_config)
            synthetic_rows.append({
                "dataset": dataset_key, "sample": str(item["raw_sample"])[:48],
                "canonical_err_mm_p50": round(float(np.median(errors)), 2) if errors else None,
                "kabsch_mm_p50": round(float(np.median(residuals)), 2) if residuals else None,
                "consensus_recall": metrics["instance_recall"],
                "consensus_miou": metrics["instance_mean_iou"],
                "consensus_pred": metrics["cluster_count_pred"],
            })
        print(f"[spike-eval] {dataset_key}: {len(synthetic_rows)} rows so far")

    # ------------------------------------------------------------------ real
    real_set = parent / config["real_eval"]["bending"]
    real_rows = []
    for suffix in args.frames.split(","):
        frame_dir = next(p for p in sorted(real_set.iterdir())
                         if p.name.endswith(f"{suffix}-points_intensity"))
        frame = load_real_frame(frame_dir)
        points_full, normals_full = frame["points"], frame["normals"]
        classical = segment_scene_classical(points_full, None)
        keep, _ = crop_workspace(points_full, WorkspaceCropConfig(mode="auto_plane"))
        keep = np.asarray(keep)
        rng = np.random.default_rng(7)
        sub = np.asarray(voxel_sample_indices(points_full[keep], num_points=16384, voxel_size_m=0.002, rng=rng))
        idx = keep[sub]
        points = points_full[idx]
        normals = None if normals_full is None else normals_full[idx]
        center = points.mean(axis=0, keepdims=True).astype(np.float32)
        points_normalized = (points - center).astype(np.float32)
        model_input = points_normalized if normals is None else np.concatenate([points_normalized, normals], axis=1)
        forward = runner.forward(model_input)
        pred = forward["canonical"]
        labels = classical.instance_labels[idx]
        residuals = []
        for iid in (int(v) for v in np.unique(labels) if int(v) > 0):
            mask = labels == iid
            if int(mask.sum()) < 64:
                continue
            r = kabsch_residual_mm(pred[mask], points_normalized[mask])
            if r is not None:
                residuals.append(r)
        result = clustering.cluster_canonical(
            points_normalized, forward["object_probabilities"], pred, canonical_params)
        metrics = clustering.evaluate_instance_predictions(
            labels, np.asarray(result["instance_labels"]), runner.metrics_config)
        real_rows.append({
            "frame": suffix,
            "kabsch_mm_p50": round(float(np.median(residuals)), 2) if residuals else None,
            "kabsch_per_instance": [round(r, 1) for r in residuals],
            "consensus_matched": metrics["matched_instance_count"],
            "consensus_gt": metrics["cluster_count_gt"],
            "consensus_pred": metrics["cluster_count_pred"],
            "consensus_miou": metrics["instance_mean_iou"],
        })
        print(f"[spike-eval] real {suffix}: kabsch={real_rows[-1]['kabsch_mm_p50']} mm "
              f"matched={metrics['matched_instance_count']}/{metrics['cluster_count_gt']}")

    synth_kabsch = [r["kabsch_mm_p50"] for r in synthetic_rows if r["kabsch_mm_p50"] is not None]
    real_kabsch = [r["kabsch_mm_p50"] for r in real_rows if r["kabsch_mm_p50"] is not None]
    synth_p50 = float(np.median(synth_kabsch)) if synth_kabsch else None
    real_p50 = float(np.median(real_kabsch)) if real_kabsch else None
    ratio = (real_p50 / synth_p50) if (synth_p50 and real_p50) else None

    report = {
        "tag": args.tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "checkpoint": str(args.checkpoint),
        "diameter_m": DIAMETER,
        "synthetic": synthetic_rows,
        "real": real_rows,
        "synthetic_kabsch_mm_p50": synth_p50,
        "real_kabsch_mm_p50": real_p50,
        "transfer_ratio": None if ratio is None else round(ratio, 3),
        "ratio_gate": args.ratio_gate,
        "verdict_transfer": None if ratio is None else bool(ratio <= args.ratio_gate),
    }
    out_path = PROJECT_ROOT / "reports" / f"{args.tag}.json"
    out_path.write_text(json.dumps(json_ready(report), indent=2), encoding="utf-8")
    print(f"[spike-eval] synthetic kabsch p50={synth_p50} mm | real p50={real_p50} mm | "
          f"ratio={report['transfer_ratio']} (gate <= {args.ratio_gate}) -> "
          f"{'PASS' if report['verdict_transfer'] else 'FAIL' if ratio is not None else 'N/A'}")
    print(f"[spike-eval] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
