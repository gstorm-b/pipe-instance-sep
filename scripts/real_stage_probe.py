"""Probe separation-stage params directly on real frames (Tasks 1.3 / 2.1).

Forwards each requested real frame once, then sweeps clustering params on the
cached outputs, scoring against classical pseudo-GT: Hungarian matched count
(sparse frames) and topmost-instance IoU (piles). This is calibration of the
*inference stage* (like the parent's DBSCAN eps sweep), not training on real.

    python scripts/real_stage_probe.py --checkpoint <pt> --stage fusion \
        --frames 0000,0003 --tag fusion_real_probe
"""

from __future__ import annotations

import argparse
import importlib
import itertools
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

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

FUSION_GRID: dict[str, list[Any]] = {
    "center_scale_m": [0.005, 0.01, 0.02, 0.03],
    "embedding_scale": [0.5, 1.0, 2.0, 1000.0],   # 1000 ~ votes-only reference
    "algorithm": ["hdbscan", "dbscan"],
}
EMBEDDING_GRID: dict[str, list[Any]] = {
    "w_xyz": [0.0, 2.0, 5.0, 10.0],
    "algorithm": ["hdbscan", "dbscan"],
}


def embedding_margins(
    embeddings: np.ndarray,
    probabilities: np.ndarray,
    instance_labels: np.ndarray,
    threshold: float = 0.5,
    min_points: int = 32,
) -> dict[str, float | int] | None:
    """Embedding-space health vs pseudo-GT: pull target is spread <= delta_var
    (0.5), push target is between-mean distance >= 2*delta_dist (3.0). The
    Phase-1 failure signature was between_p10 < within_spread."""

    from scipy.spatial.distance import pdist

    fg = probabilities >= threshold
    means, spreads = [], []
    for iid in np.unique(instance_labels[instance_labels > 0]):
        mask = (instance_labels == iid) & fg
        if int(mask.sum()) < min_points:
            continue
        emb = embeddings[mask]
        mean = emb.mean(axis=0)
        means.append(mean)
        spreads.append(float(np.linalg.norm(emb - mean, axis=1).mean()))
    if len(means) < 2:
        return None
    between = pdist(np.stack(means))
    return {
        "instances": len(means),
        "within_spread_mean": round(float(np.mean(spreads)), 3),
        "between_p10": round(float(np.percentile(between, 10)), 3),
        "between_p50": round(float(np.percentile(between, 50)), 3),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage", required=True, choices=("embedding", "fusion"))
    parser.add_argument("--frames", default="0000,0003", help="Comma-separated frame suffixes.")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--grid", help="JSON dict overriding the default grid.")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml_config()
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    load_project_src()
    clustering_module = importlib.import_module("pis_src.inference.instance_clustering")

    from src.data.pointnet2_processing import voxel_sample_indices  # parent
    from src.inference.classical_segmentation import segment_scene_classical  # parent
    from src.inference.workspace_crop import WorkspaceCropConfig, crop_workspace  # parent

    runner = ModelRunner(Path(args.checkpoint), args.device)
    real_set = parent / config["real_eval"]["bending"]

    cached = []
    for suffix in args.frames.split(","):
        frame_dir = next(p for p in sorted(real_set.iterdir()) if p.name.endswith(f"{suffix}-points_intensity"))
        frame = load_real_frame(frame_dir)
        points_full, normals_full = frame["points"], frame["normals"]
        classical = segment_scene_classical(points_full, None)
        keep, _ = crop_workspace(points_full, WorkspaceCropConfig(mode="auto_plane"))
        keep = np.asarray(keep)
        rng = np.random.default_rng(7)
        sub = voxel_sample_indices(points_full[keep], num_points=16384, voxel_size_m=0.002, rng=rng)
        idx = keep[sub]
        points = points_full[idx]
        normals = None if normals_full is None else normals_full[idx]
        center = points.mean(axis=0, keepdims=True).astype(np.float32)
        points_normalized = (points - center).astype(np.float32)
        model_input = points_normalized if normals is None else np.concatenate([points_normalized, normals], axis=1)
        forward = runner.forward(model_input)
        classical_labels = classical.instance_labels[idx]
        cached.append(
            {
                "suffix": suffix,
                "points": points_normalized,
                "classical_labels": classical_labels,
                "forward": forward,
                "embedding_margins": embedding_margins(
                    forward["embeddings"], forward["object_probabilities"], classical_labels
                ),
            }
        )
        print(f"[probe] cached frame {suffix}: classical={classical.instance_count} fg16k="
              f"{int((forward['object_probabilities'] >= 0.5).sum())} "
              f"margins={cached[-1]['embedding_margins']}")

    grid = dict(FUSION_GRID if args.stage == "fusion" else EMBEDDING_GRID)
    if args.grid:
        grid.update(json.loads(args.grid))
    keys = sorted(grid)
    cells = [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]

    rows = []
    for cell in cells:
        row: dict[str, Any] = dict(cell)
        for sample in cached:
            params = {**runner.inference_config, **cell}
            forward = sample["forward"]
            t0 = time.perf_counter()
            if args.stage == "fusion":
                result = clustering_module.cluster_fused(
                    sample["points"], forward["object_probabilities"], forward["offsets"],
                    forward["embeddings"], params,
                )
            else:
                result = clustering_module.cluster_embeddings(
                    sample["points"], forward["object_probabilities"], forward["embeddings"], params
                )
            clustering_ms = (time.perf_counter() - t0) * 1000.0
            labels = np.asarray(result["instance_labels"], dtype=np.int64)
            matched = clustering_module.evaluate_instance_predictions(
                sample["classical_labels"], labels, runner.metrics_config
            )
            topmost_mask = sample["classical_labels"] == 1
            topmost_iou = 0.0
            for pred_id in (int(v) for v in np.unique(labels) if int(v) > 0):
                pred_mask = labels == pred_id
                union = int(np.count_nonzero(topmost_mask | pred_mask))
                if union:
                    topmost_iou = max(topmost_iou, int(np.count_nonzero(topmost_mask & pred_mask)) / union)
            row[f"f{sample['suffix']}_matched"] = matched["matched_instance_count"]
            row[f"f{sample['suffix']}_gt"] = matched["cluster_count_gt"]
            row[f"f{sample['suffix']}_topmost_iou"] = round(float(topmost_iou), 3)
            row[f"f{sample['suffix']}_pred"] = matched["cluster_count_pred"]
            row[f"f{sample['suffix']}_ms"] = round(clustering_ms, 1)
        rows.append(row)
        print(f"  {row}")

    primary = f"f{cached[0]['suffix']}_matched"
    rows.sort(key=lambda r: (r.get(primary, 0), -r.get(f"f{cached[0]['suffix']}_ms", 0)), reverse=True)
    report = {
        "tag": args.tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": args.stage,
        "checkpoint": str(args.checkpoint),
        "frames": args.frames,
        "frame_embedding_margins": {s["suffix"]: s["embedding_margins"] for s in cached},
        "grid": json_ready(grid),
        "results": json_ready(rows),
        "best": json_ready(rows[0]) if rows else None,
    }
    out_path = PROJECT_ROOT / "reports" / f"{args.tag}.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[probe] best: {rows[0] if rows else None}")
    print(f"[probe] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
