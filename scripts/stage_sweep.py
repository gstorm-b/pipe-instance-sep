"""Parameter sweep for the separation stage (Tasks 1.2 / 2.1).

Forwards each sample once, caches the model outputs, then re-runs only the
clustering stage per grid cell - so a 20-cell sweep costs one forward pass
plus 20 cheap clustering passes.

    # Task 1.2: embedding-space clustering knobs
    python scripts/stage_sweep.py --checkpoint <pt> --stage embedding \
        --dataset wave4_sgm --split test --tag emb_v1_sweep

    # Task 2.1: fusion scale grid on synthetic val
    python scripts/stage_sweep.py --checkpoint <pt> --stage fusion \
        --dataset wave34_mixed --split val --limit 48 --tag fusion_sweep

Import layout matches run_gates.py: parent repo owns `src`, this project's
code loads as `pis_src`.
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

from run_gates import (  # noqa: E402  (same-directory import)
    ModelRunner,
    json_ready,
    load_project_src,
    load_yaml_config,
)

EMBEDDING_GRID: dict[str, list[Any]] = {
    "w_xyz": [0.0, 1.0, 2.0, 5.0],
    "algorithm": ["hdbscan", "dbscan"],
    "dbscan_eps_e": [0.5, 0.75],  # only affects the dbscan cells
}

FUSION_GRID: dict[str, list[Any]] = {
    "center_scale_m": [0.01, 0.02, 0.03, 0.05],
    "embedding_scale": [0.5, 1.0, 2.0],
    "algorithm": ["hdbscan", "dbscan"],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--stage", required=True, choices=("embedding", "fusion"))
    parser.add_argument("--dataset", default="wave34_mixed", help="config.yaml datasets key.")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--limit", type=int, help="Use only the first N samples.")
    parser.add_argument("--tag", required=True, help="Report name -> reports/<tag>.json")
    parser.add_argument("--grid", help="JSON dict overriding the default grid, e.g. '{\"w_xyz\": [0, 2]}'.")
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def cache_forwards(runner: ModelRunner, dataset) -> list[dict[str, np.ndarray]]:
    cached = []
    for index in range(len(dataset)):
        item = dataset[index]
        forward = runner.forward(item["model_input"].numpy())
        cached.append(
            {
                "points": item["points_camera_normalized"].numpy(),
                "gt_instances": item["instance_labels"].numpy().astype(np.int64),
                "object_probabilities": forward["object_probabilities"],
                "offsets": forward["offsets"],
                "embeddings": forward["embeddings"],
            }
        )
        if (index + 1) % 25 == 0:
            print(f"  [forward] {index + 1}/{len(dataset)}")
    return cached


def evaluate_cell(
    clustering_module,
    stage: str,
    cell: dict[str, Any],
    cached: list[dict[str, np.ndarray]],
    base_params: dict[str, Any],
    metrics_config: dict[str, Any],
) -> dict[str, Any]:
    rows = []
    for sample in cached:
        params = {**base_params, **cell}
        t0 = time.perf_counter()
        if stage == "embedding":
            result = clustering_module.cluster_embeddings(
                sample["points"], sample["object_probabilities"], sample["embeddings"], params
            )
        else:
            result = clustering_module.cluster_fused(
                sample["points"], sample["object_probabilities"], sample["offsets"],
                sample["embeddings"], params,
            )
        clustering_ms = (time.perf_counter() - t0) * 1000.0
        metrics = clustering_module.evaluate_instance_predictions(
            sample["gt_instances"], np.asarray(result["instance_labels"]), metrics_config
        )
        rows.append(
            {
                "instance_precision": metrics["instance_precision"],
                "instance_recall": metrics["instance_recall"],
                "instance_mean_iou": metrics["instance_mean_iou"],
                "merge_count": metrics["merge_count"],
                "split_count": metrics["split_count"],
                "cluster_count_pred": metrics["cluster_count_pred"],
                "clustering_ms": clustering_ms,
            }
        )

    def mean_of(key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    return {
        **cell,
        "instance_precision": round(mean_of("instance_precision"), 4),
        "instance_recall": round(mean_of("instance_recall"), 4),
        "instance_mean_iou": round(mean_of("instance_mean_iou"), 4),
        "merge_count": round(mean_of("merge_count"), 3),
        "split_count": round(mean_of("split_count"), 3),
        "cluster_count_pred": round(mean_of("cluster_count_pred"), 2),
        "clustering_ms_mean": round(mean_of("clustering_ms"), 1),
        "clustering_ms_p95": round(float(np.percentile([r["clustering_ms"] for r in rows], 95)), 1),
    }


def main() -> int:
    args = parse_args()
    config = load_yaml_config()
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    load_project_src()
    clustering_module = importlib.import_module("pis_src.inference.instance_clustering")

    from src.data.augmentation import PointCloudAugmentationConfig  # parent
    from src.data.pointnet2_instance_dataset import PointNet2InstanceSegDataset  # parent
    from src.training.seed import seed_everything  # parent

    seed_everything(7)
    runner = ModelRunner(Path(args.checkpoint), args.device)
    dataset_root = parent / config["datasets"][args.dataset]
    dataset = PointNet2InstanceSegDataset(
        dataset_root,
        args.split,
        use_normals=runner.config.get("model", {}).get("input_features", "xyz_normal") == "xyz_normal",
        normalize=runner.config.get("dataset", {}).get("normalize", "scene_center"),
        min_points_per_instance=int(runner.config.get("loss", {}).get("min_points_per_instance", 16)),
        augment=PointCloudAugmentationConfig(enabled=False),
        seed=int(runner.config.get("seed", 7)),
    )
    if args.limit:
        dataset.files = dataset.files[: args.limit]
    print(f"[sweep] {args.stage} on {dataset_root.name}/{args.split}: {len(dataset)} samples")

    cached = cache_forwards(runner, dataset)

    grid = dict(EMBEDDING_GRID if args.stage == "embedding" else FUSION_GRID)
    if args.grid:
        grid.update(json.loads(args.grid))
    keys = sorted(grid)
    cells = [dict(zip(keys, values)) for values in itertools.product(*(grid[k] for k in keys))]
    # dbscan_eps_e only matters on dbscan cells - drop duplicate hdbscan cells.
    if "algorithm" in grid and "dbscan_eps_e" in grid:
        seen: set[tuple] = set()
        unique_cells = []
        for cell in cells:
            key = tuple(
                (k, v) for k, v in sorted(cell.items())
                if not (cell.get("algorithm") == "hdbscan" and k == "dbscan_eps_e")
            )
            if key not in seen:
                seen.add(key)
                unique_cells.append(cell)
        cells = unique_cells

    results = []
    for index, cell in enumerate(cells, start=1):
        row = evaluate_cell(clustering_module, args.stage, cell, cached,
                            dict(runner.inference_config), runner.metrics_config)
        results.append(row)
        print(f"  [{index}/{len(cells)}] {cell} -> miou={row['instance_mean_iou']} "
              f"recall={row['instance_recall']} ms={row['clustering_ms_mean']}")

    results.sort(key=lambda r: r["instance_mean_iou"], reverse=True)
    report = {
        "tag": args.tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "stage": args.stage,
        "checkpoint": str(args.checkpoint),
        "dataset": str(dataset_root),
        "split": args.split,
        "sample_count": len(cached),
        "grid": json_ready(grid),
        "results": results,
        "best": results[0] if results else None,
    }
    out_path = PROJECT_ROOT / "reports" / f"{args.tag}.json"
    out_path.write_text(json.dumps(json_ready(report), indent=2), encoding="utf-8")
    print(f"[sweep] best: {report['best']}")
    print(f"[sweep] wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
