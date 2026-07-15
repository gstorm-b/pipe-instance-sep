"""Gate runner (Task 0.2+): one command per gate, one JSON report per run.

Reproduces the frozen baselines from config.yaml and evaluates any checkpoint /
clustering method against the same three gate families:

  (a) synthetic no-regression  - wave-3 test split, GT instance metrics
  (b) real sparse separation   - bending_real frames, instances vs classical
  (c) semantic transfer        - AUC pipe-vs-floor + floor p50 on real frames

Usage:
    # Freeze the baselines (runs the three frozen parent checkpoints):
    python scripts/run_gates.py --tag baseline

    # Evaluate one checkpoint with one clustering method:
    python scripts/run_gates.py --tag emb_v1 --checkpoint <path> \
        --method embedding --skip-real
    python scripts/run_gates.py --tag emb_v1_real --checkpoint <path> \
        --method embedding --skip-synthetic

Import layout: the parent repo owns the top-level `src` package (its modules
import each other absolutely), so this project's `src` is loaded under the
alias `pis_src`. Model forward + clustering always come from `pis_src` (the
code this project develops); dataset/crop/classical/eval-set plumbing comes
from the parent (the stages this project must not change).
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_yaml_config() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))


def load_project_src():
    """Load this repo's `src` package under the alias `pis_src`.

    The parent repo must own the plain `src` name on sys.path because its
    modules use absolute `from src.x import y` imports internally. Our own
    package only uses relative imports, so it loads cleanly under an alias.
    """

    if "pis_src" in sys.modules:
        return sys.modules["pis_src"]
    spec = importlib.util.spec_from_file_location(
        "pis_src",
        PROJECT_ROOT / "src" / "__init__.py",
        submodule_search_locations=[str(PROJECT_ROOT / "src")],
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules["pis_src"] = module
    spec.loader.exec_module(module)
    return module


# --------------------------------------------------------------------- helpers
def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=10,
        )
        return out.stdout.strip() or "unknown"
    except Exception:  # noqa: BLE001
        return "unknown"


def significant_count(labels: np.ndarray, min_points: int) -> int:
    ids, counts = np.unique(labels[labels > 0], return_counts=True)
    return int(np.count_nonzero(counts >= min_points)) if ids.size else 0


def json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


INSTANCE_COLOR_TABLE = np.array(
    [[180, 180, 180]] + [
        [230, 25, 75], [60, 180, 75], [255, 225, 25], [0, 130, 200], [245, 130, 48],
        [145, 30, 180], [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 190],
        [0, 128, 128], [230, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0],
        [170, 255, 195], [128, 128, 0], [255, 215, 180], [0, 0, 128], [128, 128, 128],
    ],
    dtype=np.uint8,
)


def write_labeled_ply(path: Path, points: np.ndarray, labels: np.ndarray) -> None:
    """ASCII PLY colored by instance id (0 = grey background)."""

    colors = INSTANCE_COLOR_TABLE[np.where(labels > 0, (labels - 1) % 20 + 1, 0)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write(
            "ply\nformat ascii 1.0\n"
            f"element vertex {points.shape[0]}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        for (x, y, z), (r, g, b) in zip(points, colors):
            handle.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")


class GateChecks:
    """Collect named pass/fail checks against frozen references."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, name: str, value: Any, reference: Any, passed: bool, note: str = "") -> None:
        self.rows.append(
            {"name": name, "value": json_ready(value), "reference": json_ready(reference),
             "pass": bool(passed), "note": note}
        )

    def within(self, name: str, value: float, reference: float, tol: float) -> None:
        self.add(name, round(float(value), 4), f"{reference} +/- {tol}",
                 abs(float(value) - float(reference)) <= tol)

    def summary(self) -> tuple[int, int]:
        return sum(1 for r in self.rows if r["pass"]), len(self.rows)


# ---------------------------------------------------------------- model runner
class ModelRunner:
    """Checkpoint + forward + method-dispatched clustering (this repo's stage)."""

    def __init__(self, checkpoint_path: Path, device: str, ops_backend: str = "pytorch3d") -> None:
        import torch

        models = importlib.import_module("pis_src.models.pointnet2_instance_seg")
        ckpt_io = importlib.import_module("pis_src.training.checkpoint")

        self.checkpoint_path = checkpoint_path
        checkpoint = ckpt_io.load_checkpoint(checkpoint_path, map_location="cpu")
        self.config = dict(checkpoint.get("config", {}))
        if ops_backend:
            self.config.setdefault("model", {})["ops_backend"] = ops_backend
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.model = models.build_pointnet2_instance_seg_from_config(self.config)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device).eval()
        self.num_classes = int(self.config.get("model", {}).get("num_classes", 2))
        self.inference_config = dict(self.config.get("inference", {}))
        self.metrics_config = dict(self.config.get("metrics", {}))

    def forward(self, model_input: np.ndarray) -> dict[str, np.ndarray]:
        """model_input: (N, C) normalized xyz (+ normals). Returns per-point outputs."""

        import torch

        tensor = torch.from_numpy(model_input.astype(np.float32)).unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = self.model(tensor)
            probabilities = torch.softmax(outputs["semantic_logits"], dim=-1).squeeze(0).cpu().numpy()
            offsets = outputs["offsets"].squeeze(0).cpu().numpy().astype(np.float32)
            embeddings = outputs["embeddings"].squeeze(0).cpu().numpy().astype(np.float32)
            canonical = (outputs["canonical"].squeeze(0).cpu().numpy().astype(np.float32)
                         if "canonical" in outputs else None)
        forward_ms = (time.perf_counter() - t0) * 1000.0
        object_probabilities = probabilities[:, 1] if self.num_classes > 1 else np.zeros(len(probabilities))
        result = {
            "object_probabilities": object_probabilities.astype(np.float32),
            "offsets": offsets,
            "embeddings": embeddings,
            "forward_ms": forward_ms,
        }
        if canonical is not None:
            result["canonical"] = canonical
        return result


def cluster_with_method(
    clustering_module,
    method: str,
    points_normalized: np.ndarray,
    forward: dict[str, np.ndarray],
    params: dict[str, Any],
) -> tuple[np.ndarray, float]:
    """Dispatch to this repo's clustering stage. Returns (labels, clustering_ms)."""

    t0 = time.perf_counter()
    if method == "voting":
        result = clustering_module.cluster_voted_centers(
            points_normalized, forward["object_probabilities"], forward["offsets"], params
        )
    elif method == "embedding":
        result = clustering_module.cluster_embeddings(
            points_normalized, forward["object_probabilities"], forward["embeddings"], params
        )
    elif method == "fusion":
        result = clustering_module.cluster_fused(
            points_normalized,
            forward["object_probabilities"],
            forward["offsets"],
            forward["embeddings"],
            params,
        )
    elif method == "canonical":
        if "canonical" not in forward:
            raise ValueError("checkpoint has no canonical head (with_canonical_head=false)")
        result = clustering_module.cluster_canonical(
            points_normalized, forward["object_probabilities"], forward["canonical"], params
        )
    else:
        raise ValueError(f"unknown clustering method: {method}")
    clustering_ms = (time.perf_counter() - t0) * 1000.0
    return np.asarray(result["instance_labels"], dtype=np.int64), clustering_ms


# ------------------------------------------------------------ synthetic section
def run_synthetic(
    runner: ModelRunner,
    clustering_module,
    dataset_root: Path,
    split: str,
    method: str,
    method_params: dict[str, Any],
    limit: int | None,
    eps_sweep: bool,
) -> dict[str, Any]:
    from src.data.augmentation import PointCloudAugmentationConfig  # parent
    from src.data.pointnet2_instance_dataset import PointNet2InstanceSegDataset  # parent
    from src.training.metrics import SegmentationMeter  # parent

    metric_eval = clustering_module.evaluate_instance_predictions
    dataset_config = runner.config.get("dataset", {})
    dataset = PointNet2InstanceSegDataset(
        dataset_root,
        split,
        use_normals=runner.config.get("model", {}).get("input_features", "xyz_normal") == "xyz_normal",
        normalize=dataset_config.get("normalize", "scene_center"),
        min_points_per_instance=int(runner.config.get("loss", {}).get("min_points_per_instance", 16)),
        max_instances=int(dataset_config.get("max_instances", 128)),
        augment=PointCloudAugmentationConfig(enabled=False),
        seed=int(runner.config.get("seed", 7)),
    )
    if limit:
        dataset.files = dataset.files[:limit]

    base_params = {**runner.inference_config, **method_params}
    threshold = float(base_params.get("object_probability_threshold", 0.5))
    sweep_values = base_params.get("dbscan_eps_sweep_m", []) if (eps_sweep and method == "voting") else []

    meter = SegmentationMeter(runner.num_classes)
    samples: list[dict[str, Any]] = []
    for index in range(len(dataset)):
        item = dataset[index]
        points = item["points_camera_normalized"].numpy()
        target_instances = item["instance_labels"].numpy().astype(np.int64)
        target_semantic = item["semantic_labels"].numpy().astype(np.int64)
        forward = runner.forward(item["model_input"].numpy())
        labels, clustering_ms = cluster_with_method(
            clustering_module, method, points, forward, base_params
        )
        predicted_semantic = (forward["object_probabilities"] >= threshold).astype(np.int64)
        meter.update(predicted_semantic, target_semantic)
        instance_metrics = metric_eval(target_instances, labels, runner.metrics_config)
        row = {
            "raw_sample": str(item["raw_sample"]),
            "instance_precision": instance_metrics["instance_precision"],
            "instance_recall": instance_metrics["instance_recall"],
            "instance_mean_iou": instance_metrics["instance_mean_iou"],
            "cluster_count_gt": instance_metrics["cluster_count_gt"],
            "cluster_count_pred": instance_metrics["cluster_count_pred"],
            "merge_count": instance_metrics["merge_count"],
            "split_count": instance_metrics["split_count"],
            "forward_ms": round(forward["forward_ms"], 1),
            "clustering_ms": round(clustering_ms, 1),
        }
        for eps in sweep_values:
            sweep_labels, _ = cluster_with_method(
                clustering_module, method, points, forward, {**base_params, "dbscan_eps_m": float(eps)}
            )
            sweep_metrics = metric_eval(target_instances, sweep_labels, runner.metrics_config)
            row.setdefault("eps_sweep", []).append(
                {"dbscan_eps_m": float(eps),
                 "instance_mean_iou": sweep_metrics["instance_mean_iou"],
                 "instance_recall": sweep_metrics["instance_recall"],
                 "cluster_count_pred": sweep_metrics["cluster_count_pred"]}
            )
        samples.append(row)
        if (index + 1) % 25 == 0:
            print(f"  [synthetic] {index + 1}/{len(dataset)} samples")

    def mean_of(key: str) -> float:
        return float(np.mean([s[key] for s in samples])) if samples else 0.0

    return {
        "dataset_root": str(dataset_root),
        "split": split,
        "sample_count": len(samples),
        "method": method,
        "clustering_params": json_ready(base_params),
        "overall_semantic": {
            k: v for k, v in meter.compute().items() if k != "confusion_matrix"
        },
        "mean_instance_metrics": {
            "instance_precision": mean_of("instance_precision"),
            "instance_recall": mean_of("instance_recall"),
            "instance_mean_iou": mean_of("instance_mean_iou"),
            "cluster_count_pred": mean_of("cluster_count_pred"),
            "merge_count": mean_of("merge_count"),
            "split_count": mean_of("split_count"),
        },
        "timings_ms": {
            "forward_mean": mean_of("forward_ms"),
            "clustering_mean": mean_of("clustering_ms"),
            "clustering_p95": float(np.percentile([s["clustering_ms"] for s in samples], 95)) if samples else 0.0,
        },
        "samples": samples,
    }


# ----------------------------------------------------------------- real section
def load_real_frame(frame_dir: Path) -> dict[str, Any]:
    from src.data.depth_unprojection import unproject_depth_to_camera  # parent

    depth = np.load(frame_dir / "depth.npy").astype(np.float32)
    intrinsics = json.loads((frame_dir / "intrinsics.json").read_text(encoding="utf-8"))
    points, pixels = unproject_depth_to_camera(depth, intrinsics)
    normals = None
    if (frame_dir / "normal.npy").exists():
        normal_map = np.asarray(np.load(frame_dir / "normal.npy"), dtype=np.float32)
        normals = normal_map[pixels[:, 1].astype(np.int64), pixels[:, 0].astype(np.int64)]
    return {"points": points.astype(np.float32), "normals": normals, "name": frame_dir.name}


def run_real_frame(
    runner: ModelRunner,
    clustering_module,
    frame: dict[str, Any],
    method: str,
    method_params: dict[str, Any],
    scene_num_points: int,
    min_significant_points: int,
    seed: int = 7,
    preview_dir: Path | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import roc_auc_score

    from src.data.pointnet2_processing import voxel_sample_indices  # parent
    from src.inference.classical_segmentation import segment_scene_classical  # parent
    from src.inference.workspace_crop import (  # parent
        WorkspaceCropConfig,
        crop_workspace,
        fit_floor_plane,
    )

    points_full = frame["points"]
    normals_full = frame["normals"]

    # Reference stage: classical crest-split on the full cloud (frozen baseline
    # method) + a floor plane for the semantic-transfer masks.
    t0 = time.perf_counter()
    classical = segment_scene_classical(points_full, None)
    classical_ms = (time.perf_counter() - t0) * 1000.0
    plane = fit_floor_plane(points_full)
    height_full = plane.signed_height(points_full)

    def forward_on(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        pts = points_full[indices]
        nrm = None if normals_full is None else normals_full[indices]
        ctr = pts.mean(axis=0, keepdims=True).astype(np.float32)
        pts_norm = (pts - ctr).astype(np.float32)
        model_in = pts_norm if nrm is None else np.concatenate([pts_norm, nrm], axis=1)
        return pts, pts_norm, runner.forward(model_in)

    def voxel_16k(pts: np.ndarray) -> np.ndarray:
        if pts.shape[0] <= scene_num_points:
            return np.arange(pts.shape[0])
        rng = np.random.default_rng(seed)
        voxel_size = float(runner.inference_config.get("scene_voxel_size_m", 0.002))
        if str(runner.inference_config.get("scene_subsample", "voxel")) == "voxel":
            return np.asarray(voxel_sample_indices(
                pts, num_points=scene_num_points, voxel_size_m=voxel_size, rng=rng
            ))
        return rng.choice(pts.shape[0], size=scene_num_points, replace=False)

    # Transfer measurement: NO workspace crop (the frozen AUC/floor numbers
    # describe the raw semantic head against the real tote floor; the auto
    # crop would remove exactly the floor points being measured).
    transfer_idx = voxel_16k(points_full)
    _, _, transfer_forward = forward_on(transfer_idx)
    transfer_probs = transfer_forward["object_probabilities"]
    pipe_t = classical.instance_labels[transfer_idx] > 0
    floor_t = (np.abs(height_full[transfer_idx]) < 0.004) & ~pipe_t
    rest_t = ~pipe_t
    auc_rest = auc_floor = None
    if int(pipe_t.sum()) >= 100 and int(rest_t.sum()) >= 100:
        auc_rest = float(roc_auc_score(pipe_t.astype(np.int64), transfer_probs))
        if int(floor_t.sum()) >= 100:
            scored = pipe_t | floor_t
            auc_floor = float(roc_auc_score(pipe_t[scored].astype(np.int64), transfer_probs[scored]))
    transfer = {
        "auc_pipe_vs_rest": None if auc_rest is None else round(auc_rest, 4),
        "auc_pipe_vs_floor": None if auc_floor is None else round(auc_floor, 4),
        "pipe_p50": round(float(np.median(transfer_probs[pipe_t])), 4) if pipe_t.any() else None,
        "floor_p50": round(float(np.median(transfer_probs[floor_t])), 4) if floor_t.any() else None,
    }

    # Separation measurement: auto workspace crop -> voxel subsample -> forward
    # -> method-dispatched clustering (the production path).
    keep_idx, _crop_info = crop_workspace(points_full, WorkspaceCropConfig(mode="auto_plane"))
    keep_idx = np.asarray(keep_idx)
    sub_idx = voxel_16k(points_full[keep_idx])
    full_idx = keep_idx[sub_idx]
    points, points_normalized, forward = forward_on(full_idx)

    base_params = {**runner.inference_config, **method_params}
    labels, clustering_ms = cluster_with_method(
        clustering_module, method, points_normalized, forward, base_params
    )

    # Classical pseudo-GT on exactly the points the model scored (index chain).
    classical_labels_sub = classical.instance_labels[full_idx]
    probs = forward["object_probabilities"]
    matched = clustering_module.evaluate_instance_predictions(
        classical_labels_sub, labels, runner.metrics_config
    )

    # Topmost classical instance (rank 1 = highest above floor): best pred IoU.
    topmost_iou = 0.0
    topmost_mask = classical_labels_sub == 1
    if topmost_mask.any():
        for pred_id in (int(v) for v in np.unique(labels) if int(v) > 0):
            pred_mask = labels == pred_id
            union = int(np.count_nonzero(topmost_mask | pred_mask))
            if union:
                iou = int(np.count_nonzero(topmost_mask & pred_mask)) / union
                topmost_iou = max(topmost_iou, float(iou))

    report: dict[str, Any] = {
        "frame": frame["name"],
        "points_full": int(points_full.shape[0]),
        "points_model": int(points.shape[0]),
        "classical": {
            "instance_count": classical.instance_count,
            "instance_sizes_full_res": sorted(
                (inst.point_count for inst in classical.instances), reverse=True
            )[:12],
            "instances_on_model_points": int(
                len([v for v in np.unique(classical_labels_sub) if v > 0])
            ),
            "classical_ms": round(classical_ms, 1),
        },
        "model": {
            "method": method,
            "significant_clusters": significant_count(labels, min_significant_points),
            "min_significant_points": min_significant_points,
            "cluster_sizes": sorted(
                (int(c) for c in np.unique(labels[labels > 0], return_counts=True)[1]), reverse=True
            )[:12],
            "matched_vs_classical": {
                "matched": matched["matched_instance_count"],
                "classical_instances": matched["cluster_count_gt"],
                "mean_iou": matched["instance_mean_iou"],
                "merge_count": matched["merge_count"],
            },
            "topmost_instance_iou": round(topmost_iou, 4),
            "foreground_fraction": round(float((probs >= 0.5).mean()), 4),
            "timings_ms": {
                "forward": round(forward["forward_ms"], 1),
                "clustering": round(clustering_ms, 1),
                "stage_total": round(forward["forward_ms"] + clustering_ms, 1),
            },
        },
        "transfer": transfer,
    }

    if method == "voting":
        sweep = {}
        for eps in base_params.get("dbscan_eps_sweep_m", []):
            sweep_labels, _ = cluster_with_method(
                clustering_module, method, points_normalized, forward,
                {**base_params, "dbscan_eps_m": float(eps)},
            )
            sweep[f"{float(eps):.3f}"] = significant_count(sweep_labels, min_significant_points)
        report["model"]["significant_clusters_by_eps"] = sweep

    if preview_dir is not None:
        stem = frame["name"][-22:].strip("-")
        write_labeled_ply(preview_dir / f"{stem}_{method}_pred.ply", points, labels)
        write_labeled_ply(preview_dir / f"{stem}_classical.ply", points, classical_labels_sub)
        report["preview_files"] = [f"{stem}_{method}_pred.ply", f"{stem}_classical.ply"]
    return report


def run_real(
    runner: ModelRunner,
    clustering_module,
    real_set: Path,
    method: str,
    method_params: dict[str, Any],
    frames_filter: list[str] | None,
    min_significant_points: int,
    preview_dir: Path | None = None,
) -> dict[str, Any]:
    frame_dirs = sorted(p for p in real_set.iterdir() if p.is_dir() and (p / "depth.npy").exists())
    if frames_filter:
        frame_dirs = [p for p in frame_dirs if any(tag in p.name for tag in frames_filter)]
    frames: list[dict[str, Any]] = []
    for frame_dir in frame_dirs:
        frame = load_real_frame(frame_dir)
        result = run_real_frame(
            runner, clustering_module, frame, method, method_params,
            scene_num_points=16384, min_significant_points=min_significant_points,
            preview_dir=preview_dir,
        )
        frames.append(result)
        model = result["model"]
        transfer = result["transfer"]
        print(
            f"  [real] {result['frame'][-22:]}: classical={result['classical']['instance_count']} "
            f"model_significant={model['significant_clusters']} "
            f"matched={model['matched_vs_classical']['matched']}/{model['matched_vs_classical']['classical_instances']} "
            f"topmost_iou={model['topmost_instance_iou']} "
            f"auc_rest={transfer['auc_pipe_vs_rest']} floor_p50={transfer['floor_p50']} "
            f"stage_ms={model['timings_ms']['stage_total']}"
        )
    return {"set": str(real_set), "method": method, "frames": frames}


def frame_by_suffix(real_section: dict[str, Any], suffix: str) -> dict[str, Any] | None:
    for frame in real_section["frames"]:
        if frame["frame"].endswith(suffix):
            return frame
    return None


# ----------------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tag", required=True, help="Report name -> reports/<tag>.json")
    parser.add_argument("--checkpoint", help="Checkpoint to evaluate. Omit for baseline mode (frozen parent checkpoints).")
    parser.add_argument("--method", default="voting", choices=("voting", "embedding", "fusion", "canonical"))
    parser.add_argument("--method-params", default=None, help="JSON dict of clustering overrides, e.g. '{\"w_xyz\": 0.5}'.")
    parser.add_argument("--synthetic-dataset", default="wave3_raycast", help="config.yaml datasets key for the synthetic section.")
    parser.add_argument("--split", default="test", choices=("train", "val", "test"))
    parser.add_argument("--limit-synthetic", type=int, help="Evaluate only the first N synthetic samples.")
    parser.add_argument("--frames", help="Comma-separated real frame suffixes to include (default: all).")
    parser.add_argument("--skip-synthetic", action="store_true")
    parser.add_argument("--skip-real", action="store_true")
    parser.add_argument("--no-eps-sweep", action="store_true", help="Skip the DBSCAN eps sweep (voting only).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-significant-points", type=int, default=300,
                        help="Cluster size (at the 16k subsample) counted as a significant real instance.")
    parser.add_argument("--preview-dir", help="Write per-frame PLY overlays (pred + classical) here.")
    parser.add_argument("--out", help="Override output path (default reports/<tag>.json).")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml_config()
    parent = Path(config["parent_repo"])
    if not parent.exists():
        print(f"parent repo not found: {parent} (set config.yaml: parent_repo)")
        return 1
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    load_project_src()
    clustering_module = importlib.import_module("pis_src.inference.instance_clustering")

    from src.training.seed import seed_everything  # parent

    seed_everything(7)

    method_params = json.loads(args.method_params) if args.method_params else {}
    frames_filter = args.frames.split(",") if args.frames else None
    real_set = parent / config["real_eval"]["bending"]
    baselines = config.get("baselines", {})
    checks = GateChecks()

    report: dict[str, Any] = {
        "tag": args.tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "project_commit": git_commit(),
        "config": {"parent_repo": str(parent), "method": args.method, "method_params": method_params},
    }

    def evaluate_checkpoint(label: str, checkpoint_path: Path, *, synthetic: bool, real: bool) -> dict[str, Any]:
        print(f"[gates] checkpoint {label}: {checkpoint_path}")
        runner = ModelRunner(checkpoint_path, args.device)
        section: dict[str, Any] = {"checkpoint": str(checkpoint_path)}
        if synthetic:
            dataset_root = parent / config["datasets"][args.synthetic_dataset]
            section["synthetic"] = run_synthetic(
                runner, clustering_module, dataset_root, args.split,
                args.method, method_params, args.limit_synthetic, eps_sweep=not args.no_eps_sweep,
            )
        if real:
            section["real"] = run_real(
                runner, clustering_module, real_set, args.method, method_params,
                frames_filter, args.min_significant_points,
                preview_dir=Path(args.preview_dir) if args.preview_dir else None,
            )
        return section

    if args.checkpoint:
        # Single-checkpoint mode: the standard gate for every task after 0.2.
        section = evaluate_checkpoint("evaluated", Path(args.checkpoint),
                                      synthetic=not args.skip_synthetic, real=not args.skip_real)
        report["evaluated"] = section

        synth = section.get("synthetic")
        if synth and args.synthetic_dataset == "wave3_raycast" and not args.limit_synthetic:
            frozen = baselines.get("synthetic_wave3_test", {})
            checks.within("synthetic.object_iou", synth["overall_semantic"]["object_iou"],
                          float(frozen.get("object_iou", 0.982)), 0.01)
            checks.add("synthetic.instance_mean_iou >= baseline - 0.01",
                       round(synth["mean_instance_metrics"]["instance_mean_iou"], 4),
                       float(frozen.get("instance_mean_iou", 0.900)),
                       synth["mean_instance_metrics"]["instance_mean_iou"]
                       >= float(frozen.get("instance_mean_iou", 0.900)) - 0.01)
        real_section = section.get("real")
        if real_section:
            sparse = frame_by_suffix(real_section, "0000-points_intensity")
            pile = frame_by_suffix(real_section, "0003-points_intensity")
            if sparse:
                checks.add("real_0000.matched_vs_classical >= 6/8 (Task 1.3 gate)",
                           sparse["model"]["matched_vs_classical"]["matched"], ">= 6",
                           sparse["model"]["matched_vs_classical"]["matched"] >= 6)
            if pile:
                checks.add("real_0003.topmost_instance_iou >= 0.5 (Task 1.3 gate)",
                           pile["model"]["topmost_instance_iou"], ">= 0.5",
                           pile["model"]["topmost_instance_iou"] >= 0.5)
            budget_ms = float(config.get("perf", {}).get("devbox_clustering_budget_ms", 300))
            worst_clustering = max(f["model"]["timings_ms"]["clustering"] for f in real_section["frames"])
            checks.add("real.clustering_ms <= devbox budget", worst_clustering, f"<= {budget_ms}",
                       worst_clustering <= budget_ms)
    else:
        # Baseline mode (Task 0.2): reproduce every frozen number with the
        # parent checkpoint each number was measured with.
        ckpts = config["checkpoints"]
        wave3 = evaluate_checkpoint("wave3_best", parent / ckpts["wave3_best"], synthetic=True, real=True)
        report["wave3_best"] = wave3

        frozen_synth = baselines.get("synthetic_wave3_test", {})
        synth = wave3["synthetic"]
        checks.within("wave3.synthetic.object_iou", synth["overall_semantic"]["object_iou"],
                      float(frozen_synth.get("object_iou", 0.982)), 0.01)
        checks.within("wave3.synthetic.instance_precision",
                      synth["mean_instance_metrics"]["instance_precision"],
                      float(frozen_synth.get("instance_precision", 0.895)), 0.01)
        checks.within("wave3.synthetic.instance_recall",
                      synth["mean_instance_metrics"]["instance_recall"],
                      float(frozen_synth.get("instance_recall", 0.930)), 0.01)
        checks.within("wave3.synthetic.instance_mean_iou",
                      synth["mean_instance_metrics"]["instance_mean_iou"],
                      float(frozen_synth.get("instance_mean_iou", 0.900)), 0.01)

        frozen_real = baselines.get("real_frame_0000", {})
        sparse = frame_by_suffix(wave3["real"], "0000-points_intensity")
        if sparse:
            checks.add("wave3.real_0000.classical_instances",
                       sparse["classical"]["instance_count"],
                       int(frozen_real.get("classical_instances", 8)),
                       sparse["classical"]["instance_count"] == int(frozen_real.get("classical_instances", 8)))
            sweep_counts = sorted(set(sparse["model"]["significant_clusters_by_eps"].values()))
            lo, hi = frozen_real.get("voting_instances", [2, 4])
            checks.add("wave3.real_0000.voting_significant_clusters (eps sweep)",
                       sweep_counts, f"within [{lo}, {hi}]",
                       bool(sweep_counts) and min(sweep_counts) >= int(lo) and max(sweep_counts) <= int(hi))
        pile = frame_by_suffix(wave3["real"], "0003-points_intensity")
        if pile:
            checks.add("wave3.real_0003.recorded (pile held-out; no frozen number)",
                       {"classical_instances": pile["classical"]["instance_count"],
                        "voting_significant": pile["model"]["significant_clusters"]},
                       "informational", True, note="classical = topmost pipes + merged blob")

        frozen_transfer = baselines.get("semantic_transfer", {})
        wave4 = evaluate_checkpoint("wave4_full_best", parent / ckpts["wave4_full_best"],
                                    synthetic=False, real=True)
        report["wave4_full_best"] = wave4
        # "Keep, do not regress": one-sided floor at frozen - 0.03 run noise
        # (CUDA forward nondeterminism moves this metric ~ +/-0.015 per run).
        frame0_w4 = frame_by_suffix(wave4["real"], "0000-points_intensity")
        auc_w4 = None if frame0_w4 is None else frame0_w4["transfer"]["auc_pipe_vs_rest"]
        auc_floor_ref = float(frozen_transfer.get("auc_wave4", 0.83)) - 0.03
        checks.add("wave4.real_0000.auc_pipe_vs_rest", auc_w4,
                   f">= {auc_floor_ref:.2f} (frozen {frozen_transfer.get('auc_wave4', 0.83)}, no-regress floor)",
                   auc_w4 is not None and auc_w4 >= auc_floor_ref)

        wave3b_path = parent / ckpts.get(
            "wave3b_best",
            "experiments/pointnet2_instance_bending_pipe_wave3b_20260705_184514/checkpoints/best.pt",
        )
        if wave3b_path.exists():
            wave3b = evaluate_checkpoint("wave3b_best", wave3b_path, synthetic=False, real=True)
            report["wave3b_best"] = wave3b
            frame0 = frame_by_suffix(wave3b["real"], "0000-points_intensity")
            floor_p50 = None if frame0 is None else frame0["transfer"]["floor_p50"]
            checks.add("wave3b.real_0000.floor_p50", floor_p50,
                       f"<= 0.01 (frozen {frozen_transfer.get('floor_p50_wave3b', 0.001)})",
                       floor_p50 is not None and floor_p50 <= 0.01)
        else:
            checks.add("wave3b.real_0000.floor_p50", None, "checkpoint missing", False,
                       note=f"expected at {wave3b_path}")

    report["checks"] = checks.rows
    passed, total = checks.summary()
    report["checks_passed"] = f"{passed}/{total}"

    out_path = Path(args.out) if args.out else PROJECT_ROOT / "reports" / f"{args.tag}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(json_ready(report), indent=2), encoding="utf-8")

    print(f"\n[gates] {args.tag}: {passed}/{total} checks passed -> {out_path}")
    for row in checks.rows:
        status = "PASS" if row["pass"] else "FAIL"
        print(f"  [{status}] {row['name']}: {row['value']} (ref {row['reference']}) {row['note']}")
    return 0 if passed == total else 2


if __name__ == "__main__":
    raise SystemExit(main())
