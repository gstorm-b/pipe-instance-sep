"""Render review views for the separation stage on real frames (Task 3.2).

For each real frame, one PNG row of top-down (camera x/y, metres) panels:
classical pseudo-GT, then each requested clustering method's prediction,
then the semantic foreground probability. Same pipeline as run_gates.py's
real section (auto crop -> voxel 16k -> forward -> method dispatch), so what
you see is exactly what the gates measured.

    python scripts/render_views.py --checkpoint <pt> --tag wave4b_views \
        --methods voting,embedding,fusion \
        --fusion-params '{"center_scale_m": 0.03, "embedding_scale": 2.0, "algorithm": "dbscan"}'

Output: reports/views/<tag>/<frame>.png
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from run_gates import (  # noqa: E402
    INSTANCE_COLOR_TABLE,
    ModelRunner,
    cluster_with_method,
    load_project_src,
    load_real_frame,
    load_yaml_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tag", required=True, help="Output folder name under reports/views/.")
    parser.add_argument("--frames", default=None, help="Comma-separated frame suffixes (default: all).")
    parser.add_argument("--methods", default="voting,embedding,fusion")
    parser.add_argument("--voting-params", default="{}")
    parser.add_argument("--embedding-params", default="{}")
    parser.add_argument("--fusion-params",
                        default='{"center_scale_m": 0.03, "embedding_scale": 2.0, "algorithm": "dbscan"}')
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dpi", type=int, default=110)
    return parser.parse_args()


def label_colors(labels: np.ndarray) -> np.ndarray:
    colors = INSTANCE_COLOR_TABLE[np.where(labels > 0, (labels - 1) % 20 + 1, 0)]
    return colors.astype(np.float32) / 255.0


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    method_params = {
        "voting": json.loads(args.voting_params),
        "embedding": json.loads(args.embedding_params),
        "fusion": json.loads(args.fusion_params),
    }

    real_set = parent / config["real_eval"]["bending"]
    frame_dirs = sorted(p for p in real_set.iterdir() if p.is_dir() and (p / "depth.npy").exists())
    if args.frames:
        tags = args.frames.split(",")
        frame_dirs = [p for p in frame_dirs if any(t in p.name for t in tags)]

    out_dir = PROJECT_ROOT / "reports" / "views" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    for frame_dir in frame_dirs:
        frame = load_real_frame(frame_dir)
        points_full, normals_full = frame["points"], frame["normals"]
        classical = segment_scene_classical(points_full, None)
        keep, _ = crop_workspace(points_full, WorkspaceCropConfig(mode="auto_plane"))
        keep = np.asarray(keep)
        rng = np.random.default_rng(7)
        crop_points = points_full[keep]
        if crop_points.shape[0] > 16384:
            sub = np.asarray(voxel_sample_indices(crop_points, num_points=16384, voxel_size_m=0.002, rng=rng))
        else:
            sub = np.arange(crop_points.shape[0])
        idx = keep[sub]
        points = points_full[idx]
        normals = None if normals_full is None else normals_full[idx]
        center = points.mean(axis=0, keepdims=True).astype(np.float32)
        points_normalized = (points - center).astype(np.float32)
        model_input = points_normalized if normals is None else np.concatenate([points_normalized, normals], axis=1)
        forward = runner.forward(model_input)
        classical_labels = classical.instance_labels[idx]

        panels: list[tuple[str, np.ndarray | None, np.ndarray | None]] = [
            (f"classical pseudo-GT ({len([v for v in np.unique(classical_labels) if v > 0])} inst)",
             label_colors(classical_labels), None),
        ]
        for method in methods:
            params = {**runner.inference_config, **method_params.get(method, {})}
            labels, _ms = cluster_with_method(clustering_module, method, points_normalized, forward, params)
            n = len([v for v in np.unique(labels) if v > 0])
            panels.append((f"{method} ({n} clusters)", label_colors(labels), None))
        panels.append(("P(foreground)", None, forward["object_probabilities"]))

        x, y = points[:, 0], points[:, 1]
        fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.6), dpi=args.dpi)
        fig.patch.set_facecolor("#111111")
        short = frame_dir.name[-22:].strip("-")
        for ax, (title, colors, scalars) in zip(np.atleast_1d(axes), panels):
            ax.set_facecolor("#111111")
            if colors is not None:
                ax.scatter(x, y, c=colors, s=1.2, linewidths=0, rasterized=True)
            else:
                sc = ax.scatter(x, y, c=scalars, cmap="inferno", vmin=0.0, vmax=1.0,
                                s=1.2, linewidths=0, rasterized=True)
                cbar = fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.02)
                cbar.ax.tick_params(colors="#aaaaaa", labelsize=6)
            ax.set_title(title, color="#dddddd", fontsize=9)
            ax.set_aspect("equal")
            ax.invert_yaxis()  # camera y points down-ish in image terms
            ax.tick_params(colors="#666666", labelsize=6)
            for spine in ax.spines.values():
                spine.set_color("#444444")
        fig.suptitle(f"{short}  |  {Path(args.checkpoint).parent.parent.name} ({Path(args.checkpoint).name})",
                     color="#ffffff", fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        out_path = out_dir / f"{short}.png"
        fig.savefig(out_path, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"  wrote {out_path}")

    print(f"[views] {len(frame_dirs)} frames -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
