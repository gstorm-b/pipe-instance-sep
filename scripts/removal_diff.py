"""Removal-diff capture tooling (Task 3.1): label, rehearse, export.

  label     ordered real capture folder (import-pcd layout) -> per-frame
            seg_labels.npy + preview + removal_diff_report.json
  rehearse  synthetic rehearsal on a parent generator sample: synthesize the
            removal sequence from sensor_data.npz, recover masks, score IoU
            against the GT instance_mask (acceptance: >= 0.9 each)
  export    labeled frames -> processed .npz training samples (same schema
            as the parent's pseudo-label builder, labels from seg_labels.npy)

    python scripts/removal_diff.py label --set real-data/bending_pile_seq
    python scripts/removal_diff.py rehearse --raw <parent>/synthetic-data/bending_pipe_4/sample_000000
    python scripts/removal_diff.py export --set real-data/bending_pile_seq \
        --out processed-data/real_bending_removal --copies 30

The capture protocol and operator checklist live in
docs/removal-diff-capture.md. Frame order: fullest pile FIRST (capture, remove
one part, capture, ... down to the empty bin). Use --reverse if the folder
sorts emptiest-first.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

# Import layout rule (see run_gates.py): the PARENT repo owns the top-level
# `src` name (needed by cmd_export); this project's code loads as `pis_src`.
import importlib  # noqa: E402

from run_gates import load_project_src  # noqa: E402

load_project_src()
_core = importlib.import_module("pis_src.labeling.removal_diff")
RemovalDiffConfig = _core.RemovalDiffConfig
label_sequence = _core.label_sequence
mask_iou = _core.mask_iou

_PALETTE = np.array(
    [[230, 25, 75], [60, 180, 75], [0, 130, 200], [245, 130, 48], [145, 30, 180],
     [70, 240, 240], [240, 50, 230], [210, 245, 60], [250, 190, 212], [0, 128, 128],
     [220, 190, 255], [170, 110, 40], [255, 250, 200], [128, 0, 0], [170, 255, 195]],
    dtype=np.uint8,
)


def _config_from_args(args: argparse.Namespace) -> RemovalDiffConfig:
    overrides: dict[str, Any] = {}
    for field in ("diff_threshold_m", "consistency_tol_m", "min_component_px", "residual_warn_m"):
        value = getattr(args, field, None)
        if value is not None:
            overrides[field] = value
    if getattr(args, "no_dropout_reveal", False):
        overrides["include_dropout_reveal"] = False
    return RemovalDiffConfig.from_mapping(overrides)


def _write_preview(path: Path, labels: np.ndarray) -> None:
    try:
        from PIL import Image
    except ImportError:
        return
    preview = np.full((*labels.shape, 3), 45, dtype=np.uint8)
    fg = labels > 0
    preview[fg] = _PALETTE[(labels[fg] - 1) % len(_PALETTE)]
    Image.fromarray(preview).save(path)


def _ordered_frames(args: argparse.Namespace) -> list[Path]:
    set_dir = Path(args.set)
    frames = sorted(p for p in set_dir.iterdir() if p.is_dir() and (p / "depth.npy").exists())
    if getattr(args, "frames", None):
        tags = args.frames.split(",")
        frames = [p for p in frames if any(tag in p.name for tag in tags)]
    if getattr(args, "reverse", False):
        frames = frames[::-1]
    return frames


# ---------------------------------------------------------------------- label
def cmd_label(args: argparse.Namespace) -> int:
    frames = _ordered_frames(args)
    if len(frames) < 2:
        print(f"need at least 2 ordered frames under {args.set}")
        return 1
    cfg = _config_from_args(args)
    depths = [np.load(frame / "depth.npy").astype(np.float32) for frame in frames]
    labels, report = label_sequence(depths, cfg)

    for index, frame in enumerate(frames[:-1]):
        np.save(frame / "seg_labels.npy", labels[index].astype(np.int64))
        _write_preview(frame / "seg_labels_preview.png", labels[index])
        instance_ids = sorted(int(v) for v in np.unique(labels[index]) if v > 0)
        print(f"  {frame.name}: {len(instance_ids)} instances "
              f"({int((labels[index] > 0).sum())} px)")
    for pair in report["pairs"]:
        for warning in pair["warnings"]:
            print(f"  [WARN] step {pair['step']}: {warning}")

    report_out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "set": str(args.set),
        "frames": [frame.name for frame in frames],
        **report,
    }
    report_path = Path(args.set) / "removal_diff_report.json"
    report_path.write_text(json.dumps(report_out, indent=2), encoding="utf-8")
    print(f"wrote {report_path} ({report['n_steps']} removal steps; "
          f"{len(report['warnings'])} warnings)")
    return 0


# -------------------------------------------------------------------- rehearse
def _fit_plane(points: np.ndarray) -> np.ndarray:
    """Least-squares plane n.p = d through camera-frame points -> [nx,ny,nz,d]."""

    centroid = points.mean(axis=0)
    centered = points - centroid
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    normal = vt[-1]
    return np.array([*normal, float(normal @ centroid)])


def _fit_bin_floor_camera(points: np.ndarray, *, inlier_m: float = 0.004, iterations: int = 3) -> np.ndarray:
    """Fit the BIN FLOOR plane: generator backgrounds mix table, walls and
    floor at very different depths, so fit only the deepest band and refine
    on inliers (the pile rests on the deepest dominant plane)."""

    deep_cut = np.percentile(points[:, 2], 90)
    subset = points[points[:, 2] >= deep_cut]
    plane = _fit_plane(subset)
    for _ in range(iterations):
        residual = np.abs(subset @ plane[:3] - plane[3])
        inliers = subset[residual < inlier_m]
        if inliers.shape[0] < 500:
            break
        plane = _fit_plane(inliers)
    return plane


def _plane_depth_at_pixels(plane: np.ndarray, us: np.ndarray, vs: np.ndarray, intrinsics: dict) -> np.ndarray:
    """Ray-plane depth using the pipeline convention x=(u-cx)/fx*z, y=-(v-cy)/fy*z."""

    dx = (us - float(intrinsics["cx"])) / float(intrinsics["fx"])
    dy = -(vs - float(intrinsics["cy"])) / float(intrinsics["fy"])
    denominator = plane[0] * dx + plane[1] * dy + plane[2]
    denominator = np.where(np.abs(denominator) < 1e-9, 1e-9, denominator)
    return (plane[3] / denominator).astype(np.float32)


def cmd_rehearse(args: argparse.Namespace) -> int:
    sample_dir = Path(args.raw)
    sensor = np.load(sample_dir / "sensor_data.npz")
    depth0 = np.asarray(sensor["depth_m"], dtype=np.float32)
    instance_mask = np.asarray(sensor["instance_mask"]).astype(np.int64)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    intrinsics = metadata["camera_intrinsics"]
    rng = np.random.default_rng(args.seed)
    cfg = _config_from_args(args)

    # Topmost-first removal order (closest mean depth = on top), as the
    # operator protocol prescribes.
    # A single-layer render cannot simulate under-part reveal (removing a part
    # fills with floor, so occluded parts never gain visibility the way they
    # do at the real cell). The faithful rehearsal is therefore the TOP LAYER:
    # parts substantially visible in the original frame. Stacked-part reveal
    # physics is covered exactly by tests/test_removal_diff.py.
    ids = [int(v) for v in np.unique(instance_mask) if v > 0]
    visible_px = {iid: int((instance_mask == iid).sum()) for iid in ids}
    median_px = float(np.median(list(visible_px.values()))) if visible_px else 0.0
    eligibility_px = max(2 * cfg.min_component_px, int(0.6 * median_px))
    eligible = [iid for iid in ids if visible_px[iid] >= eligibility_px]
    skipped = [iid for iid in ids if visible_px[iid] < eligibility_px]
    order = sorted(eligible, key=lambda iid: float(depth0[(instance_mask == iid) & (depth0 > 0)].mean()))
    if args.steps:
        order = order[: args.steps]
    print(f"[rehearse] {len(order)} top-layer parts of {len(ids)} total "
          f"(visibility cut {eligibility_px} px; {len(skipped)} occluded parts skipped)")

    background = (instance_mask == 0) & (depth0 > 0)
    vs, us = np.nonzero(background)
    zs = depth0[vs, us]
    dx = (us - float(intrinsics["cx"])) / float(intrinsics["fx"])
    dy = -(vs - float(intrinsics["cy"])) / float(intrinsics["fy"])
    floor_points = np.stack([dx * zs, dy * zs, zs], axis=1)
    sample_idx = rng.choice(floor_points.shape[0], size=min(40000, floor_points.shape[0]), replace=False)
    plane = _fit_bin_floor_camera(floor_points[sample_idx])
    floor_residual = np.abs(floor_points[sample_idx] @ plane[:3] - plane[3])
    print(f"[rehearse] bin-floor fit: inlier fraction {(floor_residual < 0.004).mean():.2f} "
          f"(residual p50 {np.percentile(floor_residual, 50) * 1000:.1f} mm over all background)")

    def capture(depth: np.ndarray) -> np.ndarray:
        noisy = depth.copy()
        valid = noisy > 0
        noisy[valid] += rng.normal(0.0, args.noise_m, int(valid.sum())).astype(np.float32)
        dropout = (rng.uniform(0.0, 1.0, noisy.shape) < args.dropout) & valid
        noisy[dropout] = 0.0
        return noisy

    # Synthesize the sequence: removal reveals the fitted floor plane. This
    # under-tests part-on-part reveals (single-layer render); the hermetic
    # unit test covers true stacked reveals analytically.
    depths = [capture(depth0)]
    current = depth0.copy()
    for iid in order:
        removed = instance_mask == iid
        vs_r, us_r = np.nonzero(removed)
        current = current.copy()
        current[vs_r, us_r] = _plane_depth_at_pixels(plane, us_r.astype(np.float64), vs_r.astype(np.float64), intrinsics)
        depths.append(capture(current))

    labels, report = label_sequence(depths, cfg)

    rows = []
    passed = True
    for step, iid in enumerate(order):
        # GT restricted to pixels the sensor measured in the scored frame:
        # the labeler (and the processed samples built from these frames)
        # only ever see valid-depth pixels.
        gt_step = (instance_mask == iid) & (depths[step] > 0)
        gt_frame0 = (instance_mask == iid) & (depths[0] > 0)
        recovered = labels[step] == (step + 1)
        step_iou = mask_iou(recovered, gt_step)
        frame0_iou = mask_iou(labels[0] == (step + 1), gt_frame0)
        ok = step_iou >= args.iou_threshold and frame0_iou >= args.iou_threshold
        passed &= ok
        # Analysis: fraction of this part's GT pixels lying within the diff
        # threshold of the floor fill (the taper band a depth-diff labeler
        # physically cannot separate from the floor).
        vs_g, us_g = np.nonzero(instance_mask == iid)
        fill_at_gt = _plane_depth_at_pixels(plane, us_g.astype(np.float64), vs_g.astype(np.float64), intrinsics)
        taper = float(np.mean((fill_at_gt - depth0[vs_g, us_g]) < cfg.diff_threshold_m))
        rows.append({"instance_id": iid, "step": step + 1, "visible_px": visible_px[iid],
                     "step_iou": round(step_iou, 4), "frame0_iou": round(frame0_iou, 4),
                     "gt_taper_fraction": round(taper, 4), "pass": ok})
        print(f"  part {iid}: step_iou={step_iou:.3f} frame0_iou={frame0_iou:.3f} "
              f"taper={taper:.2f} {'PASS' if ok else 'FAIL'}")

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "raw_sample": str(sample_dir),
        "n_parts_removed": len(order),
        "skipped_small_instances": skipped,
        "noise_m": args.noise_m,
        "dropout": args.dropout,
        "iou_threshold": args.iou_threshold,
        "parts": rows,
        "min_step_iou": min((r["step_iou"] for r in rows), default=0.0),
        "min_frame0_iou": min((r["frame0_iou"] for r in rows), default=0.0),
        "sequence_warnings": report["warnings"],
        "pass": passed,
        "note": "single-layer render limitation: removal fills with the bin-floor plane, so "
                "(a) surfaces revealed under a removed part cannot show the true under-part, and "
                "(b) a deep part's region hidden by an ALREADY-REMOVED occluder stays floor-fill "
                "instead of unifying with the part - its mask stays fragmented and sub-min "
                "fragments are lost. At the real cell those pixels show the part itself and the "
                "mask is whole. True stacked reveals + occluder-gated satellite rescue are "
                "covered exactly by tests/test_removal_diff.py.",
    }
    out_path = PROJECT_ROOT / "reports" / f"removal_rehearsal_{sample_dir.parent.name}_{sample_dir.name}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[rehearse] {'PASS' if passed else 'FAIL'} ({len(rows)} parts, "
          f"min step IoU {out['min_step_iou']:.3f}) -> {out_path}")
    return 0 if passed else 2


# ---------------------------------------------------------------------- export
def cmd_export(args: argparse.Namespace) -> int:
    import yaml

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    from src.data.depth_unprojection import unproject_depth_to_camera  # parent
    from src.data.pointnet2_processing import voxel_sample_indices  # parent

    frames = [p for p in _ordered_frames(args) if (p / "seg_labels.npy").exists()]
    if not frames:
        print(f"no labeled frames (seg_labels.npy) under {args.set}; run `label` first")
        return 1

    out_root = Path(args.out)
    for split in ("train", "val", "test"):
        (out_root / split).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    manifest = []
    total_written = 0
    for frame_dir in frames:
        depth = np.load(frame_dir / "depth.npy").astype(np.float32)
        intrinsics = json.loads((frame_dir / "intrinsics.json").read_text(encoding="utf-8"))
        grid = np.load(frame_dir / "seg_labels.npy").astype(np.int64)
        points, pixels = unproject_depth_to_camera(depth, intrinsics)
        pixel_idx = pixels.astype(np.int64)
        labels = grid[pixel_idx[:, 1], pixel_idx[:, 0]]
        features = None
        if (frame_dir / "normal.npy").exists():
            normal = np.asarray(np.load(frame_dir / "normal.npy"), dtype=np.float32)
            features = normal[pixel_idx[:, 1], pixel_idx[:, 0]]

        n_instances = len([v for v in np.unique(labels) if v > 0])
        if n_instances == 0:
            print(f"  {frame_dir.name}: no labeled instances - skipped")
            continue
        for copy in range(args.copies + args.val_copies):
            indices = voxel_sample_indices(points, num_points=args.num_points,
                                           voxel_size_m=args.voxel_size_m, rng=rng)
            arrays = {
                "points": points[indices].astype(np.float32),
                "semantic_labels": (labels[indices] > 0).astype(np.int64),
                "instance_labels": labels[indices].astype(np.int64),
                "point_pixels": pixels[indices].astype(np.uint16),
                "raw_sample": np.asarray(f"removal__{frame_dir.name}"),
            }
            if features is not None:
                arrays["features"] = features[indices].astype(np.float32)
            split = "train" if copy < args.copies else "val"
            np.savez_compressed(out_root / split / f"removal_{frame_dir.name}_{copy:03d}.npz", **arrays)
            total_written += 1
        fg = float((labels > 0).mean())
        manifest.append({"frame": frame_dir.name, "instances": n_instances, "foreground": round(fg, 4)})
        print(f"  {frame_dir.name}: {n_instances} instances, fg {fg:.1%}")

    (out_root / "removal_manifest.json").write_text(
        json.dumps({"set": str(args.set), "frames": manifest,
                    "source": "removal_diff", "copies": args.copies,
                    "val_copies": args.val_copies}, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {total_written} samples to {out_root}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_config_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--diff-threshold-m", type=float, dest="diff_threshold_m")
        p.add_argument("--consistency-tol-m", type=float, dest="consistency_tol_m")
        p.add_argument("--min-component-px", type=int, dest="min_component_px")
        p.add_argument("--residual-warn-m", type=float, dest="residual_warn_m")
        p.add_argument("--no-dropout-reveal", action="store_true", dest="no_dropout_reveal")

    p_label = sub.add_parser("label", help="label an ordered real capture folder")
    p_label.add_argument("--set", required=True, help="Capture set folder (import-pcd layout).")
    p_label.add_argument("--frames", help="Comma-separated name substrings to include (default: all).")
    p_label.add_argument("--reverse", action="store_true", help="Folder sorts emptiest-first.")
    add_config_args(p_label)
    p_label.set_defaults(func=cmd_label)

    p_reh = sub.add_parser("rehearse", help="synthetic rehearsal on a parent generator sample")
    p_reh.add_argument("--raw", required=True, help="Raw sample dir with sensor_data.npz + metadata.json.")
    p_reh.add_argument("--steps", type=int, help="Remove only the top K parts (default: all).")
    p_reh.add_argument("--noise-m", type=float, default=0.0005, dest="noise_m")
    p_reh.add_argument("--dropout", type=float, default=0.03)
    p_reh.add_argument("--iou-threshold", type=float, default=0.9, dest="iou_threshold")
    p_reh.add_argument("--seed", type=int, default=7)
    add_config_args(p_reh)
    p_reh.set_defaults(func=cmd_rehearse)

    p_exp = sub.add_parser("export", help="labeled frames -> processed training samples")
    p_exp.add_argument("--set", required=True)
    p_exp.add_argument("--frames", help="Comma-separated name substrings to include.")
    p_exp.add_argument("--reverse", action="store_true")
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--copies", type=int, default=30)
    p_exp.add_argument("--val-copies", type=int, default=3, dest="val_copies")
    p_exp.add_argument("--num-points", type=int, default=16384, dest="num_points")
    p_exp.add_argument("--voxel-size-m", type=float, default=0.002, dest="voxel_size_m")
    p_exp.add_argument("--seed", type=int, default=7)
    p_exp.set_defaults(func=cmd_export)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
