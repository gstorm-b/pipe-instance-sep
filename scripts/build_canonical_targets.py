"""Build per-point canonical-coordinate GT sidecars for processed samples.

Tier-3 spike. For every processed .npz whose raw generator sample is
resolvable, writes `<name>.canonical.npz` next to it:

    canonical  (N, 3) float32   object-frame coords / model diameter
    valid      (N,)   bool      instance points with a known pose

Sidecars live in `<split>/canonical/<name>.npz` - a SUBDIRECTORY, because the
parent dataset globs `<split>/*.npz` and must never pick sidecars up as
training samples.

Real pseudo-label samples have no poses -> no sidecar (the canonical loss
is masked out for them; semantic/offset/embedding still train).

    python scripts/build_canonical_targets.py --root <processed root> [--splits train,val,test]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    import yaml

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="Processed dataset root (parent-relative or absolute).")
    parser.add_argument("--splits", default="train,val,test")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    from src.data.pose_crop_dataset import (  # parent
        positive_forward_depth_to_metadata_camera,
        rigid_object_to_camera_from_scaled,
    )

    manifest = json.loads((parent / "models/bending_pipe/v2/manifest.json").read_text(encoding="utf-8"))
    diameter = float(manifest["model"]["diameter_m"])
    print(f"[canonical] diameter {diameter:.4f} m")

    root = Path(args.root)
    if not root.is_absolute():
        root = parent / root
    pose_cache: dict[str, dict[int, np.ndarray] | None] = {}

    def poses_for(raw_sample: str) -> dict[int, np.ndarray] | None:
        if raw_sample in pose_cache:
            return pose_cache[raw_sample]
        result: dict[int, np.ndarray] | None = None
        if "__" in raw_sample and not raw_sample.startswith(("real__", "removal__")):
            raw_dir, sample = raw_sample.split("__", 1)
            meta_path = parent / "synthetic-data" / raw_dir / sample / "metadata.json"
            if meta_path.exists():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                result = {
                    int(inst["instance_id"]): rigid_object_to_camera_from_scaled(
                        np.asarray(inst["object_to_camera"], dtype=np.float64)
                    )
                    for inst in meta.get("instances", [])
                }
        pose_cache[raw_sample] = result
        return result

    totals = {"written": 0, "skipped_no_pose": 0, "existing": 0}
    for split in args.splits.split(","):
        split_dir = root / split
        if not split_dir.exists():
            continue
        sidecar_dir = split_dir / "canonical"
        sidecar_dir.mkdir(exist_ok=True)
        for npz_path in sorted(split_dir.glob("*.npz")):
            if npz_path.name.endswith(".canonical.npz"):
                continue
            out_path = sidecar_dir / npz_path.name
            if out_path.exists() and not args.overwrite:
                totals["existing"] += 1
                continue
            with np.load(npz_path) as data:
                raw_sample = str(np.asarray(data["raw_sample"]).item())
                poses = poses_for(raw_sample)
                if poses is None:
                    totals["skipped_no_pose"] += 1
                    continue
                points = np.asarray(data["points"], dtype=np.float64)
                instance_labels = np.asarray(data["instance_labels"], dtype=np.int64)
            points_meta = positive_forward_depth_to_metadata_camera(points).astype(np.float64)
            canonical = np.zeros_like(points, dtype=np.float32)
            valid = np.zeros(points.shape[0], dtype=np.bool_)
            for iid in (int(v) for v in np.unique(instance_labels) if int(v) > 0):
                pose = poses.get(iid)
                if pose is None:
                    continue
                mask = instance_labels == iid
                rotation, translation = pose[:3, :3], pose[:3, 3]
                canonical[mask] = (((points_meta[mask] - translation) @ rotation) / diameter).astype(np.float32)
                valid[mask] = True
            np.savez_compressed(out_path, canonical=canonical, valid=valid)
            totals["written"] += 1
        print(f"  {split}: done ({totals})")
    print(f"[canonical] {totals} -> {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
