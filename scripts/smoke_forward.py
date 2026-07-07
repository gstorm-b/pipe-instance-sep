"""Scaffold smoke check (Task 0.1 verification).

Loads the parent repo's wave-3 instance checkpoint, runs a forward pass on one
wave-4 (SGM) processed sample, and prints the three head outputs. Passing this
means: config.yaml points at a valid parent checkout, the copied model code
loads shipped weights, and the data contract is intact.

    python scripts/smoke_forward.py [--device cpu|cuda]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_config() -> dict:
    import yaml

    return yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    import torch

    from src.models.pointnet2_instance_seg import build_pointnet2_instance_seg_from_config
    from src.training.checkpoint import load_checkpoint

    config = load_config()
    parent = Path(config["parent_repo"])
    checkpoint_path = parent / config["checkpoints"]["wave3_best"]
    dataset_dir = parent / config["datasets"]["wave4_sgm"] / "test"

    samples = sorted(dataset_dir.glob("*.npz"))
    if not samples:
        print(f"no processed samples under {dataset_dir}; check config.yaml parent_repo")
        return 1

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
    model_config = dict(checkpoint.get("config", {}))
    model = build_pointnet2_instance_seg_from_config(model_config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()

    with np.load(samples[0]) as data:
        points = np.asarray(data["points"], dtype=np.float32)
        features = np.asarray(data["features"], dtype=np.float32)
        n_instances = len({int(v) for v in np.unique(data["instance_labels"]) if int(v) > 0})
    centered = points - points.mean(axis=0, keepdims=True)
    model_input = torch.from_numpy(np.concatenate([centered, features], axis=1)).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(model_input)

    print(f"checkpoint: {checkpoint_path.name} | sample: {samples[0].name} ({n_instances} GT instances)")
    for key in ("semantic_logits", "offsets", "embeddings"):
        tensor = outputs[key]
        print(f"  {key}: {tuple(tensor.shape)} | mean {float(tensor.float().mean()):+.4f}")
    fg = torch.softmax(outputs["semantic_logits"], dim=-1)[0, :, 1]
    print(f"  foreground fraction @0.5: {float((fg > 0.5).float().mean()):.1%}")
    print("scaffold OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
