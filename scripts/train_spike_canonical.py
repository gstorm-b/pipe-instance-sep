"""Tier-3 spike trainer: canonical-coordinate head on the existing backbone.

Compact training loop owned by this repo (the parent script cannot know about
canonical targets). Recipe = wave4b cwnone + a canonical smooth-L1 head:
semantic 1.0 (unweighted CE), offset 10.0, embedding 0.5, canonical 2.0.
Augmentation stays OFF so the .canonical.npz sidecars remain index-aligned
(canonical coords are rigid-invariant, but dropout/outlier augmentation
changes point sets). Saves epoch_NN.pt every epoch for curve analysis.

    python scripts/train_spike_canonical.py [--epochs 10]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import importlib  # noqa: E402

from run_gates import load_project_src, load_yaml_config  # noqa: E402

load_project_src()
_models = importlib.import_module("pis_src.models.pointnet2_instance_seg")
_losses = importlib.import_module("pis_src.training.instance_losses")
_ckpt = importlib.import_module("pis_src.training.checkpoint")

SPIKE_LOSS = {
    "semantic_weight": 1.0,
    "offset_weight": 10.0,
    "embedding_weight": 0.5,
    "canonical_weight": 2.0,
    "delta_var": 0.5,
    "delta_dist": 1.5,
    "min_points_per_instance": 16,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="processed-data/pointnet2_semseg_bending_pipe_wave4b")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=3e-4, dest="learning_rate")
    parser.add_argument("--init-checkpoint",
                        default="experiments/pointnet2_instance_bending_pipe_wave3_20260705_151900/checkpoints/best.pt",
                        help="Parent-relative or absolute path.")
    parser.add_argument("--experiment-root", default=str(PROJECT_ROOT / "experiments"), dest="experiment_root")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-train", type=int, dest="limit_train")
    parser.add_argument("--limit-val", type=int, dest="limit_val")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml_config()
    parent = Path(config["parent_repo"])
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))

    import torch
    from torch.utils.data import DataLoader, Dataset

    from src.data.augmentation import PointCloudAugmentationConfig  # parent
    from src.data.pointnet2_instance_dataset import PointNet2InstanceSegDataset  # parent
    from src.training.seed import seed_everything  # parent

    seed_everything(7)
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    root = Path(args.root)
    if not root.is_absolute():
        root = parent / root
    init_path = Path(args.init_checkpoint)
    if not init_path.is_absolute():
        init_path = parent / init_path

    class WithCanonical(Dataset):
        def __init__(self, base: Dataset) -> None:
            self.base = base

        def __len__(self) -> int:
            return len(self.base)

        def __getitem__(self, index: int):
            item = self.base[index]
            path = Path(item["path"])
            sidecar = path.parent / "canonical" / path.name
            n = item["points"].shape[0]
            if sidecar.exists():
                with np.load(sidecar) as data:
                    item["canonical_targets"] = torch.from_numpy(np.asarray(data["canonical"], dtype=np.float32))
                    item["canonical_valid"] = torch.from_numpy(np.asarray(data["valid"], dtype=np.bool_))
            else:
                item["canonical_targets"] = torch.zeros(n, 3)
                item["canonical_valid"] = torch.zeros(n, dtype=torch.bool)
            return item

    def build_split(split: str, limit: int | None):
        base = PointNet2InstanceSegDataset(
            root, split, use_normals=True, normalize="scene_center",
            min_points_per_instance=16, augment=PointCloudAugmentationConfig(enabled=False), seed=7,
        )
        if limit:
            base.files = base.files[:limit]
        return DataLoader(WithCanonical(base), batch_size=1, shuffle=(split == "train"), num_workers=0)

    train_loader = build_split("train", args.limit_train)
    val_loader = build_split("val", args.limit_val)

    model_config = {
        "model": {
            "num_classes": 2, "input_features": "xyz_normal", "ops_backend": "pytorch3d",
            "sa_npoints": [1024, 256, 64], "sa_nsamples": [32, 32, 32],
            "dropout": 0.0, "embedding_dim": 8, "with_canonical_head": True,
        },
        "loss": dict(SPIKE_LOSS),
        "inference": {
            "object_probability_threshold": 0.5, "scene_subsample": "voxel",
            "scene_voxel_size_m": 0.002, "dbscan_eps_m": 0.006,
            "dbscan_min_samples": 8, "min_cluster_points": 32,
        },
        "metrics": {"instance_iou_threshold": 0.5, "ignore_gt_instances_below_points": 32},
        "seed": 7,
        "spike": "tier3_canonical",
    }
    model = _models.build_pointnet2_instance_seg_from_config(model_config).to(device)
    init_state = _ckpt.load_checkpoint(init_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(init_state["model_state"], strict=False)
    print(f"[spike] init from {init_path.name}: fresh={sorted({m.split('.')[0] for m in missing})} "
          f"unexpected={len(unexpected)}")
    criterion = _losses.PointNet2InstanceLoss(SPIKE_LOSS).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment = Path(args.experiment_root) / f"spike_canonical_{stamp}"
    (experiment / "checkpoints").mkdir(parents=True)
    (experiment / "config.json").write_text(json.dumps(model_config, indent=2), encoding="utf-8")

    tracked = ("total_loss", "semantic_loss", "offset_loss", "embedding_loss", "canonical_loss",
               "embedding_pull", "embedding_push")

    def run_epoch(loader, train: bool) -> dict[str, float]:
        model.train(train)
        totals: dict[str, float] = {}
        count = 0
        for batch in loader:
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(train):
                outputs = model(batch["model_input"])
                losses = criterion(outputs, batch)
                if train:
                    losses["total_loss"].backward()
                    optimizer.step()
            count += 1
            for key in tracked:
                totals[key] = totals.get(key, 0.0) + float(losses[key].detach().cpu())
        return {k: v / max(count, 1) for k, v in totals.items()}

    history = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        train_metrics = run_epoch(train_loader, train=True)
        val_metrics = run_epoch(val_loader, train=False)
        record = {"epoch": epoch, "minutes": round((time.perf_counter() - t0) / 60, 1),
                  "train": train_metrics, "val": val_metrics}
        history.append(record)
        _ckpt.save_checkpoint(experiment / "checkpoints" / f"epoch_{epoch:02d}.pt",
                              {"epoch": epoch, "model_state": model.state_dict(), "config": model_config})
        (experiment / "metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"[spike] ep{epoch} ({record['minutes']} min) "
              f"train: canon={train_metrics['canonical_loss']:.4f} sem={train_metrics['semantic_loss']:.4f} "
              f"| val: canon={val_metrics['canonical_loss']:.4f} sem={val_metrics['semantic_loss']:.4f} "
              f"push={val_metrics['embedding_push']:.3f}", flush=True)

    print(f"[spike] wrote {experiment}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
