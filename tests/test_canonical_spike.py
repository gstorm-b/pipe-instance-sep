"""Tier-3 spike units: canonical head, canonical loss, pose-consensus decoder.

The decoder test is the paradigm check in miniature: two touching objects
whose canonical coordinates are perfect must be separated by rigid-pose
consensus even though every per-point distance signal overlaps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

torch = pytest.importorskip("torch")

from src.inference.instance_clustering import (  # noqa: E402
    CanonicalClusteringConfig,
    cluster_canonical,
    evaluate_instance_predictions,
)
from src.models.pointnet2_instance_seg import PointNet2InstanceSeg  # noqa: E402
from src.training.instance_losses import build_pointnet2_instance_loss_from_config  # noqa: E402

DIAMETER = 0.1391


def _bent_pipe_canonical(n: int, rng: np.random.Generator) -> np.ndarray:
    """Points on a bent-tube surface in the canonical frame (metres)."""

    t = rng.uniform(-1.0, 1.0, n)
    theta = rng.uniform(0, 2 * np.pi, n)
    radius = 0.010
    spine = np.stack([0.06 * t, 0.02 * t**2, np.zeros(n)], axis=1)  # gentle bend
    ring = np.stack([np.zeros(n), radius * np.cos(theta), radius * np.sin(theta)], axis=1)
    return spine + ring


def _rigid(points: np.ndarray, rng: np.random.Generator, translation: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    angle = rng.uniform(0, 2 * np.pi)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    rotation = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)
    return points @ rotation.T + translation, rotation


def test_model_canonical_head_optional():
    base = PointNet2InstanceSeg(sa_npoints=(64, 16, 4), sa_nsamples=(8, 8, 8), dropout=0.0)
    with_head = PointNet2InstanceSeg(sa_npoints=(64, 16, 4), sa_nsamples=(8, 8, 8), dropout=0.0,
                                     with_canonical_head=True)
    points = torch.randn(1, 128, 6)
    with torch.no_grad():
        assert "canonical" not in base(points)
        out = with_head(points)
    assert out["canonical"].shape == (1, 128, 3)
    # Backward compat: old checkpoints load into the extended model.
    missing, unexpected = with_head.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected
    assert all("canonical_head" in name for name in missing)


def test_canonical_loss_masked_and_differentiable():
    model = PointNet2InstanceSeg(sa_npoints=(64, 16, 4), sa_nsamples=(8, 8, 8), dropout=0.0,
                                 with_canonical_head=True).train()
    n = 128
    points = torch.randn(1, n, 6)
    outputs = model(points)
    valid = torch.zeros(1, n, dtype=torch.bool)
    valid[0, : n // 2] = True
    batch = {
        "semantic_labels": torch.zeros(1, n, dtype=torch.long),
        "instance_labels": torch.zeros(1, n, dtype=torch.long),
        "centroid_offsets": torch.zeros(1, n, 3),
        "valid_instance_mask": torch.zeros(1, n, dtype=torch.bool),
        "centroid_distance_weights": torch.ones(1, n),
        "canonical_targets": torch.randn(1, n, 3),
        "canonical_valid": valid,
    }
    criterion = build_pointnet2_instance_loss_from_config(
        {"loss": {"canonical_weight": 2.0, "embedding_weight": 0.0}}
    )
    report = criterion(outputs, batch)
    assert float(report["canonical_loss"]) > 0.0
    report["total_loss"].backward()
    grads = [p.grad for p in model.canonical_head.parameters() if p.grad is not None]
    assert grads and any(float(g.abs().sum()) > 0 for g in grads)
    # No targets -> zero loss, no crash.
    batch.pop("canonical_targets"), batch.pop("canonical_valid")
    report2 = criterion(model(points), batch)
    assert float(report2["canonical_loss"]) == 0.0


def test_pose_consensus_separates_touching_objects():
    """Perfect correspondences + touching objects: consensus must split them."""

    rng = np.random.default_rng(0)
    n = 900
    canon_a = _bent_pipe_canonical(n, rng)
    canon_b = _bent_pipe_canonical(n, rng)
    cam_a, _ = _rigid(canon_a, rng, np.array([0.00, 0.000, 0.50]))
    cam_b, _ = _rigid(canon_b, rng, np.array([0.02, 0.005, 0.50]))  # touching distance
    points = np.concatenate([cam_a, cam_b]).astype(np.float32)
    canonical = np.concatenate([canon_a, canon_b]).astype(np.float32) / DIAMETER
    canonical += rng.normal(0, 0.001 / DIAMETER, canonical.shape).astype(np.float32)  # 1 mm pred noise
    probs = np.ones(2 * n, dtype=np.float32)
    gt = np.concatenate([np.full(n, 1), np.full(n, 2)]).astype(np.int64)

    result = cluster_canonical(
        points, probs, canonical,
        CanonicalClusteringConfig(object_diameter_m=DIAMETER, min_inliers=200, inlier_m=0.006),
    )
    metrics = evaluate_instance_predictions(gt, np.asarray(result["instance_labels"]))
    assert result["cluster_count"] == 2
    assert metrics["instance_recall"] == 1.0
    assert metrics["instance_mean_iou"] > 0.95
    assert set(result["instance_poses"]) == {1, 2}


def test_pose_consensus_rejects_garbage_correspondences():
    """Random canonical predictions must not fabricate instances."""

    rng = np.random.default_rng(1)
    n = 2000
    points = rng.uniform(-0.1, 0.1, (n, 3)).astype(np.float32)
    canonical = rng.uniform(-0.6, 0.6, (n, 3)).astype(np.float32)
    probs = np.ones(n, dtype=np.float32)
    result = cluster_canonical(
        points, probs, canonical,
        CanonicalClusteringConfig(object_diameter_m=DIAMETER, min_inliers=200, inlier_m=0.006),
    )
    assert result["cluster_count"] == 0
    assert not np.asarray(result["instance_labels"]).any()
