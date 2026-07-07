"""Scaffold tests: the copied model, embedding loss, and clustering all work.

CPU-only and parent-repo-independent, so they run anywhere the environment is
installed (the parent-dependent path is covered by scripts/smoke_forward.py).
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

from src.models.pointnet2_instance_seg import PointNet2InstanceSeg  # noqa: E402
from src.training.instance_losses import build_pointnet2_instance_loss_from_config  # noqa: E402


def _tiny_model() -> PointNet2InstanceSeg:
    return PointNet2InstanceSeg(
        num_classes=2,
        input_channels=6,
        sa_npoints=(64, 16, 4),
        sa_nsamples=(8, 8, 8),
        dropout=0.0,
        embedding_dim=8,
        ops_backend="pure_torch",
    )


def test_model_outputs_three_heads_cpu():
    model = _tiny_model().eval()
    points = torch.randn(1, 256, 6)
    with torch.no_grad():
        outputs = model(points)
    assert outputs["semantic_logits"].shape == (1, 256, 2)
    assert outputs["offsets"].shape == (1, 256, 3)
    assert outputs["embeddings"].shape == (1, 256, 8)


def _two_instance_batch(n: int = 256):
    generator = torch.Generator().manual_seed(0)
    points = torch.randn(1, n, 3, generator=generator) * 0.05
    labels = torch.zeros(1, n, dtype=torch.long)
    labels[0, : n // 3] = 1
    labels[0, n // 3 : 2 * n // 3] = 2
    valid = labels > 0
    return {
        "semantic_labels": (labels > 0).long(),
        "instance_labels": labels,
        "centroid_offsets": torch.zeros(1, n, 3),
        "valid_instance_mask": valid,
        "object_mask": valid,
        "centroid_distance_weights": torch.ones(1, n),
    }


def test_embedding_loss_is_active_and_differentiable():
    """The dormant head must train: pull/push produce nonzero grads when enabled."""

    model = _tiny_model().train()
    batch = _two_instance_batch()
    points = torch.randn(1, 256, 6)
    outputs = model(points)
    criterion = build_pointnet2_instance_loss_from_config(
        {"loss": {"embedding_weight": 0.5, "delta_var": 0.5, "delta_dist": 1.5}}
    )
    report = criterion(outputs, batch)
    assert float(report["embedding_loss"]) >= 0.0
    report["total_loss"].backward()
    embedding_grads = [p.grad for p in model.embedding_head.parameters() if p.grad is not None]
    assert embedding_grads and any(float(g.abs().sum()) > 0 for g in embedding_grads)


def test_embedding_loss_separates_synthetic_clusters():
    """Well-separated embeddings score near-zero loss; collapsed embeddings score higher."""

    batch = _two_instance_batch()
    n = 256
    collapsed = torch.zeros(1, n, 8)
    separated = torch.zeros(1, n, 8)
    separated[0, : n // 3, 0] = 4.0
    separated[0, n // 3 : 2 * n // 3, 1] = 4.0

    criterion = build_pointnet2_instance_loss_from_config(
        {"loss": {"embedding_weight": 1.0, "delta_var": 0.5, "delta_dist": 1.5}}
    )

    def embedding_only(embeddings):
        outputs = {
            "semantic_logits": torch.zeros(1, n, 2),
            "offsets": torch.zeros(1, n, 3),
            "embeddings": embeddings,
        }
        return float(criterion(outputs, batch)["embedding_loss"])

    # Separated: pull and push are both zero; only the small L2 regularizer on
    # the cluster means remains (0.001 * ||mean|| ~ 4e-3).
    assert embedding_only(separated) < 0.01
    assert embedding_only(collapsed) > 0.5


def test_voting_clustering_contract():
    """cluster_voted_centers keeps its output contract (the stage we will replace)."""

    from src.inference.instance_clustering import VotedCenterClusteringConfig, cluster_voted_centers

    rng = np.random.default_rng(3)
    center_a, center_b = np.array([0.0, 0.0, 0.5]), np.array([0.1, 0.0, 0.5])
    points = np.concatenate([
        center_a + rng.normal(0, 0.01, (200, 3)),
        center_b + rng.normal(0, 0.01, (200, 3)),
    ]).astype(np.float32)
    offsets = np.concatenate([
        center_a - points[:200],
        center_b - points[200:],
    ]).astype(np.float32)
    probabilities = np.ones(400, dtype=np.float32)

    result = cluster_voted_centers(
        points, probabilities, offsets,
        VotedCenterClusteringConfig(dbscan_eps_m=0.02, dbscan_min_samples=8, min_cluster_points=32),
    )
    labels = np.asarray(result["instance_labels"])
    assert result["cluster_count"] == 2
    assert set(np.unique(labels[:200])) != set(np.unique(labels[200:]))
