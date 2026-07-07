"""Tasks 1.2 / 2.1: embedding-space and fused vote+embedding clustering.

The plan-mandated scenario: two touching cylinders whose centroid votes overlap
(the voting failure mode) but whose embeddings separate. Runs under pytest.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.instance_clustering import (  # noqa: E402
    EmbeddingClusteringConfig,
    FusionClusteringConfig,
    cluster_embeddings,
    cluster_fused,
    evaluate_instance_predictions,
)


def touching_cylinders(
    n_per: int = 600,
    n_floor: int = 300,
    *,
    embedding_separation: float = 4.0,
    vote_noise: float = 0.015,
    seed: int = 0,
):
    """Two parallel cylinders lying side by side, flanks touching.

    Radius 10 mm, length 140 mm, axis along x, centers 20 mm apart in y (touching)
    - closer than the +/-15 mm vote noise, so centroid votes overlap (the real
    failure); embeddings are compact per instance and `embedding_separation` apart.
    """

    rng = np.random.default_rng(seed)
    radius, length, gap_y = 0.010, 0.140, 0.020

    def cylinder(center_y: float, n: int) -> np.ndarray:
        theta = rng.uniform(0, 2 * np.pi, n)
        x = rng.uniform(-length / 2, length / 2, n)
        return np.stack([x, center_y + radius * np.sin(theta), 0.5 + radius * np.cos(theta)], axis=1)

    pts_a = cylinder(-gap_y / 2, n_per)
    pts_b = cylinder(+gap_y / 2, n_per)
    floor = np.stack(
        [rng.uniform(-0.15, 0.15, n_floor), rng.uniform(-0.15, 0.15, n_floor), np.full(n_floor, 0.52)],
        axis=1,
    )
    points = np.concatenate([pts_a, pts_b, floor]).astype(np.float32)

    gt = np.concatenate([np.full(n_per, 1), np.full(n_per, 2), np.zeros(n_floor)]).astype(np.int64)
    probs = np.concatenate([np.ones(2 * n_per), np.zeros(n_floor)]).astype(np.float32)

    # Votes: true centroid + correlated-ripple-scale noise -> the two vote
    # clouds overlap (centres 20 mm apart, noise 15 mm).
    centroids = {1: pts_a.mean(axis=0), 2: pts_b.mean(axis=0)}
    votes = np.zeros_like(points)
    for inst in (1, 2):
        mask = gt == inst
        votes[mask] = centroids[inst] + rng.normal(0, vote_noise, (int(mask.sum()), 3))
    offsets = (votes - points).astype(np.float32)

    embeddings = rng.normal(0, 0.15, (points.shape[0], 8)).astype(np.float32)
    embeddings[gt == 1, 0] += embedding_separation / 2
    embeddings[gt == 2, 0] -= embedding_separation / 2
    return points, probs, offsets, embeddings, gt


def test_embeddings_split_touching_cylinders_where_votes_merge():
    points, probs, offsets, embeddings, gt = touching_cylinders()

    from src.inference.instance_clustering import VotedCenterClusteringConfig, cluster_voted_centers

    voting = cluster_voted_centers(
        points, probs, offsets,
        VotedCenterClusteringConfig(dbscan_eps_m=0.006, dbscan_min_samples=8, min_cluster_points=32),
    )
    voting_metrics = evaluate_instance_predictions(gt, np.asarray(voting["instance_labels"]))

    emb = cluster_embeddings(points, probs, embeddings, EmbeddingClusteringConfig(w_xyz=0.0))
    emb_metrics = evaluate_instance_predictions(gt, np.asarray(emb["instance_labels"]))

    # Votes merge the pair (or shatter it) - embedding clustering must find
    # exactly the two instances with high IoU.
    assert emb["cluster_count"] == 2
    assert emb_metrics["instance_recall"] == 1.0
    assert emb_metrics["instance_mean_iou"] > 0.95
    assert emb_metrics["instance_mean_iou"] > voting_metrics["instance_mean_iou"]


def test_embedding_contract_matches_voting_contract():
    points, probs, _offsets, embeddings, _gt = touching_cylinders(n_per=200, n_floor=100)
    result = cluster_embeddings(points, probs, embeddings, EmbeddingClusteringConfig())
    labels = np.asarray(result["instance_labels"])
    assert labels.shape == (points.shape[0],)
    assert labels.dtype == np.int64
    assert set(result) >= {"instance_labels", "object_mask", "raw_cluster_labels", "cluster_count"}
    assert int(labels.min()) >= 0
    # Background points stay 0.
    assert not labels[np.asarray(result["object_mask"]) == False].any()  # noqa: E712
    # Compact ids 1..K.
    positive = sorted(int(v) for v in np.unique(labels) if v > 0)
    assert positive == list(range(1, result["cluster_count"] + 1))


def test_noise_points_assigned_to_nearest_cluster():
    points, probs, _offsets, embeddings, gt = touching_cylinders(n_per=300, n_floor=0)
    # Take 40 points of cylinder A and scatter their embeddings slightly wider
    # (still nearest to A's mean) - they must come back via nearest-cluster
    # assignment instead of being dropped as noise.
    rng = np.random.default_rng(1)
    stray = np.flatnonzero(gt == 1)[:40]
    embeddings[stray] += rng.normal(0, 0.45, (40, 8)).astype(np.float32)
    result = cluster_embeddings(points, probs, embeddings, EmbeddingClusteringConfig(w_xyz=0.0))
    labels = np.asarray(result["instance_labels"])
    majority_a = np.bincount(labels[gt == 1]).argmax()
    assert majority_a > 0
    assert (labels[stray] == majority_a).mean() > 0.9


def test_dbscan_fallback_algorithm():
    points, probs, _offsets, embeddings, _gt = touching_cylinders(n_per=300, n_floor=100)
    result = cluster_embeddings(
        points, probs, embeddings,
        EmbeddingClusteringConfig(algorithm="dbscan", dbscan_eps_e=0.6),
    )
    assert result["algorithm_effective"] == "dbscan"
    assert result["cluster_count"] == 2


def test_w_xyz_adds_spatial_separation():
    """Identical embeddings, objects far apart in xyz: only w_xyz>0 splits them."""

    rng = np.random.default_rng(2)
    pts_a = rng.normal([0.0, 0.0, 0.5], 0.01, (300, 3))
    pts_b = rng.normal([0.4, 0.0, 0.5], 0.01, (300, 3))
    points = np.concatenate([pts_a, pts_b]).astype(np.float32)
    probs = np.ones(600, dtype=np.float32)
    embeddings = rng.normal(0, 0.1, (600, 8)).astype(np.float32)  # no identity signal

    pure = cluster_embeddings(points, probs, embeddings, EmbeddingClusteringConfig(w_xyz=0.0))
    spatial = cluster_embeddings(
        points, probs, embeddings,
        EmbeddingClusteringConfig(w_xyz=10.0, noise_assign_max_distance=0.0),
    )
    # Identity-free embeddings cannot split the pair (HDBSCAN may return one
    # blob or all-noise); adding the xyz term must.
    assert pure["cluster_count"] <= 1
    assert spatial["cluster_count"] == 2


def test_fusion_uses_both_signals():
    # Case 1: embeddings collapsed, votes informative -> fusion still splits.
    points, probs, offsets, _emb, gt = touching_cylinders(vote_noise=0.002, seed=3)
    collapsed = np.zeros((points.shape[0], 8), dtype=np.float32)
    by_votes = cluster_fused(
        points, probs, offsets, collapsed,
        FusionClusteringConfig(center_scale_m=0.005, embedding_scale=1.0),
    )
    metrics_votes = evaluate_instance_predictions(gt, np.asarray(by_votes["instance_labels"]))
    assert metrics_votes["instance_recall"] == 1.0

    # Case 2: votes overlapping (the real failure), embeddings informative.
    points, probs, offsets, embeddings, gt = touching_cylinders(vote_noise=0.015, seed=4)
    by_emb = cluster_fused(
        points, probs, offsets, embeddings,
        FusionClusteringConfig(center_scale_m=0.02, embedding_scale=1.0),
    )
    metrics_emb = evaluate_instance_predictions(gt, np.asarray(by_emb["instance_labels"]))
    assert metrics_emb["instance_recall"] == 1.0
    assert metrics_emb["instance_mean_iou"] > 0.9


def test_fusion_two_stage_flag_roundtrip():
    points, probs, offsets, embeddings, _gt = touching_cylinders(n_per=200, n_floor=50, seed=5)
    result = cluster_fused(
        points, probs, offsets, embeddings,
        FusionClusteringConfig(
            two_stage={"enabled": True, "merge_center_fraction": 0.4, "split_separation_fraction": 0.0},
            object_diameter_m=0.14,
        ),
    )
    labels = np.asarray(result["instance_labels"])
    assert labels.shape[0] == points.shape[0]
    assert result["cluster_count"] >= 1


def test_clustering_runtime_at_16k_points():
    """Perf smoke guard; the hard 300 ms budget is measured by run_gates.py."""

    rng = np.random.default_rng(6)
    n = 16384
    points = rng.uniform(-0.2, 0.2, (n, 3)).astype(np.float32)
    probs = (rng.uniform(0, 1, n) < 0.25).astype(np.float32)  # ~4k foreground
    # Trained-head regime: ~12 instances with delta-margin separation.
    means = rng.normal(0, 2.0, (12, 8))
    embeddings = (means[rng.integers(0, 12, n)] + rng.normal(0, 0.25, (n, 8))).astype(np.float32)
    config = EmbeddingClusteringConfig()
    cluster_embeddings(points, probs, embeddings, config)  # warm-up
    t0 = time.perf_counter()
    cluster_embeddings(points, probs, embeddings, config)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 600, f"clustering took {elapsed_ms:.0f} ms at 16k points"
