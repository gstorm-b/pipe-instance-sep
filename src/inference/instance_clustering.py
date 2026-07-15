"""Instance clustering and point-set matching for voted centers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class VotedCenterClusteringConfig:
    object_probability_threshold: float = 0.5
    dbscan_eps_m: float = 0.006
    dbscan_min_samples: int = 8
    min_cluster_points: int = 32

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "VotedCenterClusteringConfig":
        config = value or {}
        return cls(
            object_probability_threshold=float(config.get("object_probability_threshold", cls.object_probability_threshold)),
            dbscan_eps_m=float(config.get("dbscan_eps_m", cls.dbscan_eps_m)),
            dbscan_min_samples=int(config.get("dbscan_min_samples", cls.dbscan_min_samples)),
            min_cluster_points=int(config.get("min_cluster_points", cls.min_cluster_points)),
        )


@dataclass(frozen=True)
class TwoStageClusteringConfig:
    """Stage-2 merge/split post-processing thresholds, all relative to diameter.

    PS6D shows that stage-1 DBSCAN over-/under-segments elongated parts; stage 2
    merges fragments of one object and splits clusters that span two objects.
    """

    enabled: bool = False
    merge_center_fraction: float = 0.5       # merge if voted-center centroids within this * diameter
    merge_contiguity_fraction: float = 0.25  # ...and nearest cross points within this * diameter
    split_separation_fraction: float = 0.7   # split if 2-means voted-center separation > this * diameter
    split_min_points: int = 32               # each split half must keep at least this many points
    max_check_points: int = 200              # subsample per cluster for the contiguity test

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "TwoStageClusteringConfig":
        config = value or {}
        return cls(
            enabled=bool(config.get("enabled", cls.enabled)),
            merge_center_fraction=float(config.get("merge_center_fraction", cls.merge_center_fraction)),
            merge_contiguity_fraction=float(config.get("merge_contiguity_fraction", cls.merge_contiguity_fraction)),
            split_separation_fraction=float(config.get("split_separation_fraction", cls.split_separation_fraction)),
            split_min_points=int(config.get("split_min_points", cls.split_min_points)),
            max_check_points=int(config.get("max_check_points", cls.max_check_points)),
        )


def _compact_labels(labels: np.ndarray) -> np.ndarray:
    out = np.zeros_like(labels)
    next_id = 1
    for old in sorted(int(v) for v in np.unique(labels) if int(v) > 0):
        out[labels == old] = next_id
        next_id += 1
    return out


def _subsample(points: np.ndarray, limit: int, rng: np.random.Generator) -> np.ndarray:
    if points.shape[0] <= limit:
        return points
    return points[rng.choice(points.shape[0], size=limit, replace=False)]


def _min_cross_distance(a: np.ndarray, b: np.ndarray) -> float:
    diff = a[:, None, :] - b[None, :, :]
    return float(np.sqrt(np.sum(diff * diff, axis=2)).min())


def _split_clusters(
    points_camera: np.ndarray,
    voted_centers: np.ndarray,
    labels: np.ndarray,
    diameter_m: float,
    config: TwoStageClusteringConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    try:
        from sklearn.cluster import KMeans
    except Exception:  # noqa: BLE001 - without sklearn, skip splitting
        return labels

    labels = labels.copy()
    separation_threshold = config.split_separation_fraction * max(diameter_m, 1e-8)
    next_id = int(labels.max()) + 1 if labels.size else 1
    for cluster_id in sorted(int(v) for v in np.unique(labels) if int(v) > 0):
        mask = labels == cluster_id
        centers = voted_centers[mask]
        if centers.shape[0] < 2 * config.split_min_points:
            continue
        km = KMeans(n_clusters=2, n_init=3, random_state=0).fit(centers)
        sub = km.labels_
        separation = float(np.linalg.norm(km.cluster_centers_[0] - km.cluster_centers_[1]))
        half_a = int(np.count_nonzero(sub == 0))
        half_b = int(np.count_nonzero(sub == 1))
        if separation > separation_threshold and min(half_a, half_b) >= config.split_min_points:
            idx = np.flatnonzero(mask)
            labels[idx[sub == 1]] = next_id
            next_id += 1
    return labels


def _merge_clusters(
    points_camera: np.ndarray,
    voted_centers: np.ndarray,
    labels: np.ndarray,
    diameter_m: float,
    config: TwoStageClusteringConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    labels = labels.copy()
    cluster_ids = sorted(int(v) for v in np.unique(labels) if int(v) > 0)
    if len(cluster_ids) < 2:
        return labels
    centroids = {cid: voted_centers[labels == cid].mean(axis=0) for cid in cluster_ids}
    cluster_points = {cid: _subsample(points_camera[labels == cid], config.max_check_points, rng) for cid in cluster_ids}

    parent = {cid: cid for cid in cluster_ids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    center_threshold = config.merge_center_fraction * max(diameter_m, 1e-8)
    contiguity_threshold = config.merge_contiguity_fraction * max(diameter_m, 1e-8)
    for i, ci in enumerate(cluster_ids):
        for cj in cluster_ids[i + 1 :]:
            if float(np.linalg.norm(centroids[ci] - centroids[cj])) > center_threshold:
                continue
            if _min_cross_distance(cluster_points[ci], cluster_points[cj]) <= contiguity_threshold:
                parent[find(ci)] = find(cj)
    for cid in cluster_ids:
        labels[labels == cid] = find(cid)
    return labels


def refine_instance_labels_two_stage(
    points_camera: np.ndarray,
    voted_centers: np.ndarray,
    instance_labels: np.ndarray,
    diameter_m: float,
    config: TwoStageClusteringConfig | dict[str, Any] | None,
) -> np.ndarray:
    """Apply stage-2 split-then-merge post-processing to stage-1 instance labels."""

    cfg = config if isinstance(config, TwoStageClusteringConfig) else TwoStageClusteringConfig.from_mapping(config)
    if not cfg.enabled:
        return np.asarray(instance_labels, dtype=np.int64)
    points = np.asarray(points_camera, dtype=np.float32)
    centers = np.asarray(voted_centers, dtype=np.float32)
    labels = np.asarray(instance_labels, dtype=np.int64).copy()
    rng = np.random.default_rng(0)
    if cfg.split_separation_fraction > 0:
        labels = _split_clusters(points, centers, labels, diameter_m, cfg, rng)
    if cfg.merge_center_fraction > 0:
        labels = _merge_clusters(points, centers, labels, diameter_m, cfg, rng)
    return _compact_labels(labels)


@dataclass(frozen=True)
class EmbeddingClusteringConfig:
    """Task 1.2: cluster foreground points in `[embedding, xyz * w_xyz]` space.

    `w_xyz = 0` clusters in pure embedding space. Units: embeddings are trained
    with `delta_var 0.5` / `delta_dist 1.5`, so same-instance points sit within
    ~0.5 of their mean and instance means >= ~3.0 apart; xyz is metres.
    """

    object_probability_threshold: float = 0.5
    w_xyz: float = 0.0
    algorithm: str = "hdbscan"            # hdbscan | dbscan (auto-falls back)
    hdbscan_min_cluster_size: int = 32
    hdbscan_min_samples: int | None = None
    dbscan_eps_e: float = 0.75            # eps in concat-space units (dbscan path)
    dbscan_min_samples: int = 8
    min_cluster_points: int = 32
    noise_assign_max_distance: float = 1.5  # cap for nearest-cluster assignment; <=0 = unlimited
    # Perf guard: fit the density clusterer on at most this many foreground
    # points, then assign the rest to the nearest cluster centroid. Measured on
    # the dev box (8-D): HDBSCAN ~360 ms @2500 pts but >1 s @4000; DBSCAN ~110 ms
    # @2500. The 300 ms budget makes the cap load-bearing, not cosmetic.
    max_fit_points: int = 2500
    seed: int = 7

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "EmbeddingClusteringConfig":
        config = value or {}
        min_samples = config.get("hdbscan_min_samples", cls.hdbscan_min_samples)
        return cls(
            object_probability_threshold=float(config.get("object_probability_threshold", cls.object_probability_threshold)),
            w_xyz=float(config.get("w_xyz", cls.w_xyz)),
            algorithm=str(config.get("algorithm", cls.algorithm)),
            hdbscan_min_cluster_size=int(config.get("hdbscan_min_cluster_size", cls.hdbscan_min_cluster_size)),
            hdbscan_min_samples=None if min_samples is None else int(min_samples),
            dbscan_eps_e=float(config.get("dbscan_eps_e", cls.dbscan_eps_e)),
            dbscan_min_samples=int(config.get("dbscan_min_samples", cls.dbscan_min_samples)),
            min_cluster_points=int(config.get("min_cluster_points", cls.min_cluster_points)),
            noise_assign_max_distance=float(config.get("noise_assign_max_distance", cls.noise_assign_max_distance)),
            max_fit_points=int(config.get("max_fit_points", cls.max_fit_points)),
            seed=int(config.get("seed", cls.seed)),
        )


@dataclass(frozen=True)
class FusionClusteringConfig:
    """Task 2.1: cluster in joint `[voted_center / s_c, embedding / s_e]` space.

    `center_scale_m` (s_c) is roughly the vote-cloud radius of one object in
    metres; `embedding_scale` (s_e) rescales the trained embedding units. The
    optional two-stage merge/split refiner (PS6D-style) stays behind a flag and
    needs `object_diameter_m` to be set.
    """

    object_probability_threshold: float = 0.5
    center_scale_m: float = 0.02
    embedding_scale: float = 1.0
    algorithm: str = "hdbscan"
    hdbscan_min_cluster_size: int = 32
    hdbscan_min_samples: int | None = None
    dbscan_eps_e: float = 0.75
    dbscan_min_samples: int = 8
    min_cluster_points: int = 32
    noise_assign_max_distance: float = 1.5
    max_fit_points: int = 2500                # see EmbeddingClusteringConfig note
    seed: int = 7
    two_stage: dict[str, Any] | None = None   # TwoStageClusteringConfig mapping; enabled flag inside
    object_diameter_m: float = 0.0

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "FusionClusteringConfig":
        config = value or {}
        min_samples = config.get("hdbscan_min_samples", cls.hdbscan_min_samples)
        two_stage = config.get("two_stage", cls.two_stage)
        return cls(
            object_probability_threshold=float(config.get("object_probability_threshold", cls.object_probability_threshold)),
            center_scale_m=float(config.get("center_scale_m", cls.center_scale_m)),
            embedding_scale=float(config.get("embedding_scale", cls.embedding_scale)),
            algorithm=str(config.get("algorithm", cls.algorithm)),
            hdbscan_min_cluster_size=int(config.get("hdbscan_min_cluster_size", cls.hdbscan_min_cluster_size)),
            hdbscan_min_samples=None if min_samples is None else int(min_samples),
            dbscan_eps_e=float(config.get("dbscan_eps_e", cls.dbscan_eps_e)),
            dbscan_min_samples=int(config.get("dbscan_min_samples", cls.dbscan_min_samples)),
            min_cluster_points=int(config.get("min_cluster_points", cls.min_cluster_points)),
            noise_assign_max_distance=float(config.get("noise_assign_max_distance", cls.noise_assign_max_distance)),
            max_fit_points=int(config.get("max_fit_points", cls.max_fit_points)),
            seed=int(config.get("seed", cls.seed)),
            two_stage=dict(two_stage) if isinstance(two_stage, dict) else two_stage,
            object_diameter_m=float(config.get("object_diameter_m", cls.object_diameter_m)),
        )


def _cluster_feature_space(
    features: np.ndarray,
    *,
    algorithm: str,
    hdbscan_min_cluster_size: int,
    hdbscan_min_samples: int | None,
    dbscan_eps: float,
    dbscan_min_samples: int,
) -> tuple[np.ndarray, str]:
    """Raw clustering (-1 = noise) in an arbitrary feature space."""

    if algorithm == "hdbscan":
        try:
            from sklearn.cluster import HDBSCAN

            model = HDBSCAN(
                min_cluster_size=int(hdbscan_min_cluster_size),
                min_samples=None if hdbscan_min_samples is None else int(hdbscan_min_samples),
            )
            return model.fit_predict(features).astype(np.int64), "hdbscan"
        except ImportError:
            pass  # fall through to DBSCAN
    return _dbscan(features, dbscan_eps, dbscan_min_samples), "dbscan"


def _cluster_foreground_features(
    features: np.ndarray,
    object_mask: np.ndarray,
    *,
    algorithm: str,
    hdbscan_min_cluster_size: int,
    hdbscan_min_samples: int | None,
    dbscan_eps: float,
    dbscan_min_samples: int,
    min_cluster_points: int,
    noise_assign_max_distance: float,
    max_fit_points: int,
    seed: int,
) -> dict[str, Any]:
    """Shared engine: fit on (subsampled) foreground, assign leftovers to the
    nearest accepted cluster centroid in feature space, compact ids by size."""

    n_points = features.shape[0]
    point_labels = np.zeros(n_points, dtype=np.int64)
    raw_labels = np.full(n_points, -1, dtype=np.int64)
    fg_idx = np.flatnonzero(object_mask)
    if fg_idx.size == 0:
        return {"instance_labels": point_labels, "raw_cluster_labels": raw_labels,
                "cluster_count": 0, "algorithm_effective": algorithm, "fit_point_count": 0}

    rng = np.random.default_rng(seed)
    if fg_idx.size > max_fit_points > 0:
        fit_local = np.sort(rng.choice(fg_idx.size, size=max_fit_points, replace=False))
    else:
        fit_local = np.arange(fg_idx.size)
    fit_idx = fg_idx[fit_local]
    fit_features = features[fit_idx]

    raw_fit, algorithm_effective = _cluster_feature_space(
        fit_features,
        algorithm=algorithm,
        hdbscan_min_cluster_size=hdbscan_min_cluster_size,
        hdbscan_min_samples=hdbscan_min_samples,
        dbscan_eps=dbscan_eps,
        dbscan_min_samples=dbscan_min_samples,
    )
    raw_labels[fit_idx] = raw_fit

    # Accept clusters whose *estimated full-foreground* size clears the filter.
    scale = fg_idx.size / max(fit_idx.size, 1)
    accepted: list[int] = []
    centroids: list[np.ndarray] = []
    for raw_id in sorted(int(v) for v in np.unique(raw_fit) if int(v) >= 0):
        member_mask = raw_fit == raw_id
        if int(member_mask.sum()) * scale < min_cluster_points:
            continue
        accepted.append(raw_id)
        centroids.append(fit_features[member_mask].mean(axis=0))
    if not accepted:
        return {"instance_labels": point_labels, "raw_cluster_labels": raw_labels,
                "cluster_count": 0, "algorithm_effective": algorithm_effective,
                "fit_point_count": int(fit_idx.size)}

    centroid_matrix = np.stack(centroids, axis=0)
    # Fit points in accepted clusters keep their density-based membership.
    raw_to_compact = {raw_id: pos for pos, raw_id in enumerate(accepted)}
    fit_assignment = np.full(fit_idx.size, -1, dtype=np.int64)
    for raw_id, pos in raw_to_compact.items():
        fit_assignment[raw_fit == raw_id] = pos

    # Everyone else in the foreground: nearest accepted centroid (capped).
    unassigned_local = np.setdiff1d(np.arange(fg_idx.size), fit_local[fit_assignment >= 0], assume_unique=False)
    assignment = np.full(fg_idx.size, -1, dtype=np.int64)
    assignment[fit_local] = fit_assignment
    if unassigned_local.size:
        candidate_features = features[fg_idx[unassigned_local]]
        distances = np.linalg.norm(
            candidate_features[:, None, :] - centroid_matrix[None, :, :], axis=2
        )
        nearest = distances.argmin(axis=1)
        nearest_distance = distances[np.arange(distances.shape[0]), nearest]
        take = np.ones(unassigned_local.size, dtype=np.bool_)
        if noise_assign_max_distance > 0:
            take = nearest_distance <= noise_assign_max_distance
        assignment[unassigned_local[take]] = nearest[take]

    # Compact ids ordered by final size (1 = largest).
    sizes = [(int(np.count_nonzero(assignment == pos)), pos) for pos in range(len(accepted))]
    order = [pos for _size, pos in sorted(sizes, reverse=True)]
    for compact_id, pos in enumerate(order, start=1):
        point_labels[fg_idx[assignment == pos]] = compact_id

    return {
        "instance_labels": point_labels,
        "raw_cluster_labels": raw_labels,
        "cluster_count": len(accepted),
        "algorithm_effective": algorithm_effective,
        "fit_point_count": int(fit_idx.size),
    }


def cluster_embeddings(
    points_camera: np.ndarray,
    object_probabilities: np.ndarray,
    embeddings: np.ndarray,
    config: EmbeddingClusteringConfig | dict[str, Any] | None = None,
) -> dict[str, np.ndarray | int | float | str]:
    """Cluster foreground points in `[embedding, xyz * w_xyz]` space (Task 1.2).

    Same output contract as `cluster_voted_centers`: per-point `instance_labels`
    with `0` for background/noise and compact positive ids for accepted clusters.
    """

    cfg = config if isinstance(config, EmbeddingClusteringConfig) else EmbeddingClusteringConfig.from_mapping(config)
    points = np.asarray(points_camera, dtype=np.float32)
    probabilities = np.asarray(object_probabilities, dtype=np.float32)
    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.shape[0] != points.shape[0]:
        raise ValueError(f"embeddings and points length mismatch: {emb.shape[0]} vs {points.shape[0]}")
    if probabilities.shape[0] != points.shape[0]:
        raise ValueError("object_probabilities length must match points")

    object_mask = probabilities >= cfg.object_probability_threshold
    features = emb if cfg.w_xyz == 0 else np.concatenate([emb, points * cfg.w_xyz], axis=1)
    result = _cluster_foreground_features(
        features,
        object_mask,
        algorithm=cfg.algorithm,
        hdbscan_min_cluster_size=cfg.hdbscan_min_cluster_size,
        hdbscan_min_samples=cfg.hdbscan_min_samples,
        dbscan_eps=cfg.dbscan_eps_e,
        dbscan_min_samples=cfg.dbscan_min_samples,
        min_cluster_points=cfg.min_cluster_points,
        noise_assign_max_distance=cfg.noise_assign_max_distance,
        max_fit_points=cfg.max_fit_points,
        seed=cfg.seed,
    )
    result["object_mask"] = object_mask
    result["w_xyz"] = cfg.w_xyz
    return result


def cluster_fused(
    points_camera: np.ndarray,
    object_probabilities: np.ndarray,
    offsets: np.ndarray,
    embeddings: np.ndarray,
    config: FusionClusteringConfig | dict[str, Any] | None = None,
) -> dict[str, np.ndarray | int | float | str]:
    """Cluster in joint `[voted_center / s_c, embedding / s_e]` space (Task 2.1).

    Optionally applies the two-stage merge/split refiner
    (`refine_instance_labels_two_stage`) when `two_stage.enabled` is set and
    `object_diameter_m` > 0. Output contract matches `cluster_voted_centers`.
    """

    cfg = config if isinstance(config, FusionClusteringConfig) else FusionClusteringConfig.from_mapping(config)
    points = np.asarray(points_camera, dtype=np.float32)
    probabilities = np.asarray(object_probabilities, dtype=np.float32)
    pred_offsets = np.asarray(offsets, dtype=np.float32)
    emb = np.asarray(embeddings, dtype=np.float32)
    if points.shape != pred_offsets.shape:
        raise ValueError(f"points and offsets shape mismatch: {points.shape} vs {pred_offsets.shape}")
    if emb.shape[0] != points.shape[0] or probabilities.shape[0] != points.shape[0]:
        raise ValueError("per-point arrays must share length")

    voted_centers = points + pred_offsets
    object_mask = probabilities >= cfg.object_probability_threshold
    center_scale = max(cfg.center_scale_m, 1e-8)
    features = np.concatenate([voted_centers / center_scale, emb / max(cfg.embedding_scale, 1e-8)], axis=1)
    result = _cluster_foreground_features(
        features,
        object_mask,
        algorithm=cfg.algorithm,
        hdbscan_min_cluster_size=cfg.hdbscan_min_cluster_size,
        hdbscan_min_samples=cfg.hdbscan_min_samples,
        dbscan_eps=cfg.dbscan_eps_e,
        dbscan_min_samples=cfg.dbscan_min_samples,
        min_cluster_points=cfg.min_cluster_points,
        noise_assign_max_distance=cfg.noise_assign_max_distance,
        max_fit_points=cfg.max_fit_points,
        seed=cfg.seed,
    )
    labels = np.asarray(result["instance_labels"], dtype=np.int64)
    two_stage_cfg = TwoStageClusteringConfig.from_mapping(cfg.two_stage) if cfg.two_stage else None
    if two_stage_cfg is not None and two_stage_cfg.enabled and cfg.object_diameter_m > 0:
        labels = refine_instance_labels_two_stage(
            points, voted_centers, labels, cfg.object_diameter_m, two_stage_cfg
        )
        result["instance_labels"] = labels
        result["cluster_count"] = int(len([v for v in np.unique(labels) if v > 0]))
    result["object_mask"] = object_mask
    result["voted_centers"] = voted_centers
    result["center_scale_m"] = cfg.center_scale_m
    result["embedding_scale"] = cfg.embedding_scale
    return result


@dataclass(frozen=True)
class CanonicalClusteringConfig:
    """Tier-3 spike decoder: instances by rigid-pose consensus over dense
    canonical correspondences (each point predicts its object-frame coords;
    a sequential RANSAC finds groups explained by one rigid transform)."""

    object_probability_threshold: float = 0.5
    object_diameter_m: float = 0.1391   # canonical inputs are diameter-normalized
    inlier_m: float = 0.008             # |T(canonical) - camera| residual gate
    min_inliers: int = 150
    ransac_iterations: int = 400
    refine_rounds: int = 2
    max_instances: int = 40
    score_subsample: int = 4000         # score hypotheses on a subset for speed
    seed: int = 7

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "CanonicalClusteringConfig":
        config = value or {}
        return cls(
            object_probability_threshold=float(config.get("object_probability_threshold", cls.object_probability_threshold)),
            object_diameter_m=float(config.get("object_diameter_m", cls.object_diameter_m)),
            inlier_m=float(config.get("inlier_m", cls.inlier_m)),
            min_inliers=int(config.get("min_inliers", cls.min_inliers)),
            ransac_iterations=int(config.get("ransac_iterations", cls.ransac_iterations)),
            refine_rounds=int(config.get("refine_rounds", cls.refine_rounds)),
            max_instances=int(config.get("max_instances", cls.max_instances)),
            score_subsample=int(config.get("score_subsample", cls.score_subsample)),
            seed=int(config.get("seed", cls.seed)),
        )


def _kabsch(source: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Rigid (R, t) minimizing ||R @ source + t - target||; None if degenerate."""

    source_center = source.mean(axis=0)
    target_center = target.mean(axis=0)
    src = source - source_center
    dst = target - target_center
    h = src.T @ dst
    try:
        u, s, vt = np.linalg.svd(h)
    except np.linalg.LinAlgError:
        return None
    # A 3-point sample always has rank <= 2 (planar) - that is fine for
    # Kabsch with the det correction. Reject only COLINEAR samples (rank 1).
    if s[1] < 1e-12:
        return None
    d = np.sign(np.linalg.det(vt.T @ u.T))
    correction = np.diag([1.0, 1.0, d])
    rotation = vt.T @ correction @ u.T
    translation = target_center - rotation @ source_center
    return rotation, translation


def cluster_canonical(
    points_camera: np.ndarray,
    object_probabilities: np.ndarray,
    canonical: np.ndarray,
    config: CanonicalClusteringConfig | dict[str, Any] | None = None,
) -> dict[str, np.ndarray | int | float | str]:
    """Sequential RANSAC pose-consensus decoding of canonical correspondences.

    Same output contract as `cluster_voted_centers`. Also returns the fitted
    per-instance poses (`instance_poses`: id -> 4x4 canonical->camera).
    """

    cfg = config if isinstance(config, CanonicalClusteringConfig) else CanonicalClusteringConfig.from_mapping(config)
    points = np.asarray(points_camera, dtype=np.float64)
    probabilities = np.asarray(object_probabilities, dtype=np.float32)
    canon = np.asarray(canonical, dtype=np.float64) * cfg.object_diameter_m
    if canon.shape != points.shape or probabilities.shape[0] != points.shape[0]:
        raise ValueError("points, canonical and probabilities must share length")

    rng = np.random.default_rng(cfg.seed)
    labels = np.zeros(points.shape[0], dtype=np.int64)
    object_mask = probabilities >= cfg.object_probability_threshold
    remaining = np.flatnonzero(object_mask)
    poses: dict[int, list[list[float]]] = {}
    next_id = 1

    while remaining.size >= cfg.min_inliers and next_id <= cfg.max_instances:
        if remaining.size > cfg.score_subsample:
            score_idx = rng.choice(remaining, size=cfg.score_subsample, replace=False)
        else:
            score_idx = remaining
        score_pts = points[score_idx]
        score_canon = canon[score_idx]

        best_count, best_rt = 0, None
        for _ in range(cfg.ransac_iterations):
            sample = rng.choice(remaining, size=3, replace=False)
            fit = _kabsch(canon[sample], points[sample])
            if fit is None:
                continue
            rotation, translation = fit
            residual = np.linalg.norm(score_canon @ rotation.T + translation - score_pts, axis=1)
            count = int((residual < cfg.inlier_m).sum())
            if count > best_count:
                best_count, best_rt = count, (rotation, translation)
                if best_count > 0.6 * score_idx.size:
                    break
        if best_rt is None:
            break
        # Estimated full-count from the scored subset.
        scale = remaining.size / score_idx.size
        if best_count * scale < cfg.min_inliers:
            break

        rotation, translation = best_rt
        inliers = remaining
        for _ in range(max(cfg.refine_rounds, 1)):
            residual = np.linalg.norm(canon[remaining] @ rotation.T + translation - points[remaining], axis=1)
            inliers = remaining[residual < cfg.inlier_m]
            if inliers.size < 3:
                break
            fit = _kabsch(canon[inliers], points[inliers])
            if fit is None:
                break
            rotation, translation = fit
        if inliers.size < cfg.min_inliers:
            break

        labels[inliers] = next_id
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = translation
        poses[next_id] = pose.tolist()
        remaining = np.setdiff1d(remaining, inliers, assume_unique=False)
        next_id += 1

    return {
        "instance_labels": labels,
        "object_mask": object_mask,
        "raw_cluster_labels": np.where(labels > 0, labels, -1),
        "cluster_count": next_id - 1,
        "instance_poses": poses,
        "object_diameter_m": cfg.object_diameter_m,
    }


@dataclass(frozen=True)
class InstanceMetricConfig:
    instance_iou_threshold: float = 0.5
    ignore_gt_instances_below_points: int = 32
    merge_split_overlap_threshold: float = 0.1

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "InstanceMetricConfig":
        config = value or {}
        return cls(
            instance_iou_threshold=float(config.get("instance_iou_threshold", cls.instance_iou_threshold)),
            ignore_gt_instances_below_points=int(config.get("ignore_gt_instances_below_points", cls.ignore_gt_instances_below_points)),
            merge_split_overlap_threshold=float(config.get("merge_split_overlap_threshold", cls.merge_split_overlap_threshold)),
        )


def cluster_voted_centers(
    points_camera: np.ndarray,
    object_probabilities: np.ndarray,
    offsets: np.ndarray,
    config: VotedCenterClusteringConfig | dict[str, Any] | None = None,
) -> dict[str, np.ndarray | int | float]:
    """Cluster object-point votes and return per-point instance labels.

    Predicted instance labels use `0` for background/noise and compact positive
    ids for accepted clusters.
    """

    cfg = config if isinstance(config, VotedCenterClusteringConfig) else VotedCenterClusteringConfig.from_mapping(config)
    points = np.asarray(points_camera, dtype=np.float32)
    probabilities = np.asarray(object_probabilities, dtype=np.float32)
    pred_offsets = np.asarray(offsets, dtype=np.float32)
    if points.shape != pred_offsets.shape:
        raise ValueError(f"points and offsets shape mismatch: {points.shape} vs {pred_offsets.shape}")
    if probabilities.shape[0] != points.shape[0]:
        raise ValueError("object_probabilities length must match points")

    voted_centers = points + pred_offsets
    object_mask = probabilities >= cfg.object_probability_threshold
    point_labels = np.zeros(points.shape[0], dtype=np.int64)
    if not np.any(object_mask):
        return {
            "instance_labels": point_labels,
            "voted_centers": voted_centers,
            "object_mask": object_mask,
            "raw_cluster_labels": np.full(points.shape[0], -1, dtype=np.int64),
            "cluster_count": 0,
            "dbscan_eps_m": cfg.dbscan_eps_m,
        }

    raw_object_labels = _dbscan(voted_centers[object_mask], cfg.dbscan_eps_m, cfg.dbscan_min_samples)
    raw_labels = np.full(points.shape[0], -1, dtype=np.int64)
    raw_labels[object_mask] = raw_object_labels

    next_cluster_id = 1
    for raw_label in sorted(int(label) for label in np.unique(raw_object_labels) if label >= 0):
        cluster_mask = object_mask & (raw_labels == raw_label)
        if int(np.count_nonzero(cluster_mask)) < cfg.min_cluster_points:
            continue
        point_labels[cluster_mask] = next_cluster_id
        next_cluster_id += 1

    return {
        "instance_labels": point_labels,
        "voted_centers": voted_centers,
        "object_mask": object_mask,
        "raw_cluster_labels": raw_labels,
        "cluster_count": next_cluster_id - 1,
        "dbscan_eps_m": cfg.dbscan_eps_m,
    }


def evaluate_instance_predictions(
    target_instance_labels: np.ndarray,
    predicted_instance_labels: np.ndarray,
    config: InstanceMetricConfig | dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate predicted instance labels with Hungarian point-set IoU matching."""

    cfg = config if isinstance(config, InstanceMetricConfig) else InstanceMetricConfig.from_mapping(config)
    target = np.asarray(target_instance_labels, dtype=np.int64).reshape(-1)
    pred = np.asarray(predicted_instance_labels, dtype=np.int64).reshape(-1)
    if target.shape != pred.shape:
        raise ValueError(f"target and prediction shape mismatch: {target.shape} vs {pred.shape}")

    all_gt_ids = [int(value) for value in np.unique(target) if int(value) > 0]
    gt_ids: list[int] = []
    ignored_gt_ids: list[int] = []
    for gt_id in all_gt_ids:
        count = int(np.count_nonzero(target == gt_id))
        if count < cfg.ignore_gt_instances_below_points:
            ignored_gt_ids.append(gt_id)
        else:
            gt_ids.append(gt_id)

    pred_ids = [int(value) for value in np.unique(pred) if int(value) > 0]
    iou_matrix = compute_instance_iou_matrix(target, pred, gt_ids, pred_ids)
    matches = hungarian_matches(iou_matrix, gt_ids, pred_ids, cfg.instance_iou_threshold)
    matched_gt = {match["gt_id"] for match in matches}
    matched_pred = {match["pred_id"] for match in matches}
    unmatched_gt = [gt_id for gt_id in gt_ids if gt_id not in matched_gt]
    unmatched_pred = [pred_id for pred_id in pred_ids if pred_id not in matched_pred]

    precision = len(matches) / max(len(pred_ids), 1)
    recall = len(matches) / max(len(gt_ids), 1)
    mean_iou = float(np.mean([match["iou"] for match in matches])) if matches else 0.0
    merge_count, split_count = merge_split_counts(iou_matrix, cfg.merge_split_overlap_threshold)
    return {
        "cluster_count_gt": len(gt_ids),
        "cluster_count_pred": len(pred_ids),
        "ignored_gt_instances": len(ignored_gt_ids),
        "small_gt_instances": len(ignored_gt_ids),
        "instance_precision": float(precision),
        "instance_recall": float(recall),
        "instance_mean_iou": mean_iou,
        "matched_instance_count": len(matches),
        "unmatched_gt_count": len(unmatched_gt),
        "unmatched_pred_count": len(unmatched_pred),
        "merge_count": int(merge_count),
        "split_count": int(split_count),
        "matches": matches,
        "unmatched_gt_ids": unmatched_gt,
        "unmatched_pred_ids": unmatched_pred,
        "ignored_gt_ids": ignored_gt_ids,
        "gt_ids": gt_ids,
        "pred_ids": pred_ids,
        "iou_matrix": iou_matrix.tolist(),
    }


def compute_instance_iou_matrix(
    target: np.ndarray,
    pred: np.ndarray,
    gt_ids: list[int],
    pred_ids: list[int],
) -> np.ndarray:
    iou_matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float32)
    if not gt_ids or not pred_ids:
        return iou_matrix
    gt_masks = [target == gt_id for gt_id in gt_ids]
    pred_masks = [pred == pred_id for pred_id in pred_ids]
    for row, gt_mask in enumerate(gt_masks):
        for col, pred_mask in enumerate(pred_masks):
            intersection = int(np.count_nonzero(gt_mask & pred_mask))
            union = int(np.count_nonzero(gt_mask | pred_mask))
            iou_matrix[row, col] = float(intersection / union) if union > 0 else 0.0
    return iou_matrix


def hungarian_matches(
    iou_matrix: np.ndarray,
    gt_ids: list[int],
    pred_ids: list[int],
    threshold: float,
) -> list[dict[str, float | int]]:
    if iou_matrix.size == 0:
        return []
    try:
        from scipy.optimize import linear_sum_assignment
    except Exception:  # noqa: BLE001 - scipy is optional for import-time use.
        return greedy_matches(iou_matrix, gt_ids, pred_ids, threshold)
    rows, cols = linear_sum_assignment(-iou_matrix)
    matches: list[dict[str, float | int]] = []
    for row, col in zip(rows, cols):
        iou = float(iou_matrix[row, col])
        if iou >= threshold:
            matches.append({"gt_id": int(gt_ids[row]), "pred_id": int(pred_ids[col]), "iou": iou})
    return matches


def greedy_matches(
    iou_matrix: np.ndarray,
    gt_ids: list[int],
    pred_ids: list[int],
    threshold: float,
) -> list[dict[str, float | int]]:
    candidates = [
        (float(iou_matrix[row, col]), row, col)
        for row in range(iou_matrix.shape[0])
        for col in range(iou_matrix.shape[1])
        if float(iou_matrix[row, col]) >= threshold
    ]
    used_rows: set[int] = set()
    used_cols: set[int] = set()
    matches: list[dict[str, float | int]] = []
    for iou, row, col in sorted(candidates, reverse=True):
        if row in used_rows or col in used_cols:
            continue
        used_rows.add(row)
        used_cols.add(col)
        matches.append({"gt_id": int(gt_ids[row]), "pred_id": int(pred_ids[col]), "iou": iou})
    return matches


def merge_split_counts(iou_matrix: np.ndarray, overlap_threshold: float) -> tuple[int, int]:
    if iou_matrix.size == 0:
        return 0, 0
    overlaps = iou_matrix >= overlap_threshold
    split_count = int(np.count_nonzero(overlaps.sum(axis=1) > 1))
    merge_count = int(np.count_nonzero(overlaps.sum(axis=0) > 1))
    return merge_count, split_count


def _dbscan(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    try:
        from sklearn.cluster import DBSCAN

        return DBSCAN(eps=eps, min_samples=min_samples, n_jobs=1).fit_predict(points).astype(np.int64)
    except Exception:  # noqa: BLE001 - fallback keeps preview usable without sklearn.
        return _dbscan_with_kdtree(points, eps, min_samples)


def _dbscan_with_kdtree(points: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    from scipy.spatial import cKDTree

    tree = cKDTree(points)
    labels = np.full(points.shape[0], -1, dtype=np.int64)
    visited = np.zeros(points.shape[0], dtype=np.bool_)
    cluster_id = 0
    for point_index in range(points.shape[0]):
        if visited[point_index]:
            continue
        visited[point_index] = True
        neighbors = tree.query_ball_point(points[point_index], eps)
        if len(neighbors) < min_samples:
            continue
        labels[point_index] = cluster_id
        seeds = list(neighbors)
        cursor = 0
        while cursor < len(seeds):
            neighbor_index = int(seeds[cursor])
            cursor += 1
            if not visited[neighbor_index]:
                visited[neighbor_index] = True
                neighbor_neighbors = tree.query_ball_point(points[neighbor_index], eps)
                if len(neighbor_neighbors) >= min_samples:
                    seeds.extend(int(value) for value in neighbor_neighbors if int(value) not in seeds)
            if labels[neighbor_index] < 0:
                labels[neighbor_index] = cluster_id
        cluster_id += 1
    return labels
