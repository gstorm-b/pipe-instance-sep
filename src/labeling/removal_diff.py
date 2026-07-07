"""Removal-diff labeling: exact real-pile instance masks without annotation.

Task 3.1. Protocol: capture the pile, remove ONE part (topmost), capture
again, repeat until the bin is empty. With a fixed rig every consecutive
depth pair differs exactly where the removed part was: the surface behind it
is farther away (or drops out). That per-pair mask is the removed part's
instance mask in its "before" frame; propagating masks back through earlier
frames (a pixel still shows the same surface iff its depth is unchanged)
yields full per-frame instance labels.

Pure numpy + scipy.ndimage; no parent-repo dependencies, so the core is
unit-testable anywhere. Frame i convention: index 0 = fullest pile, each
following frame has exactly one part fewer, the last frame is the empty bin.
Depths are (H, W) float32 metres, 0 = invalid pixel (SGM dropout).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RemovalDiffConfig:
    # A pixel belongs to the removed part when the revealed surface is at
    # least this much farther. Pipes are ~20 mm thick, stereo ripple ~1-2 mm.
    diff_threshold_m: float = 0.004
    # Hysteresis: where a part tapers to the floor (contact lines) the diff
    # falls below the threshold; keep sub-threshold pixels that exceed
    # threshold * this fraction AND connect to a confident core component.
    # (A median filter on the diff was tried and rejected: it erodes ~1 px of
    # silhouette perimeter, which costs thin pipes more than the taper gains.)
    hysteresis_low_fraction: float = 0.5
    # Close single-pixel ripple holes inside the solid part mask (0 = off).
    closing_px: int = 1
    # A pixel in an earlier frame still shows the same surface when its depth
    # matches the removal frame within this tolerance (mask back-propagation).
    consistency_tol_m: float = 0.004
    # Spurious diff blobs (ripple, neighbour jiggle) below this size are
    # dropped; a bending pipe covers thousands of full-res pixels.
    min_component_px: int = 200
    # Pile-interior parts show through gaps as one anchor component plus
    # small satellite slivers cut off by occluding neighbours. Satellites of
    # at least `satellite_rescue_px` are kept when within 10 px of an anchor,
    # or up to `satellite_max_gap_px` away when the straight path to the
    # anchor crosses a surface closer than the satellite (an occluder - the
    # physical reason the fragment exists). 0 for either disables the rescue.
    satellite_rescue_px: int = 50
    satellite_max_gap_px: int = 40
    # Removing a part often turns its own footprint into dropout (revealed
    # surface is shadowed/dark). Count before-valid -> after-invalid pixels
    # that touch the depth-diff core as part of the mask.
    include_dropout_reveal: bool = True
    dropout_dilate_px: int = 2
    # Fixed-rig alignment guard: warn when the static region moved more than
    # this (p95 of |after - before| outside the removal mask).
    residual_warn_m: float = 0.002
    # Fraction of static pixels allowed above consistency_tol before warning
    # (captures rig bumps that a p95 on ripple might miss).
    static_outlier_warn_fraction: float = 0.05

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> "RemovalDiffConfig":
        config = value or {}
        known = {f: config.get(f, getattr(cls, f)) for f in (
            "diff_threshold_m", "hysteresis_low_fraction", "closing_px",
            "consistency_tol_m", "min_component_px",
            "satellite_rescue_px", "satellite_max_gap_px",
            "include_dropout_reveal", "dropout_dilate_px", "residual_warn_m",
            "static_outlier_warn_fraction",
        )}
        return cls(
            diff_threshold_m=float(known["diff_threshold_m"]),
            hysteresis_low_fraction=float(known["hysteresis_low_fraction"]),
            closing_px=int(known["closing_px"]),
            consistency_tol_m=float(known["consistency_tol_m"]),
            min_component_px=int(known["min_component_px"]),
            satellite_rescue_px=int(known["satellite_rescue_px"]),
            satellite_max_gap_px=int(known["satellite_max_gap_px"]),
            include_dropout_reveal=bool(known["include_dropout_reveal"]),
            dropout_dilate_px=int(known["dropout_dilate_px"]),
            residual_warn_m=float(known["residual_warn_m"]),
            static_outlier_warn_fraction=float(known["static_outlier_warn_fraction"]),
        )


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    from scipy import ndimage

    structure = np.ones((3, 3), dtype=np.int8)  # 8-connectivity
    labels, count = ndimage.label(mask, structure=structure)
    return labels, int(count)


def _binary_dilate(mask: np.ndarray, iterations: int) -> np.ndarray:
    if iterations <= 0:
        return mask
    from scipy import ndimage

    return ndimage.binary_dilation(mask, iterations=iterations)


def pair_removal_mask(
    depth_before: np.ndarray,
    depth_after: np.ndarray,
    config: RemovalDiffConfig | dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Mask of the part removed between two consecutive captures.

    Returns (mask, info). `mask` is (H, W) bool in the BEFORE frame. `info`
    carries the alignment residual of the static region and per-component
    bookkeeping; `info["warnings"]` is non-empty when the rig alignment or
    the mask structure looks suspicious (bumped rig, disturbed neighbours).
    """

    cfg = config if isinstance(config, RemovalDiffConfig) else RemovalDiffConfig.from_mapping(config)
    before = np.asarray(depth_before, dtype=np.float32)
    after = np.asarray(depth_after, dtype=np.float32)
    if before.shape != after.shape or before.ndim != 2:
        raise ValueError(f"depth shapes must match and be 2D: {before.shape} vs {after.shape}")

    valid_before = before > 0
    valid_after = after > 0
    both = valid_before & valid_after

    # Core: the revealed surface is farther than the removed part's surface.
    # Hysteresis keeps contact-line pixels (part tapering to the floor) that
    # clear the low threshold and connect to a confident strong component.
    diff = np.where(both, after - before, 0.0)
    strong = both & (diff > cfg.diff_threshold_m)
    if 0 < cfg.hysteresis_low_fraction < 1:
        weak = both & (diff > cfg.diff_threshold_m * cfg.hysteresis_low_fraction)
        weak_components, weak_count = _connected_components(weak)
        core = np.zeros_like(strong)
        if weak_count:
            strong_ids = np.unique(weak_components[strong])
            strong_ids = strong_ids[strong_ids > 0]
            core = np.isin(weak_components, strong_ids)
    else:
        core = strong

    # Dropout reveal: the part's footprint went invalid after removal.
    mask = core.copy()
    if cfg.include_dropout_reveal:
        dropout = valid_before & ~valid_after
        near_core = _binary_dilate(core, cfg.dropout_dilate_px)
        mask |= dropout & near_core

    # Close single-pixel ripple holes inside the solid part.
    if cfg.closing_px > 0:
        from scipy import ndimage

        mask = ndimage.binary_closing(mask, iterations=cfg.closing_px)

    # Keep components large enough to be a part (drops ripple speckle and
    # small neighbour-jiggle blobs), then rescue satellite slivers: fragments
    # of the same part cut off by occluding neighbours, near an anchor.
    components, count = _connected_components(mask)
    component_sizes = np.bincount(components.ravel(), minlength=count + 1)
    sizes: list[int] = []
    kept = np.zeros_like(mask)
    satellite_candidates: list[int] = []
    for component_id in range(1, count + 1):
        size = int(component_sizes[component_id])
        if size >= cfg.min_component_px:
            kept |= components == component_id
            sizes.append(size)
        elif size >= cfg.satellite_rescue_px:
            satellite_candidates.append(component_id)
    n_satellites = 0
    if sizes and satellite_candidates and cfg.satellite_max_gap_px > 0:
        from scipy.spatial import cKDTree

        anchor_pixels = np.argwhere(kept)
        anchor_tree = cKDTree(anchor_pixels)
        for component_id in satellite_candidates:
            component = components == component_id
            component_pixels = np.argwhere(component)
            distances, nearest_idx = anchor_tree.query(component_pixels, k=1)
            closest = int(np.argmin(distances))
            gap = float(distances[closest])
            if gap > cfg.satellite_max_gap_px:
                continue
            rescue = gap <= 10.0
            if not rescue:
                # Occluder test: sample the straight path to the anchor; the
                # before-frame surface there must be closer than the satellite
                # (something physically cuts the part in two).
                start = component_pixels[closest].astype(np.float64)
                end = anchor_pixels[int(nearest_idx[closest])].astype(np.float64)
                ts = np.linspace(0.2, 0.8, 5)
                path = np.round(start[None, :] * (1 - ts)[:, None] + end[None, :] * ts[:, None]).astype(int)
                path_depths = before[path[:, 0], path[:, 1]]
                path_depths = path_depths[path_depths > 0]
                satellite_valid = component & valid_before
                satellite_depth = float(np.median(before[satellite_valid])) if satellite_valid.any() else 0.0
                rescue = (
                    path_depths.size > 0
                    and satellite_depth > 0
                    and float(np.median(path_depths)) < satellite_depth - cfg.diff_threshold_m
                )
            if rescue:
                kept |= component
                sizes.append(int(component_sizes[component_id]))
                n_satellites += 1
    sizes.sort(reverse=True)

    # Alignment guard on the static region (fixed rig: should be ripple-only).
    static = both & ~_binary_dilate(kept, max(cfg.dropout_dilate_px, 1))
    warnings: list[str] = []
    residual_p50 = residual_p95 = outlier_fraction = None
    if int(static.sum()) >= 256:
        residuals = np.abs(diff[static])
        residual_p50 = float(np.percentile(residuals, 50))
        residual_p95 = float(np.percentile(residuals, 95))
        outlier_fraction = float((residuals > cfg.consistency_tol_m).mean())
        if residual_p95 > cfg.residual_warn_m:
            warnings.append(
                f"static-region residual p95 {residual_p95 * 1000:.2f} mm exceeds "
                f"{cfg.residual_warn_m * 1000:.2f} mm - rig bump or disturbed parts?"
            )
        if outlier_fraction > cfg.static_outlier_warn_fraction:
            warnings.append(
                f"{outlier_fraction:.1%} of static pixels moved beyond the consistency tolerance"
            )
    else:
        warnings.append("static region too small for an alignment check")
    if not sizes:
        warnings.append("no removal component above min_component_px - was a part actually removed?")

    info = {
        "mask_px": int(kept.sum()),
        "component_sizes": sizes,
        "n_components_kept": len(sizes),
        "n_satellites_rescued": n_satellites,
        "n_components_raw": count,
        "static_residual_p50_m": residual_p50,
        "static_residual_p95_m": residual_p95,
        "static_outlier_fraction": outlier_fraction,
        "warnings": warnings,
    }
    return kept, info


def label_sequence(
    depths: list[np.ndarray],
    config: RemovalDiffConfig | dict[str, Any] | None = None,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Per-frame instance labels for an ordered removal sequence.

    `depths[0]` is the fullest pile; each following frame has one part fewer;
    the final frame is assumed part-free (it only serves as the "after" of the
    last removal and gets no label image).

    Returns (labels, report): `labels[i]` is an (H, W) int32 image for frame i
    where instance id k (1-based) marks the part removed at step k (between
    frames k-1 and k). Parts still present in frame i but occluded there by
    parts above keep only their visible pixels, exactly like any real capture.
    """

    cfg = config if isinstance(config, RemovalDiffConfig) else RemovalDiffConfig.from_mapping(config)
    if len(depths) < 2:
        raise ValueError("need at least two frames (before/after one removal)")
    frames = [np.asarray(d, dtype=np.float32) for d in depths]
    n_steps = len(frames) - 1

    masks: list[np.ndarray] = []
    pair_infos: list[dict[str, Any]] = []
    for step in range(n_steps):
        mask, info = pair_removal_mask(frames[step], frames[step + 1], cfg)
        masks.append(mask)
        pair_infos.append({"step": step + 1, **info})

    labels: list[np.ndarray] = []
    for i in range(n_steps):
        frame_labels = np.zeros(frames[i].shape, dtype=np.int32)
        valid_i = frames[i] > 0
        # Bottom-most parts (removed last) first; parts nearer the top of
        # frame i overwrite them at any conflicting pixel.
        for step in range(n_steps - 1, i - 1, -1):
            consistent = valid_i & (np.abs(frames[i] - frames[step]) < cfg.consistency_tol_m)
            if step == i:
                visible = masks[step] & valid_i
            else:
                visible = masks[step] & consistent
            frame_labels[visible] = step + 1
        labels.append(frame_labels)

    report = {
        "n_frames": len(frames),
        "n_steps": n_steps,
        "pairs": pair_infos,
        "warnings": [w for info in pair_infos for w in info["warnings"]],
        "config": {
            "diff_threshold_m": cfg.diff_threshold_m,
            "consistency_tol_m": cfg.consistency_tol_m,
            "min_component_px": cfg.min_component_px,
            "include_dropout_reveal": cfg.include_dropout_reveal,
            "dropout_dilate_px": cfg.dropout_dilate_px,
            "residual_warn_m": cfg.residual_warn_m,
        },
    }
    return labels, report


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int(np.count_nonzero(a | b))
    if union == 0:
        return 0.0
    return float(int(np.count_nonzero(a & b)) / union)
