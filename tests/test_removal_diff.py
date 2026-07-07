"""Task 3.1 unit tests: removal-diff labeling on a synthetic removal sequence.

Hermetic analytic scene (no parent-repo data): a bin floor plus three parts,
one stacked on another, captured top-down. Each "capture" gets independent
sensor noise and dropout, then parts are removed topmost-first with true
reveal physics (removing B uncovers A's surface underneath).

Acceptance (plan Task 3.1): recovered masks match GT instance masks
>= 0.9 IoU each; the alignment guard flags a bumped rig.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.labeling.removal_diff import (  # noqa: E402
    RemovalDiffConfig,
    label_sequence,
    mask_iou,
    pair_removal_mask,
)

H, W = 160, 220
FLOOR_Z = 0.600
NOISE_STD = 0.0004      # ~0.4 mm ripple per capture
DROPOUT_FRACTION = 0.03


def _part_masks() -> dict[str, np.ndarray]:
    """Three lying 'pipes' as pixel rectangles; B overlaps (lies on top of) A."""

    a = np.zeros((H, W), dtype=bool)
    b = np.zeros((H, W), dtype=bool)
    c = np.zeros((H, W), dtype=bool)
    a[40:70, 30:180] = True     # long part on the floor
    b[55:85, 60:150] = True     # crosses A: rows 55:70 overlap A
    c[110:135, 90:200] = True   # separate part on the floor
    return {"A": a, "B": b, "C": c}


def _scene_depth(present: list[str], rng: np.random.Generator) -> np.ndarray:
    """Top-down capture: closer surfaces (smaller z) occlude farther ones."""

    parts = _part_masks()
    heights = {"A": 0.020, "B": 0.020, "C": 0.020}  # 20 mm thick parts
    depth = np.full((H, W), FLOOR_Z, dtype=np.float32)
    if "A" in present:
        depth[parts["A"]] = FLOOR_Z - heights["A"]                    # 0.580
    if "C" in present:
        depth[parts["C"]] = FLOOR_Z - heights["C"]                    # 0.580
    if "B" in present:
        base = np.where(parts["A"] & ("A" in present), FLOOR_Z - heights["A"], FLOOR_Z)
        depth[parts["B"]] = (base - heights["B"])[parts["B"]]         # 0.560 over A, 0.580 on floor
    noisy = depth + rng.normal(0.0, NOISE_STD, depth.shape).astype(np.float32)
    dropout = rng.uniform(0.0, 1.0, depth.shape) < DROPOUT_FRACTION
    noisy[dropout] = 0.0
    return noisy


def _visible_gt(present: list[str]) -> dict[str, np.ndarray]:
    """Per-part visible-pixel GT for a scene (B occludes A where they overlap)."""

    parts = _part_masks()
    gt = {}
    if "A" in present:
        gt["A"] = parts["A"] & ~(parts["B"] if "B" in present else np.zeros_like(parts["A"]))
    if "B" in present:
        gt["B"] = parts["B"].copy()
    if "C" in present:
        gt["C"] = parts["C"].copy()
    return gt


def _sequence(rng: np.random.Generator) -> tuple[list[np.ndarray], list[str]]:
    """Remove topmost-first: B (on top of A), then C, then A, to the empty bin."""

    order = ["B", "C", "A"]
    stages = [["A", "B", "C"], ["A", "C"], ["A"], []]
    return [_scene_depth(stage, rng) for stage in stages], order


def test_pair_mask_recovers_stacked_part():
    rng = np.random.default_rng(0)
    depths, _order = _sequence(rng)
    mask, info = pair_removal_mask(depths[0], depths[1], RemovalDiffConfig(min_component_px=100))
    gt_b = _visible_gt(["A", "B", "C"])["B"]
    assert mask_iou(mask, gt_b) >= 0.9, f"B mask IoU {mask_iou(mask, gt_b):.3f}"
    assert not info["warnings"], info["warnings"]


def test_sequence_masks_all_parts_at_09_iou():
    """The plan's acceptance: every recovered mask >= 0.9 IoU vs GT."""

    rng = np.random.default_rng(1)
    depths, order = _sequence(rng)
    labels, report = label_sequence(depths, RemovalDiffConfig(min_component_px=100))
    assert report["n_steps"] == 3
    stages = [["A", "B", "C"], ["A", "C"], ["A"]]
    for step, part in enumerate(order):
        gt = _visible_gt(stages[step])[part]
        recovered = labels[step] == (step + 1)
        iou = mask_iou(recovered, gt)
        assert iou >= 0.9, f"part {part} (step {step + 1}) IoU {iou:.3f}"


def test_earlier_frames_get_backpropagated_labels():
    """Frame 0 must label every part, with occluded pixels excluded."""

    rng = np.random.default_rng(2)
    depths, order = _sequence(rng)
    labels, _report = label_sequence(depths, RemovalDiffConfig(min_component_px=100))
    gt0 = _visible_gt(["A", "B", "C"])
    for step, part in enumerate(order):
        iou = mask_iou(labels[0] == (step + 1), gt0[part])
        assert iou >= 0.9, f"frame0 part {part} IoU {iou:.3f}"
    # A's pixels under B must NOT be labeled as A in frame 0 (B is there).
    parts = _part_masks()
    overlap = parts["A"] & parts["B"]
    a_id = order.index("A") + 1
    overlap_as_a = int(((labels[0] == a_id) & overlap).sum())
    assert overlap_as_a < 0.05 * overlap.sum()


def test_alignment_guard_flags_bumped_rig():
    rng = np.random.default_rng(3)
    depths, _order = _sequence(rng)
    bumped = depths[1].copy()
    bumped[bumped > 0] += 0.005  # 5 mm global shift = rig bump
    _mask, info = pair_removal_mask(depths[0], bumped, RemovalDiffConfig(min_component_px=100))
    assert any("residual" in w or "static" in w for w in info["warnings"]), info["warnings"]


def test_no_removal_yields_warning_not_mask():
    rng = np.random.default_rng(4)
    same_scene = [_scene_depth(["A", "C"], rng), _scene_depth(["A", "C"], rng)]
    mask, info = pair_removal_mask(same_scene[0], same_scene[1], RemovalDiffConfig(min_component_px=100))
    assert int(mask.sum()) == 0
    assert any("no removal component" in w for w in info["warnings"])


def test_satellite_slivers_rescued_near_anchor():
    """A pile-interior part shows as one anchor + occluder-cut slivers; the
    slivers must be kept, but only when the rescue is enabled."""

    rng = np.random.default_rng(6)
    before = np.full((H, W), FLOOR_Z - 0.020, dtype=np.float32)  # part surface
    after = np.full((H, W), FLOOR_Z, dtype=np.float32)           # floor revealed
    # The removal region: a big anchor plus a 12x10 sliver separated by a
    # 6-px occluder stripe where nothing changes between frames.
    unchanged = np.ones((H, W), dtype=bool)
    unchanged[40:80, 30:130] = False    # anchor (4000 px)
    unchanged[40:52, 136:146] = False   # sliver (120 px), 6 px gap
    after[unchanged] = before[unchanged]
    noise = rng.normal(0.0, NOISE_STD, (2, H, W)).astype(np.float32)
    gt = ~unchanged

    mask_on, info_on = pair_removal_mask(before + noise[0], after + noise[1], RemovalDiffConfig())
    assert info_on["n_satellites_rescued"] == 1
    assert mask_iou(mask_on, gt) >= 0.95

    off = RemovalDiffConfig(satellite_max_gap_px=0)
    mask_off, info_off = pair_removal_mask(before + noise[0], after + noise[1], off)
    assert info_off["n_satellites_rescued"] == 0
    sliver = np.zeros((H, W), dtype=bool)
    sliver[40:52, 136:146] = True
    assert not (mask_off & sliver).any()


def test_far_satellite_needs_an_occluder_on_the_path():
    """Beyond 10 px the rescue must see a closer surface (the occluding pipe)
    between sliver and anchor; a same-depth gap (speckle case) is rejected."""

    rng = np.random.default_rng(7)
    part_z = FLOOR_Z - 0.020
    before = np.full((H, W), part_z, dtype=np.float32)
    after = np.full((H, W), FLOOR_Z, dtype=np.float32)
    unchanged = np.ones((H, W), dtype=bool)
    unchanged[40:80, 30:120] = False    # anchor
    unchanged[40:52, 140:148] = False   # 96-px sliver, 20 px gap at columns 120:140
    after[unchanged] = before[unchanged]
    noise = rng.normal(0.0, NOISE_STD, (2, H, W)).astype(np.float32)

    # Case 1: an occluding pipe (closer surface) fills the gap -> rescued.
    with_occluder_before = before.copy()
    with_occluder_before[35:85, 118:140] = part_z - 0.022  # pipe lying across, closer
    with_occluder_after = after.copy()
    with_occluder_after[35:85, 118:140] = part_z - 0.022   # occluder static across the pair
    mask_occ, info_occ = pair_removal_mask(
        with_occluder_before + noise[0], with_occluder_after + noise[1], RemovalDiffConfig()
    )
    assert info_occ["n_satellites_rescued"] == 1
    sliver = np.zeros((H, W), dtype=bool)
    sliver[40:52, 140:148] = True
    assert (mask_occ & sliver).sum() > 0.8 * sliver.sum()

    # Case 2: the gap is part-depth surface that simply did not change
    # (speckle-like disconnected blob) -> rejected.
    mask_plain, info_plain = pair_removal_mask(before + noise[0], after + noise[1], RemovalDiffConfig())
    assert info_plain["n_satellites_rescued"] == 0
    assert not (mask_plain & sliver).any()


def test_label_folder_layout_roundtrip(tmp_path):
    """CLI `label` handles the import-pcd folder layout end to end."""

    rng = np.random.default_rng(5)
    depths, _order = _sequence(rng)
    set_dir = tmp_path / "pile_seq"
    for index, depth in enumerate(depths):
        frame = set_dir / f"pile-{index:04d}-points_intensity"
        frame.mkdir(parents=True)
        np.save(frame / "depth.npy", depth)
        (frame / "intrinsics.json").write_text(
            '{"fx": 300.0, "fy": 300.0, "cx": 110.0, "cy": 80.0, "width": 220, "height": 160}',
            encoding="utf-8",
        )

    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
    from removal_diff import cmd_label  # noqa: E402

    class Args:
        set = str(set_dir)
        frames = None
        reverse = False
        diff_threshold_m = None
        consistency_tol_m = None
        min_component_px = 100
        residual_warn_m = None
        no_dropout_reveal = False

    assert cmd_label(Args()) == 0
    frames = sorted(p for p in set_dir.iterdir() if p.is_dir())
    for frame in frames[:-1]:
        grid = np.load(frame / "seg_labels.npy")
        assert grid.shape == (H, W)
        assert grid.max() >= 1
    assert not (frames[-1] / "seg_labels.npy").exists()
    assert (set_dir / "removal_diff_report.json").exists()
