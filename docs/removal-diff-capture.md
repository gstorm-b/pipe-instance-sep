# Removal-diff capture: operator checklist (Task 3.1)

Goal: fully instance-labeled REAL pile frames without manual annotation.
One session ≈ 15 frames ≈ 1 hour at the cell. The labels come from depth
differencing between consecutive captures, so the two rules that matter are:
**never move the rig** and **move exactly one part per step**.

## Before the session

- [ ] Bin filled as a representative pile (10-14 bending_pipe parts).
- [ ] Camera + bin mounts checked tight; nobody leans on the table during the
      session. The tool flags rig bumps (static-region residual > 2 mm) but a
      bumped sequence is a redo.
- [ ] Projector/lighting constant for the whole session (no auto-exposure).
- [ ] A staging tray OUTSIDE the camera FOV for removed parts.
- [ ] Tongs/gripper that can lift a part vertically without raking neighbours.

## Capture loop (repeat until the bin is EMPTY)

1. Capture the frame (same trigger settings every time).
2. Verify on screen: ≥ ~35% valid pixels in the bin region, no obvious smear.
3. Remove exactly ONE part - always the topmost/freest one, lifting straight
   up. If neighbours visibly shifted, put the part back gently and pick a
   different one; if they still shift, note the frame index (the report will
   flag it - that pair may need masking or a redo).
4. Place the part on the staging tray (never re-enter the FOV).
5. Repeat. The LAST frame must be the empty bin - parts left unlabeled in the
   final frame would train as background.

Naming/layout: whatever produces the standard import-pcd layout
(`real-data/<set>/<frame>/depth.npy` + `intrinsics.json`, `--save-normal`
recommended). Frames must sort fullest-first (index 0 = full pile); if your
capture tool numbers emptiest-first, pass `--reverse` to the labeler.

## After the session

```bash
# 1. Import the .pcd captures (parent repo):
python scripts/prepare_real_eval_set.py import-pcd --pcd <raw folder> \
    --out real-data --set bending_pile_seq --save-normal

# 2. Label (this repo). Read every [WARN] line - residual warnings mean a
#    bumped pair; disturbed-neighbour steps show up as extra components:
python scripts/removal_diff.py label --set <parent>/real-data/bending_pile_seq

# 3. Eyeball seg_labels_preview.png in each frame folder. One colored part
#    per removal step, colors stable across frames.

# 4. Export processed training samples (wave-5 ingredient):
python scripts/removal_diff.py export --set <parent>/real-data/bending_pile_seq \
    --out <parent>/processed-data/real_bending_removal --copies 30
```

The labeled set doubles as pile eval GT: `seg_labels.npy` is exactly what the
parent's `prepare_real_eval_set.py eval-seg` reads for instance metrics.

## Known limits (from the synthetic rehearsal, reports/removal_rehearsal_*.json)

- Masks are exact on parts that are substantially visible when removed
  (rehearsal: 0.93-0.98 IoU). Parts whose visible surface is heavily
  fragmented by parts still above them keep only fragments ≥ 50 px that are
  provably cut by an occluder; slivers beyond that are dropped (conservative,
  not wrong labels).
- A pixel dropped out (invalid) in a part's removal frame cannot be labeled
  in any frame - SGM dropout is ~30-60%, so expect labels on the measured
  subset only. That subset is exactly what training consumes.
- If the residual check warns on one pair, the two frames around it are
  suspect; everything else in the sequence stays usable.
