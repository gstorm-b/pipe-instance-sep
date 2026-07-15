# Model direction review: improving instance separation beyond wave-4b

Written 2026-07-10 from the measured evidence in `reports/` (commits
`5f69dc6..7ec468c`). Question: can the current model be pushed to accurate
instance prediction on real dense piles, and if not, what should a successor
look like?

## 1. What the measurements actually say

The current model: PointNet++ SSG, **0.40 M params**, SA levels 1024/256/64
from 16 k input points, three point heads (semantic 2-class, centroid-offset
vote, 8-D discriminative embedding), then density clustering (DBSCAN/HDBSCAN
over votes / embeddings / fused space).

Measured failure modes, in causal order:

| # | Failure | Evidence |
|---|---------|----------|
| F1 | **Adjacent-instance blur is representational, not a clustering bug.** Both per-point signals lose the boundary exactly where two pipes touch: embedding margin between adjacent pipes 0.58 < within-spread 0.58-0.75; centroid votes carry +/-10-20 mm noise vs 40-60 mm neighbour spacing. Distant pipes separate fine (margin p50 2.5). | margins probes; fusion grid <=1/8 on frame 0000 |
| F2 | **Dense piles collapse the embedding space.** 30-instance scenes: between-mean p10 0.51-0.60 ~= spread. 8-D space + 2 deepest-level centroids per instance cannot host 30 separated clusters under sensor noise. | wave-4 test sweeps, mIoU <=0.03 |
| F3 | **Background embeddings are untrained** and pollute foreground clustering (57-63 % junk at any threshold on SGM piles). | pile debug 2026-07-08 |
| F4 | **Training-schedule conflict**: real-floor calibration peaks at ep<=7 and washes out; wave-3 IoU needs ep>=15. Windows are disjoint with current data. Partially a loss artifact (class weights - fixed by cwnone), remainder is data variety. | per-epoch matrix `wave4b_cwnone_selection.json` |
| F5 | **Real supervision works dose-dependently**: 200 pseudo-label samples from 4 frames opened the adjacent margin 0.598 -> 0.884 (+48 %). | wave4b vs emb_v1 margins |

F5 means the data lever (removal-diff pile GT + floor variety) is first-order
and cheap relative to any architecture work; every direction below should be
evaluated ON TOP of it, not instead of it.

## 2. Tier 1 - improve the current model (days, this repo, MX150-feasible)

Ordered by expected return per unit work. T1a-T1c are loss-only changes in
`src/training/instance_losses.py` (this repo owns the copy for exactly this).

- **T1a. Distance-weighted push (hard-negative mining for F1).** The push
  term currently weights every instance pair equally; almost all pairs are
  already separated (p50 2.5) while the failing pairs are the spatially
  adjacent ones. Weight each pair's push by inverse *centroid distance* (or
  sample only k-nearest-instance pairs). Directly attacks the measured 0.58
  margin without growing the model.
- **T1b. Background-embedding regularization (F3).** Add a term pushing
  background points' embeddings away from every instance mean (or toward a
  reserved background attractor). Kills the junk-pollution mode; also makes
  `noise_assign_max_distance` meaningful on real scenes.
- **T1c. Boundary/contact head (F1 support).** A 1-channel head predicting
  "within X mm of a different instance" (labels derivable from GT instance
  labels + kNN at dataset build time). The clusterer gets an explicit cut
  signal at contact lines; cheap to fuse (drop boundary points from the fit,
  assign them last).
- **T1d. Axis voting instead of centroid voting (F1, strongest Tier-1 item).**
  For elongated parts, vote to the *closest point on the instance's medial
  axis* instead of the centroid: per-point target displacement drops from
  up-to-70 mm (half length) to ~10 mm (radius), so vote noise no longer
  swamps the 40-60 mm neighbour gap. Each pipe collapses to a curve in 3D;
  curves of touching pipes stay separated by the true spacing. DBSCAN handles
  curvilinear clusters natively. This is the plan's Phase 4 (multi-anchor)
  in a cleaner form: GT = per-point vector to instance PCA axis (computable
  from existing labels, no new annotation). Scope M: new target in dataset
  targets + loss swap + clustering already generic.
- **T1e. Two-phase schedule (F4).** Semantic+offset to convergence first,
  then embedding phase with trunk LR reduced 10x. Requires owning a training
  loop (~150 lines, we already own the loss); resolves the disjoint-window
  problem without waiting for data if T1a-d land first.
- **T1f. Capacity bump (F2, only after the above).** sa_npoints back to
  [4096, 1024, 256] + embedding_dim 8 -> 16. ~2x train time on the dev box;
  do it on the wave-5 run once, not as a separate experiment.

Expected ceiling of Tier 1 + pile GT: sparse real >=6/8 plausible (axis votes
+ hardened margins each individually target the measured failure); dense-pile
top-3 uncertain but the pile gate only needs the top of the pile.

## 3. Tier 2 - successor model for dense+noisy scenes (weeks)

If Tier 1 + wave-5 data still miss the pile gate, the failure is the
*paradigm*: any per-point-signal + density-clustering pipeline degrades when
signals blur at boundaries. The successor should decode instances directly:

- **Query-based mask decoder (Mask3D / SPFormer family).** Learned instance
  queries cross-attend over point features and emit per-instance masks;
  no votes, no embedding clustering, so F1/F2 cease to exist as failure
  modes. Touching instances are separated by attention + mask supervision,
  which is exactly the regime our generator can supervise at scale
  (unlimited synthetic piles with perfect instance masks + removal-diff real
  piles). Recommended shape for this project: sparse-conv UNet (spconv,
  2 mm voxels - matches the existing voxel pipeline) + ~50 queries +
  Hungarian mask loss; inference is matmuls, comfortably inside the 1 s
  production budget on the cell GPU. Training does NOT fit the MX150
  dev box realistically - budget for a cloud/production-GPU training slot.
- Grouping/kernel alternatives (SoftGroup, ISBNet, DyCo3D) are intermediate:
  better than pure voting, still offset-dependent; only worth it if the
  training-hardware constraint forbids the transformer route.

Integration cost is low by design: the stage contract (points in, per-point
instance labels out) is already frozen in this repo, and `run_gates.py`
measures any method through the same three gate families.

## 4. Tier 3 - reframe as SKU-aware correspondence (project-optimal rethink)

Bin picking here has ONE known rigid SKU with a CAD model - generic instance
segmentation throws that prior away. The strongest long-term direction:

- **Dense canonical-coordinate regression (NOCS-style).** Each point predicts
  its coordinate in the pipe's canonical frame. Instances emerge by
  clustering in (canonical-coord, xyz) space or by RANSAC-fitting the CAD
  model over correspondence consensus - and the output *is already a pose*,
  merging the downstream pose stage. Correspondences are local surface
  properties: robust to neighbour proximity (a flank point maps to the same
  canonical location regardless of what touches it), which is precisely
  where votes and embeddings fail. The parent's keypoint tooling and
  symmetry handling give a head start; per-point canonical GT is free from
  the generator's instance poses.

## 5. Recommended sequence and decision points

1. **Now (parallel with capture-session recovery):** T1a + T1b + T1c (loss-
   level, cheap, measurable on existing gates in one 20-epoch run), then T1d
   axis voting as its own gated experiment.
2. **Wave-5 run (when pile GT lands):** full mix + Tier-1 losses + T1f
   capacity bump + per-epoch composite selection. This is the honest test of
   the current paradigm's ceiling.
3. **Decision gate = the plan's Checkpoint 3.** If wave-5 misses the pile
   gate: go Tier 2 (query-based decoder) rather than Phase-4-as-written -
   T1d already subsumes the multi-anchor idea, and the measured failure
   pattern (boundary blur) is the exact weakness query decoders remove.
   Tier 3 is the recommended target state if the roadmap extends to
   curve/long SKUs and pose-stage consolidation.

Constraints honored: 1 s production budget (all tiers inference-cheap);
MX150 dev box (Tier 1 trains locally; Tier 2/3 need a real training GPU -
flag as a resourcing decision for the owner); plan governance (Tier 1 =
recipe/loss iteration inside Phase 3's spirit; Tier 2/3 = re-plan with owner
per Checkpoint rules).

## 6. Addendum (2026-07-10): committing long-term - should Tier 3 come first?

Owner question: if the model is being rebuilt for the long term anyway, skip
Tiers 1-2 and start at Tier 3?

New facts checked:
- `bending_pipe` symmetry group is IDENTITY (parent manifest + 
  `resolve_symmetry_matrices('bending_pipe')` -> (1,3,3)). The bent shape
  breaks all symmetries, so canonical coordinates are well-defined - the
  single biggest technical risk of NOCS-style regression does not apply to
  this SKU. (It returns when curve/long onboard - budget symmetry-aware
  min-over-group losses then.)
- Canonical GT is free at scale: per-point canonical coords derive from the
  generator's instance poses (synthetic, unlimited) and from removal-diff
  masks + CAD ICP (real; the parent's `label` mode already ICP-fits).
- T1d (axis voting) is a strict special case of Tier 3: the medial-axis
  coordinate IS a 1-D canonical coordinate. Committing to Tier 3 absorbs it.

Recommendation: **commit to Tier 3 as the destination, but do not big-bang
it - gate it the way this project gates everything.** Every plausible
"this signal should transfer to real" argument here has been wrong in some
measurable way (votes: fully; embeddings: adjacent pairs; floor: schedule).
"Correspondences are local, so they transfer" is the same class of argument.
The cheap gate:

- **Tier-3 feasibility spike (~2-4 days, runs on the MX150).** Add a
  3-channel canonical-coordinate head to the EXISTING 0.4 M backbone (this
  repo owns the model file), smooth-L1 on object points only, train on the
  wave4b mix, and measure on real 0000/0003 with the existing probes:
  (a) per-point canonical error real-vs-synthetic (transfer ratio),
  (b) matched-vs-classical after clustering in [canonical, xyz] space
  (the method plugs into run_gates' dispatch as `canonical`).
  PASS (real error <= ~1.5x synthetic, matched >= embedding baseline) ->
  fund full Tier 3: capacity bump, RANSAC/CAD-fit decoding, pose-stage
  unification, proper training GPU. FAIL -> the long-term bet moves to
  Tier 2 (query decoder needs only mask supervision, which removal-diff
  provides directly and which is immune to per-point-signal blur).

What NOT to skip even under a Tier-3-first plan: (a) the capture session -
every tier trains and evaluates on that data; (b) T1a/T1b (distance-weighted
push, background regularization) - days-scale, improve any per-point
paradigm including canonical-space clustering; (c) the interim production
path (classical + semantic gate) stays deployed while the successor cooks.
What CAN be skipped: T1e/T1f as standalone efforts, Phase-4-as-written, and
Tier 2 unless the spike fails.

## 7. Spike result (2026-07-15, run spike_canonical_20260715_205547)

Executed: canonical head on the existing 0.4 M backbone, 10 epochs on the
wave4b mix (augment off), pose-consensus RANSAC decoder, Kabsch-residual
transfer metric (reports/spike_canonical_eval.json; scaffolding commit
fef7bfa).

- **Transfer gate: PASS.** Real Kabsch p50 14.8 mm vs synthetic 22.4 mm -
  ratio 0.66 (gate <= 1.5). The correspondence field degrades GRACEFULLY
  sim->real - the opposite of votes (collapsed) and embeddings (margins
  under spread). Best real instance: 3.8 mm; several at 5-15 mm.
- **Absolute accuracy: the binding constraint.** Canonical error ~21-31 mm
  p50 ON SYNTHETIC TOO (raycast included) - i.e. underfit, not domain gap:
  0.4 M params, 10 epochs, no augmentation, val loss still falling at ep10.
  Pose-consensus needs ~7-8 mm to decode; at 22 mm it matches ~0 instances,
  and loosening the inlier gate to 12-20 mm just fragments (noise hypotheses
  win 28-40 clusters). The decoder itself is unit-proven at 1 mm noise on
  touching objects.
- **Verdict per the pre-registered rule: fund full Tier 3.** Transfer holds;
  what is missing is exactly what full Tier 3 budgets anyway - capacity
  (sa_npoints [4096,1024,256]+, wider canonical head), longer training with
  canonical-aware augmentation (rigid-invariant targets allow rotation/jitter
  once targets are computed inside the loader), real training GPU, and
  removal-diff real supervision. Required improvement is ~3x error reduction
  (22 -> ~7 mm); the 3.8 mm best-instance shows the ceiling reaches the
  target on this data.
- Fallback trigger stays: if a properly-resourced Tier-3 run cannot reach
  ~8 mm synthetic canonical error, switch the bet to Tier 2 (query decoder,
  mask-supervised, no metric-accuracy dependency).
