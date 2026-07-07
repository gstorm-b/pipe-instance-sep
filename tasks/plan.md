# Implementation Plan: Instance-Separation Rework (project "pipe-instance-sep")

> This repo implements the plan. Parent repo = `6d-pose-estimation`
> (branch `sim-to-real-instance-seg`, location set in `config.yaml`).
> Written 2026-07-07 from the wave-3/3b/4 findings; all reference numbers
> were measured in that branch and are frozen in `config.yaml: baselines`.

## Overview

Center-offset voting merges neighbouring/touching pipes on real Basler SGM
clouds under every training recipe tried (raycast, SGM-sim, real pseudo-label
fine-tune): 8 lying pipes collapse into 2-4 clusters, piles into 1-2 blobs.
The geometric crest-split baseline separates lying pipes (8/8) but cannot
split deep piles. This project replaces the instance-separation stage with a
trainable method that works on real piles, while keeping the rest of the
pipeline (semantic gate, workspace crop, pose stage) untouched.

**Why voting fails (measured):** bending_pipe is elongated (~139 mm) while
neighbouring parts lie ~40-60 mm apart; centroid votes carry ±10-20 mm noise
on real ripple, so adjacent objects' vote clouds overlap and DBSCAN merges
them. More SGM data does not fix it (wave-4: unchanged), because the failure
is representational, not just domain shift.

**Primary bet (Phase 1-2):** the parent model already has a dormant
8-D embedding head and a fully implemented discriminative pull/push loss
(`src/models/pointnet2_instance_seg.py:66`, `src/training/instance_losses.py`)
— it has never been trained (`embedding_weight: 0` in every shipped config).
Embedding-based clustering does not degrade with object elongation the way
centroid votes do. Fall-backs are staged behind measurable gates.

## Assets inherited from the parent repo

| Asset | Location (parent) | Use |
|---|---|---|
| Processed datasets | `processed-data/pointnet2_semseg_bending_pipe_wave3` (1218 raycast), `..._wave4` (197 SGM), `real_bending_pseudolabel` (220 real) | training mixes |
| Real eval sets + reports | `real-data/{bending,curve,long}_real`, `seg_report_*.json` | transfer gates |
| Eval harness | `scripts/prepare_real_eval_set.py eval-seg`, `scripts/eval_pointnet2_instance_seg.py`, `src/inference/instance_clustering.py::evaluate_instance_predictions` (Hungarian P/R/mIoU) | all metrics |
| Classical baseline | `src/inference/classical_segmentation.py` (crest split) | pseudo-labels + honest reference |
| Model + losses | `src/models/pointnet2_instance_seg.py`, `src/training/instance_losses.py` | embedding head + discriminative loss ready |
| Training script | `scripts/train_pointnet2_instance_seg.py` (`--init-checkpoint`) | fine-tuning |
| Checkpoints | `experiments/pointnet2_instance_bending_pipe_wave3_20260705_151900` (best all-around init), `..._wave4_full_20260706_223817` | warm starts |
| Stereo sim | `--stereo` generator + `scripts/stereo_depth_postprocess.py` | more SGM data when needed |

## Reference numbers to beat (frozen baselines)

- Real sparse frame 0000 (8 pipes): voting gives 2-4 instances at every eps;
  classical gives 8 (one occasional over-split).
- Real pile frame 0003 (held out): classical = topmost pipes + one merged blob.
- Synthetic wave-3 test: object IoU 0.982, instance P/R/mIoU 0.895/0.930/0.900.
- Semantic transfer (keep, do not regress): AUC pipe-vs-floor 0.83 (wave-4),
  floor p50 0.001 with real labels (wave-3b).

## Architecture decisions

1. **Standalone repo, thin dependency on the parent.** Copy only the files the
   project will modify (`pointnet2_instance_seg.py`, `instance_losses.py`,
   `instance_clustering.py` + minimal deps); reference parent datasets/harness
   via a `PARENT_REPO` path in config. Rationale: freedom to break APIs while
   iterating, and the deliverable is a drop-in stage, not a fork.
2. **Contract with the pipeline is per-point instance labels.** The stage
   consumes `SceneForward`-equivalent inputs (points, semantic probs, offsets,
   embeddings) and returns labels compatible with
   `InstanceSegmentationResult`, so the parent integrates by swapping one call.
3. **Every phase gates on the same three numbers**: (a) real sparse instance
   count/recall vs classical, (b) real pile topmost-instance quality, (c)
   synthetic wave-3-test no-regression. No phase advances on synthetic-only wins.
4. **Real pile GT via removal-diff capture** (no manual annotation): capture
   pile → remove one part → capture → depth-diff = exact mask of the removed
   part; repeat. One hour at the cell yields fully labeled real piles - the
   ground truth wave-3b never had.

## Task List

### Phase 0: Scaffold + frozen baselines

#### Task 0.1: Project scaffold and parent-asset wiring
**Description:** New repo layout (`src/`, `configs/`, `scripts/`, `tests/`,
`tasks/`), `config.yaml` with `parent_repo` path, copy the three model/loss/
clustering files + their imports, pin the same env (torch 2.12+cu126,
pytorch3d, open3d, sklearn).
**Acceptance criteria:**
- [ ] `pytest` green on copied unit tests (embedding loss forward, clustering).
- [ ] A smoke script loads the wave-3 checkpoint and runs forward on one
      wave-4 sample from the parent path.
**Verification:** `python scripts/smoke_forward.py` prints semantic/offset/embedding shapes.
**Dependencies:** none. **Scope:** M.

#### Task 0.2: Baseline evaluation runner + frozen report
**Description:** One command that reproduces the reference numbers (voting on
real 0000/0003, classical, synthetic test metrics) and writes
`reports/baseline.json`. This is the regression harness for every later task.
**Acceptance criteria:**
- [ ] Report matches the frozen numbers above within noise (±0.01 IoU).
- [ ] Runs end-to-end with a single command on the target machine.
**Verification:** `python scripts/run_gates.py --checkpoint <wave3> --tag baseline`.
**Dependencies:** 0.1. **Scope:** M.

### Checkpoint 0
- [ ] Baselines frozen in `reports/baseline.json`; harness trusted. Human review.

### Phase 1: Activate the embedding head (primary bet)

#### Task 1.1: Embedding training run on wave-3+wave-4 mix
**Description:** Enable `embedding_weight` (start 0.5, `delta_var 0.5`,
`delta_dist 1.5` as configured) on the wave3+wave4 mixed root, init from the
wave-3 checkpoint, 20 epochs. Log pull/push components per epoch.
**Acceptance criteria:**
- [ ] `embedding_pull`/`embedding_push` both decrease and are non-zero (head is learning).
- [ ] Semantic IoU on mixed val within 0.01 of the no-embedding run (no interference).
**Verification:** training log + `run_gates.py --tag emb_v1` (synthetic part only).
**Dependencies:** 0.2. **Scope:** S (config + run).

#### Task 1.2: Embedding-space clustering stage
**Description:** New `cluster_embeddings()`: cluster foreground points in
concat space `[emb, xyz * w_xyz]` (w_xyz sweepable, 0 = pure embedding) with
HDBSCAN (fallback DBSCAN), then assign small/noise points to nearest cluster.
Same output contract as `cluster_voted_centers`.
**Acceptance criteria:**
- [ ] On 10 wave-4 test samples: instance mIoU >= voting baseline on the same samples.
- [ ] Clustering step <= 300 ms at a 16k-point scene on the dev box (production
      budget: whole separation stage <= 1 s on faster hardware).
**Verification:** unit test with 2 synthetic touching cylinders; harness on wave-4 test split.
**Dependencies:** 1.1. **Scope:** M.

#### Task 1.3: Real-transfer gate for embeddings
**Description:** Run gates on real frames. The question this phase exists to
answer: do embeddings separate the 8 lying pipes and the pile better than
votes did?
**Acceptance criteria (gate to Phase 2):**
- [ ] Real 0000: >= 6 of 8 pipes as distinct instances (voting: 2-4).
- [ ] Real 0003 pile: topmost pipe isolated (>=0.5 IoU vs classical's topmost).
**Verification:** `run_gates.py --tag emb_v1_real`; overlay renders reviewed by human.
**Dependencies:** 1.2. **Scope:** S.

### Checkpoint 1 — decision point
- [ ] If gate passes -> Phase 2 (fusion + tuning). If embeddings show *some*
      separation but noisy -> Phase 2 anyway (fusion may rescue). If zero
      separation on real -> skip to Phase 3 first (real GT may be the missing
      ingredient), revisit after.

### Phase 2: Fusion + robustness

#### Task 2.1: Joint vote+embedding clustering
**Description:** Cluster in `[voted_center / s_c, emb / s_e]` concat space;
grid-search `s_c, s_e` on synthetic val; keep the two-stage merge/split
refiner (`refine_instance_labels_two_stage`) behind a flag.
**Acceptance criteria:**
- [ ] Beats both pure-vote and pure-embedding mIoU on wave-4 test.
- [ ] No synthetic wave-3 regression.
**Verification:** harness sweep report `reports/fusion_sweep.json`.
**Dependencies:** 1.3. **Scope:** M.

#### Task 2.2: Per-point vote-uncertainty weighting (optional, cheap)
**Description:** Add a 1-channel uncertainty output to the offset head
(train with NLL/attenuated L1); use it to down-weight unreliable votes in the
fusion space.
**Acceptance criteria:**
- [ ] Merge count on wave-4 test strictly decreases vs Task 2.1.
**Verification:** harness diff. **Dependencies:** 2.1. **Scope:** M.

### Checkpoint 2
- [ ] Best fusion config beats classical on sparse real frames (>= 8/8, fewer
      over-splits) OR documented why not. Human review before real-capture work.

### Phase 3: Real pile ground truth + adaptation

#### Task 3.1: Removal-diff capture protocol + tooling
**Description:** Script that takes an ordered folder of PCD captures
(pile_N, pile_N-1, ... after removing one part each time), aligns frames
(fixed rig; optional ICP guard), and emits per-instance masks by depth-diff
-> `seg_labels.npy` + instance-labeled processed samples. Includes a capture
checklist for the operator (~15 frames, ~1 hour at the cell).
**Acceptance criteria:**
- [ ] On a synthetic rehearsal (generator scenes with objects removed one by
      one), recovered masks match GT instance masks >= 0.9 IoU each.
- [ ] Handles the real capture folder layout produced by `import-pcd`.
**Verification:** unit test on synthetic removal sequence.
**Dependencies:** none (parallel to Phase 1-2). **Scope:** M.

#### Task 3.2: Real-pile fine-tune (wave-4b recipe + embeddings)
**Description:** Train: wave-3 + wave-4 + real pseudo-labels (sparse) + real
removal-diff piles, embedding loss on. This is the union of every ingredient
that individually worked.
**Acceptance criteria:**
- [ ] Floor p50 <= 0.01 on real (wave-3b level) AND semantic AUC >= 0.85.
- [ ] Real pile: top-3 pickable instances each >= 0.5 IoU vs removal-diff GT.
- [ ] Synthetic wave-3 test IoU >= 0.97.
**Verification:** `run_gates.py --tag wave5_real`; this is the project's
primary success gate.
**Dependencies:** 3.1 + best of Phase 1/2. **Scope:** M (config + run + eval).

### Checkpoint 3 — project success gate
- [ ] Pile picking works on real data end-to-end. Human review + demo renders.

### Phase 4 (conditional): Multi-anchor voting
Only if Phases 1-3 miss the pile gate.

#### Task 4.1: Endpoint+center anchor votes
**Description:** Replace the single centroid target with 3 anchors (two model
endpoints + center, from the parent's keypoint tooling); cluster in anchor
space. Elongated parts separate at endpoints even when centroids overlap.
**Scope:** L — break down further if reached.

### Phase 5: Integration back into the parent

#### Task 5.1: Drop-in stage + bundle packaging
**Description:** Export the winning stage as a module the parent imports
(replace `cluster_voted_centers` call in `InstanceSegmenter.cluster`), extend
the bundle manifest inference block (clustering method + params), package
`bending_pipe:v3`, run the parent's service smoke tests + real eval-seg.
**Acceptance criteria:**
- [ ] Parent test suite green; `eval-seg --sku bending_pipe` reproduces the
      Phase 3 numbers from the packaged bundle.
- [ ] Pose pipeline end-to-end on real 0000 yields >= 6 ranked pickable poses.
**Dependencies:** Checkpoint 3. **Scope:** M.

## Risks and Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Embeddings don't transfer to real (like votes) | High | Phase-1 gate after ~1 day of work; removal-diff real GT (Phase 3) feeds real supervision to the embedding loss; Phase 4 fallback |
| Discriminative loss unstable at batch_size=1 with many instances | Med | pull/push logging from Task 1.1; clamp instance count; try delta sweeps before abandoning |
| HDBSCAN runtime on 16k points | Low | cluster foreground only (~2-4k pts); voxel pre-pool |
| Removal-diff captures misaligned (rig bump) | Med | ICP guard + per-pair alignment residual check in Task 3.1 |
| Catastrophic forgetting when adding real piles | Med | always train on the full mix (lesson from wave-4 pilot); keep wave-3 anchor fraction >= 50% |
| Machine is slow (user constraint) | Med | phases are 20-epoch fine-tunes (~2-4 h), never from-scratch; gates use fixed small eval sets |

## Resolved decisions (2026-07-07, project owner)

1. **Removal-diff capture session: approved.** Schedule it as soon as Task 3.1
   tooling passes its synthetic rehearsal, independent of Phase 1/2 outcomes -
   the data is useful under every branch of the plan.
2. **Cycle-time budget: <= 1 s for the instance-separation stage** (model
   forward + clustering, excluding pose) on the production machine, which is
   faster than the dev box. Proxy gate on the dev box: **<= 1.5 s total, with
   the clustering step <= 300 ms** at a 16 k-point scene. Consequences:
   HDBSCAN/DBSCAN both fit (foreground is only ~2-4 k points after the
   semantic gate); no exotic per-point iterative methods (mean-shift over the
   full cloud is out unless pooled); Task 1.2 and 2.1 acceptance criteria
   include this budget.
3. **`curve`/`long` stay out of the eval set until bending_pipe passes
   Checkpoint 3.** Their real captures (`real-data/{curve,long}_real`) are
   already imported in the parent repo and become Phase 5+ material
   (onboarding flow per the backend plan).
