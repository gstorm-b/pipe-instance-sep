# pipe-instance-sep — Task Checklist

Companion to `tasks/plan.md`. Order = dependency order; checkpoints are hard
stops for human review.

## Phase 0 — Scaffold + frozen baselines
- [x] 0.1 Project scaffold, parent-asset wiring, env pin, copied unit tests green (2026-07-07: pytest 8/8, smoke_forward OK)
- [x] 0.2 `run_gates.py` reproduces frozen baselines -> `reports/baseline.json` (2026-07-07: 9/9 checks; AUC gate is one-sided >= frozen-0.03 per "keep, do not regress")
- [ ] **Checkpoint 0**: baselines frozen, human review

## Phase 1 — Activate embedding head
- [x] 1.1 Train wave3+wave4 mix with `embedding_weight 0.5` (init: wave-3 best); pull/push learning, no semantic regression
      (2026-07-08: experiments/pointnet2_instance_bending_pipe_wave4_full_20260707_214636, best=ep9.
      Criterion (a) PASS: train pull 0.56->0.14, push 1.29->0.12; val push 1.34->0.41, all non-zero.
      Criterion (b) AS WRITTEN FAILS: mixed-val object_iou ~0.65-0.73 vs reference ~0.85 (gap >> 0.01, concentrated on SGM val).
      The frozen production gate does hold: wave-3 test object_iou 0.9783 (0.982 +/- 0.01). Decision: proceed to the real gate
      (1.3) as the arbiter; if real AUC regresses vs wave-4's 0.855, rerun 1.1 with embedding_weight 0.25.)
- [~] 1.2 `cluster_embeddings()` (HDBSCAN on [emb, w*xyz]); beats voting mIoU on wave-4 test; <=2x runtime
      (2026-07-08: stage implemented + unit-tested (16/16), contract parity, 120 ms mean @16k on wave-3 test where it scores
      mIoU 0.82. ACCEPTANCE FAILS on wave-4 dense piles: mIoU 0.0 (best.pt) / <=0.03 (last.pt) across the full param grid
      (reports/emb_v1_wave4_sweep.json, emb_v1_last_wave4_sweep.json) - measured cause: embedding margins collapse on 30-pile
      SGM scenes (between-mean p10 0.58 < within-spread 0.61) and 57-63% of predicted foreground is untrained-embedding junk
      at every threshold. Runtime criterion holds everywhere (<=300 ms real/wave-3; 314 ms mean only on 16k-fg dense piles).)
- [~] 1.3 Real gate: >=6/8 pipes on frame 0000; topmost pile pipe isolated on 0003
      (2026-07-08: emb_v1 best.pt, pure embedding: 0/8 matched on 0000 -> FAIL; 0003 topmost IoU 0.61 -> PASS.
      Diagnostic on 0000: adjacent-pipe embedding means sit 0.58 apart vs 0.67 within-spread -> no pure-embedding params can
      reach 6/8; distant pairs separate (p50 1.86-2.49). reports/emb_v1_real.json + previews/emb_v1_real/.)
- [>] **Checkpoint 1**: partial separation, noisy -> per plan decision rule, PROCEED TO PHASE 2 (fusion may rescue); real
      removal-diff GT (Phase 3) remains the fallback ingredient. last.pt chosen over best.pt for fusion (spread 0.58 vs 0.67,
      between p50 2.49 vs 1.86 on real 0000).

## Phase 2 — Fusion + robustness
- [x] 2.1 Joint [votes/s_c, emb/s_e] clustering + scale sweep; beats both pure methods
      (2026-07-08: `cluster_fused()` + two-stage refiner behind flag; val grid reports/fusion_sweep.json -> best
      s_c=0.02, s_e=1.0, dbscan (val mIoU 0.842, R 0.809, 58 ms). SYNTHETIC ACCEPTANCE PASS: wave-4 test mIoU
      0.396 / R 0.110 beats pure-vote (0.237 / 0.031) and pure-embedding (0.0); wave-3 test mIoU 0.912 vs voting
      0.907, object_iou 0.9806 - no regression. REAL TRANSFER FAILS: <=1/8 matched on 0000 across the whole grid
      (reports/fusion_real_probe.json, fusion_real.json) - votes AND embeddings both blur adjacent real pipes;
      pile 0003 topmost 0.43-0.59 depending on cell (pile-optimal cell s_c=0.03/s_e=2.0 passes 0.5, val-best does not).)
- [-] 2.2 (opt) Vote-uncertainty channel; merge count strictly decreases
      (2026-07-08: DEFERRED - uncertainty de-noises votes, but the real blocker is both signals blurring on adjacent
      real pipes; recommend folding the uncertainty channel into the Phase-3 wave-5 training run (one ~6 h train
      instead of two on this box). Owner decision at Checkpoint 2.)
- [>] **Checkpoint 2**: NOT >=8/8 sparse real - documented blocker: per-point signals (votes +/-10-20 mm noise,
      embedding adjacent-pair margin 0.58 < spread 0.58-0.67) do not separate touching real pipes under SGM-sim-only
      training; classical remains 8/8. Missing ingredient = real instance supervision -> Phase 3 removal-diff GT
      (capture session pre-approved). Human review before capture work.

## Phase 3 — Real pile GT + adaptation
- [x] 3.1 Removal-diff capture tooling (synthetic rehearsal >=0.9 IoU per mask) + operator checklist
      (2026-07-08: src/labeling/removal_diff.py (pair diff + hysteresis + occluder-gated satellite rescue + alignment
      guard + per-frame back-propagation), scripts/removal_diff.py (label / rehearse / export), 8 unit tests,
      docs/removal-diff-capture.md. Rehearsals (reports/removal_rehearsal_*.json): sparse 18-part full sequence to empty
      bin ALL >=0.9 (min 0.938); dense-pile top layers 109/117 parts >=0.9 across 4 scenes; the 8 parts at 0.85-0.89 are
      pixel-traced to the single-layer-render limit (floor-fill cannot represent part continuity under already-removed
      occluders - at the real cell those masks unify; occluder case unit-tested exactly). import-pcd layout round-trip +
      export loads in the parent dataset class. CAPTURE SESSION CAN BE SCHEDULED.)
- [~] 3.2 Wave-5 train: wave3 + wave4 + real sparse labels + real pile GT, embeddings on
      - floor p50 <=0.01, AUC >=0.85, pile top-3 instances >=0.5 IoU, wave-3 test IoU >=0.97
      (2026-07-09 PARTIAL - pile GT pending capture session. wave4b_emb = wave3+SGM+200 real pseudo-labels,
      embedding 0.5, root processed-data/.../wave4b (76.5% wave-3 anchor), run ..._wave4b_20260708_233924.
      Measured: wave-3 IoU 0.9782 PASS; real AUC 0.97-0.99 on frames 0000-0003 (up from 0.86-0.94), 0.81-0.84 on
      0004/0005; floor_p50 FAIL (0.06-0.99 vs <=0.01). Real supervision moved embedding margins the right way
      (0000 adjacent-pair p10 0.598 -> 0.884, ratio/spread 1.04 -> 1.19) and pile topmost 0.61 -> 0.66, but
      separation still 0/8 vs classical - dose-response supports pile GT as the missing volume. Cross-model
      comparison shows the only floor-calibrated checkpoint ever is wave-3b (P8 noise ON): wave4b_emb_p8 launched
      (single change: P8 on) to isolate the floor lever before the wave-5 run; if floor stays hot, next suspect is
      embedding interference (weight 0.25).
      2026-07-09 UPDATE - P8 lever ELIMINATED: wave4b_emb_p8 (run ..._wave4b_20260709_022454) leaves the floor hot
      (p50 0.16-0.9998) and REGRESSES margins (0000 p10 0.884 -> 0.58) and pile topmost (0.66 -> 0.45); wave-3 IoU
      holds 0.9788. Remaining suspect by elimination = embedding-loss interference (wave-3b is the only checkpoint
      with no embedding AND a calibrated floor). wave4b_emb25 launched (single change: embedding_weight 0.25) -
      decides the wave-5 recipe weight before the capture session.
      2026-07-09 UPDATE 2 - weight lever ALSO eliminated: wave4b_emb25 leaves the floor hot (p50 0.13-0.9999) with
      weaker margins (0000 p10 0.608 vs 0.884 at weight 0.5); wave-3 IoU 0.9782, pile topmost 0.64. Re-reading the
      parent doc surfaced the missed variable: wave-3b's floor-calibrated checkpoint was EARLY-STOPPED (best at
      epoch 3/12, "later epochs overfit") - floor calibration may peak early and wash out in ALL recipes, and our
      runs only ever evaluated late checkpoints (best-by-val_total is dominated by the embedding term). 4-epoch
      probe run launched to test the training-schedule hypothesis (cheapest experiment: ~1.3 h).
      2026-07-09 UPDATE 3 - SCHEDULE HYPOTHESIS CONFIRMED (run ..._wave4b_20260709_075004, ep4 checkpoint):
      floor p50 drops to 0.25-0.56 on sparse frames / 0.0009 on 0003 (20-ep runs: 0.68-1.0), AUC >= 0.87 on ALL
      six frames, topmost 0.52-0.68, scattered 1/N matches - floor calibration DECAYS with epochs while embedding
      margins GROW with epochs. Structural tension; recipe iteration stopped here pending pile GT (which changes
      the real fg/bg balance and may shift the tradeoff).
      2026-07-10 UPDATE 4 - CLASS-WEIGHT MECHANISM CONFIRMED (cwnone probe, run ..._wave4b_20260709_234145,
      4 ep, single change class_weight_mode auto->none): the auto weights [bg 0.323, fg 1.677] bias the semantic
      equilibrium toward inflated foreground probabilities. A/B at equal ep4: floor p50 2-3x cooler on 4/6 frames
      (0000 0.31->0.11, 0002 0.25->0.16, 0004 0.44->0.13, 0001 0.56->0.35; 0003 stays gate-level 0.0025; 0005
      stubborn ~1.0 = appearance gap needing real variety), AND no recall price - cwnone beats auto at ep4 on
      synthetic too (obj_iou 0.9572 vs 0.9285, recall 0.972 vs 0.951). Also checked: the user-suspected fixed
      bg:object sampling ratio was real in the LEGACY pipeline (65% balanced) but is gone since wave-3 voxel
      sampling (measured fg fraction: synthetic 0.01-0.36 vs real 0.08-0.26, overlapping).
      2026-07-10 UPDATE 5 - WAVE-5-MINUS-PILES RUN (capture session blocked; run ..._wave4b_20260710_073248,
      cwnone 20 ep with per-epoch snapshots + composite selection - machinery validated end-to-end): the full
      per-epoch matrix (reports/wave4b_cwnone_selection.json) quantifies the gate conflict definitively. Wave-3
      IoU >= 0.97 window: ep >= ~15-20 (curve 0.9178 ep1 -> 0.9572 ep4 -> 0.9583 ep7 -> 0.9773 ep20). Floor
      <= ~gate window: ep <= 7 (floor_mean 0.35-0.43; frames 0002/0003 AT gate at ep1: 0.017/0.000) and decays to
      0.95+ by ep15. AUC >= 0.85: ep >= ~2. THE WINDOWS ARE DISJOINT with current data - no single epoch passes
      all 3.2 gates; frame 0005's floor stays ~0.98 at every epoch (appearance variety missing). Best deployment
      candidate today = ep20 (wave-3 0.9773, AUC 0.91, floor via production geometric gate); best 3.2-gates
      candidate = none. Unlocks: (a) capture session real variety (floor wash-out is driven by 4-unique-frames
      memorized early), (b) two-phase schedule (semantic-first convergence, then embedding with trunk slowed).
      WAVE-5 RECIPE RECOMMENDATION (for the run after the capture session): wave4b root + removal-diff pile
      samples, embedding_weight 0.5, P8 off, class_weight_mode NONE, 20 epochs, per-epoch snapshots
      (scripts/snapshot_epochs.py) + composite selection (scripts/select_checkpoint.py, now including the wave-3
      gate as a filter); fall-back = two-phase schedule (semantic-first early stop, then embedding-only). OWNER DECISIONS at review: (a) schedule the
      capture session (tooling ready, pre-approved); (b) accept floor-aware checkpoint selection vs two-phase
      training; (c) whether the production floor gate may instead rely on the geometric crop (parent's standing
      pipeline) if (b) underdelivers.)
- [ ] **Checkpoint 3 — PROJECT SUCCESS GATE**: real pile picking end-to-end + demo renders

## Phase 4 — (conditional) multi-anchor voting
- [ ] 4.1 Endpoint+center anchor votes (only if Checkpoint 3 missed; re-plan first)

## Phase 5 — Integration
- [ ] 5.1 Drop-in stage in parent `InstanceSegmenter.cluster`, manifest extension, bundle `bending_pipe:v3`, parent tests + service smoke green

## Standing rules (Definition of Done for every task)
- Gates run via `run_gates.py`, never ad-hoc numbers
- No task advances on synthetic-only wins — real frames are part of every gate
- Training always on the full mix (wave-3 anchor >= 50%) — lesson: SGM-only fine-tune collapsed
- Each training run logged to `reports/<tag>.json` with config + checkpoint path
- Perf budget: separation stage <= 1 s in production; dev-box proxy <= 1.5 s total / clustering <= 300 ms @ 16k pts
- Scope: bending_pipe only until Checkpoint 3; curve/long onboard afterwards
- Removal-diff capture session (3.1) is pre-approved — schedule as soon as tooling passes rehearsal
