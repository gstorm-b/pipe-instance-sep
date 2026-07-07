# pipe-instance-sep — Task Checklist

Companion to `tasks/plan.md`. Order = dependency order; checkpoints are hard
stops for human review.

## Phase 0 — Scaffold + frozen baselines
- [ ] 0.1 Project scaffold, parent-asset wiring, env pin, copied unit tests green
- [ ] 0.2 `run_gates.py` reproduces frozen baselines -> `reports/baseline.json`
- [ ] **Checkpoint 0**: baselines frozen, human review

## Phase 1 — Activate embedding head
- [ ] 1.1 Train wave3+wave4 mix with `embedding_weight 0.5` (init: wave-3 best); pull/push learning, no semantic regression
- [ ] 1.2 `cluster_embeddings()` (HDBSCAN on [emb, w*xyz]); beats voting mIoU on wave-4 test; <=2x runtime
- [ ] 1.3 Real gate: >=6/8 pipes on frame 0000; topmost pile pipe isolated on 0003
- [ ] **Checkpoint 1**: go/no-go decision (pass -> P2; partial -> P2; zero separation -> P3 first)

## Phase 2 — Fusion + robustness
- [ ] 2.1 Joint [votes/s_c, emb/s_e] clustering + scale sweep; beats both pure methods
- [ ] 2.2 (opt) Vote-uncertainty channel; merge count strictly decreases
- [ ] **Checkpoint 2**: >=8/8 sparse real or documented blocker; review before capture session

## Phase 3 — Real pile GT + adaptation
- [ ] 3.1 Removal-diff capture tooling (synthetic rehearsal >=0.9 IoU per mask) + operator checklist
- [ ] 3.2 Wave-5 train: wave3 + wave4 + real sparse labels + real pile GT, embeddings on
      - floor p50 <=0.01, AUC >=0.85, pile top-3 instances >=0.5 IoU, wave-3 test IoU >=0.97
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
