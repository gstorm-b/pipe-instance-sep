# pipe-instance-sep

Trainable instance separation for bin-picking point clouds. Standalone rework
of the parent project's voting stage: center-offset voting merges touching or
neighbouring pipes on real stereo (Basler SGM) clouds, and this project
replaces that stage with embedding-based clustering that must work on real
piles within a 1-second production budget.

Parent project: `6d-pose-estimation` (branch `sim-to-real-instance-seg`) -
supplies datasets, real captures, checkpoints, and the evaluation harness.
Set its location in `config.yaml: parent_repo`.

## Why this project exists (one paragraph)

The parent's semantic head transfers to real data (SGM stereo simulation +
a small real pseudo-label set closed that gap), but the center-voting head
merges adjacent elongated parts under every training recipe tried: votes to a
139 mm pipe's centroid carry +/-10-20 mm noise on real ripple while
neighbouring pipes lie 40-60 mm apart, so vote clouds overlap. The model
already ships an 8-D embedding head with a fully implemented discriminative
pull/push loss that has **never been trained** (`embedding_weight: 0`
everywhere). Activating it is Phase 1; the full staged plan with gates and
fall-backs is in [tasks/plan.md](tasks/plan.md).

## Layout

```
config.yaml     parent repo location, inherited paths, frozen baselines, perf budget
tasks/          plan.md (phased plan + gates), todo.md (checklist + standing rules)
src/models/     PointNet++ backbone + instance model (semantic/offset/embedding heads)
src/training/   discriminative embedding loss, checkpoint io
src/inference/  clustering stages (voting today; embedding/fusion built here)
scripts/        smoke_forward.py (scaffold check); run_gates.py arrives with Task 0.2
tests/          scaffold + clustering unit tests
configs/        training configs per experiment tag
reports/        one JSON per gate run (run_gates.py output)
experiments/    training runs (gitignored)
```

## Quick start

```bash
# Environment: same as the parent (torch 2.12+cu126, pytorch3d, open3d,
# scikit-learn, scipy). See requirements.txt.

# Verify the scaffold against the parent's assets:
python scripts/smoke_forward.py     # loads wave-3 checkpoint, forwards one wave-4 sample
pytest -q                            # model forward, embedding loss, clustering tests
```

## Standing rules

- Every gate includes real frames (`real-data/bending_real` in the parent);
  synthetic-only wins advance nothing.
- Always train on the full mix with a >= 50% wave-3 (raycast) anchor - an
  SGM-only fine-tune collapsed catastrophically in the parent's wave-4 pilot.
- Perf budget: separation stage <= 1 s in production; dev-box proxy <= 1.5 s
  total with clustering <= 300 ms at 16k points.
- Scope: `bending_pipe` only until Checkpoint 3; `curve`/`long` onboard after.

See [tasks/todo.md](tasks/todo.md) for the current checklist.
