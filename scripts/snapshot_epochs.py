"""Per-epoch checkpoint snapshots for a running training experiment.

The parent training script only keeps best.pt (min val_total - dominated by
the embedding term) and last.pt. Floor calibration peaks in EARLY epochs, so
wave-5 selection needs every epoch. This watcher polls metrics.json (written
after last.pt each epoch) and copies last.pt -> checkpoints/epoch_NN.pt.

    python scripts/snapshot_epochs.py --experiment <dir> [--until 20]

Run it in the background alongside training; it exits when `--until` epochs
have been captured or the metrics file stops advancing for --stale-min.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--until", type=int, default=20, help="Stop after this many epochs.")
    parser.add_argument("--poll-s", type=float, default=30.0)
    parser.add_argument("--stale-min", type=float, default=90.0,
                        help="Exit if no new epoch for this many minutes (training died).")
    args = parser.parse_args()

    experiment = Path(args.experiment)
    metrics_path = experiment / "metrics.json"
    last_pt = experiment / "checkpoints" / "last.pt"
    captured: set[int] = set()
    for existing in (experiment / "checkpoints").glob("epoch_*.pt"):
        captured.add(int(existing.stem.split("_")[1]))
    last_advance = time.time()
    seen_epochs = len(captured)

    while True:
        if metrics_path.exists():
            try:
                history = json.loads(metrics_path.read_text(encoding="utf-8"))
                epoch = int(history[-1]["epoch"])
            except Exception:  # noqa: BLE001 - mid-write; retry next poll
                epoch = seen_epochs
            if epoch > seen_epochs:
                seen_epochs = epoch
                last_advance = time.time()
            # metrics.json is written AFTER last.pt in the parent loop, so at
            # this point last.pt holds exactly this epoch's weights.
            if epoch not in captured and last_pt.exists():
                target = experiment / "checkpoints" / f"epoch_{epoch:02d}.pt"
                shutil.copy2(last_pt, target)
                captured.add(epoch)
                print(f"[snapshot] epoch {epoch} -> {target.name}", flush=True)
            if epoch >= args.until:
                print(f"[snapshot] done: {len(captured)} epochs captured", flush=True)
                return 0
        if (time.time() - last_advance) > args.stale_min * 60:
            print(f"[snapshot] stale for {args.stale_min} min - exiting "
                  f"({len(captured)} epochs captured)", flush=True)
            return 1
        time.sleep(args.poll_s)


if __name__ == "__main__":
    raise SystemExit(main())
