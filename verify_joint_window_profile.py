"""Rerun the windy window profiles with both tested mechanisms enabled."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path

import rigid_room
from window_robustness import OPENINGS, AperturePlant


def run(task):
    layout, seed, opening = task
    plant = rigid_room.QuadrotorPlant
    rigid_room.QuadrotorPlant = partial(AperturePlant, opening=opening, enforce_vertical=True,
                                      compensate_takeoff=True)
    try:
        row = rigid_room.flight((layout, seed, "near_entry", True, True, True))
    finally:
        rigid_room.QuadrotorPlant = plant
    return {**row, "opening": opening, "enforce_vertical": True, "compensate_takeoff": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=27)
    args = parser.parse_args()
    cases = [(layout, seed, opening) for layout in rigid_room.LAYOUTS
             for seed in range(8, 14) for opening in OPENINGS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, cases))
    args.out.mkdir(parents=True, exist_ok=True)
    records = [{k: v for k, v in row.items() if k != "trace"} for row in rows]
    (args.out / "records.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    with (args.out / "traces.json.gz").open("wb") as compressed:
        with gzip.GzipFile(filename="", mode="wb", fileobj=compressed, mtime=0) as f:
            f.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
    for row in records:
        print(row["layout"], row["seed"], row["opening"],
              row["physical_status"], row["phase_at_exit"], row["success"])


if __name__ == "__main__":
    main()
