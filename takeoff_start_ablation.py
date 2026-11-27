"""Compare the same disturbance observer with and without takeoff feedback."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path

import rigid_room
from window_robustness import AperturePlant


def run(task):
    layout, seed, compensate_takeoff = task
    original = rigid_room.QuadrotorPlant
    rigid_room.QuadrotorPlant = partial(
        AperturePlant, opening="nominal", enforce_vertical=True,
        compensate_takeoff=compensate_takeoff,
    )
    try:
        row = rigid_room.flight((layout, seed, "near_entry", True, True, True))
    finally:
        rigid_room.QuadrotorPlant = original
    return {**row, "compensate_takeoff": compensate_takeoff}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=27)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = [
        (layout, seed, compensate_takeoff)
        for layout in rigid_room.LAYOUTS
        for seed in range(8, 26)
        for compensate_takeoff in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, tasks))
    args.out.mkdir(parents=True, exist_ok=True)
    records = [{key: value for key, value in row.items() if key != "trace"} for row in rows]
    (args.out / "records.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    with (args.out / "traces.json.gz").open("wb") as compressed:
        with gzip.GzipFile(filename="", mode="wb", fileobj=compressed, mtime=0) as f:
            f.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
    for row in records:
        print(row["layout"], row["seed"], row["compensate_takeoff"],
              row["physical_status"], row["phase_at_exit"], row["success"])


if __name__ == "__main__":
    main()
