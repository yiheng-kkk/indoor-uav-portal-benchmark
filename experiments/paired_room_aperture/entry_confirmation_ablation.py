"""Rigid-body confirmation ablation with a first-row primary endpoint."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path

import rigid_room
from benchmark import LAYOUTS, Ledger, create_layout
from online_aperture_experiment import CrossingLedger
from online_aperture_rigid_trials import CONDITIONS, evaluate
from room_depth_sensitivity import regions, score


SEEDS = range(168, 174)
ARMS = {"crossing": CrossingLedger, "depth": Ledger}


def trial(task):
    layout, seed, sensor, rule = task
    original_execute = rigid_room.execute
    rigid_room.execute = partial(original_execute, ledger_type=ARMS[rule])
    try:
        result = evaluate((layout, seed, sensor, "online_depth"))
    finally:
        rigid_room.execute = original_execute

    early, complete = score(result, 1, tuple(regions(create_layout(layout, seed), 1)))
    return {
        **result, "arm": rule, "entered_first_row": early,
        "first_row_closure": complete, "three_row_closure": result["full_closure_verified"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tasks = list(product(LAYOUTS, SEEDS, CONDITIONS, ARMS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(trial, tasks, chunksize=1))
    assert len(rows) == 72
    with gzip.GzipFile(args.out / "刚体确认消融位姿.json.gz", "wb", mtime=0) as out:
        out.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
    keys = ("layout", "seed", "sensor", "arm", "physical_status",
            "physical_sim_time_s", "physical_obstacle_contact", "home_landing_verified",
            "raw_path_length_m", "coverage_pct", "entered_first_row", "first_room_full_s",
            "first_row_closure", "three_row_closure")
    csv_path = args.out / "刚体确认消融逐轮.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    pairs = {(r["layout"], r["seed"], r["sensor"], r["arm"]): r for r in rows}
    summary = {
        "bullet": version("pybullet"),
        "independent_layouts": len(LAYOUTS) * len(SEEDS),
        "records": len(rows),
        "source_sha256": {name: sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                          for name in (Path(__file__).name, "benchmark.py", "rigid_room.py",
                                       "online_aperture_experiment.py", "online_aperture_rigid_trials.py",
                                       "room_depth_sensitivity.py")},
        "csv_sha256": sha256(csv_path.read_bytes()).hexdigest(),
        "groups": [],
        "paired": [],
    }
    for family, arm in product(LAYOUTS, ARMS):
        group = [r for r in rows if (r["layout"], r["arm"]) == (family, arm)]
        summary["groups"].append({"layout": family, "arm": arm, "n": len(group),
                                  "first_row": sum(r["first_row_closure"] for r in group),
                                  "third_row": sum(r["three_row_closure"] for r in group),
                                  "contacts": sum(r["physical_obstacle_contact"] for r in group),
                                  "status": dict(Counter(r["physical_status"] for r in group))})
    for endpoint in ("first_row_closure", "three_row_closure"):
        by_family = {family: Counter() for family in LAYOUTS}
        for family, seed, sensor in product(LAYOUTS, SEEDS, CONDITIONS):
            prior = pairs[family, seed, sensor, "crossing"][endpoint]
            depth = pairs[family, seed, sensor, "depth"][endpoint]
            by_family[family]["improved" if depth > prior else "worse" if depth < prior else "same"] += 1
        summary["paired"].append({"endpoint": endpoint, "by_layout": by_family})
    (args.out / "刚体确认消融汇总.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
