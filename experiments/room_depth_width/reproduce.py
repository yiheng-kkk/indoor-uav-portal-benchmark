"""Analyze the compact reference, verify the generated maps, or replay one pair."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ENGINE = HERE.parent / "paired_room_aperture"
DEPTHS = ("shallow", "deep")
RULES = ("crossing", "depth")
METRICS = ("first_closed", "third_closed", "time_s", "trace_length_m", "obstacle_contact", "exact_doors")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_reference():
    protocol = json.loads((HERE / "protocol.json").read_text())
    if digest(HERE / "reference.csv") != protocol["reference_csv_sha256"]:
        raise ValueError("Reference CSV differs from the release.")
    for name, expected in protocol["release_code_sha256"].items():
        source = HERE / name
        if not source.is_file():
            source = ENGINE / name
        if digest(source) != expected:
            raise ValueError(f"Published source differs: {name}")
    with (HERE / "reference.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    records = {}
    for row in data:
        key = row["cohort"], int(row["seed"]), row["depth"], row["width"], row["rule"]
        if key in records:
            raise ValueError(f"Duplicate attempt: {key}")
        for field in (*METRICS, "landed", "coverage_pct", "extra_door_geometries"):
            row[field] = float(row[field]) if field in ("time_s", "trace_length_m", "coverage_pct") else int(row[field])
        row["home_y_grid"] = int(row["home_y_grid"])
        for level in ("first", "third"):
            closed = not row[f"missed_{level}_rooms"] and row["landed"] and not row["obstacle_contact"]
            if int(bool(closed)) != row[f"{level}_closed"]:
                raise ValueError(f"Endpoint disagrees with recorded components: {key}")
        records[key] = row
    expected = {(cohort, seed, depth, width, rule)
                 for cohort, setup in protocol["cohorts"].items()
                 for seed, depth, width, rule in product(setup["seeds"], DEPTHS, setup["door_widths_grid"], RULES)}
    if set(records) != expected:
        raise ValueError("Attempts do not match the frozen design.")
    return protocol, records


def difference(values, samples):
    result = {"mean": mean(values), "positive": sum(x > 0 for x in values),
              "negative": sum(x < 0 for x in values), "unchanged": sum(x == 0 for x in values)}
    if samples is not None:
        result["exploratory_interval"] = None
        if max(values) != min(values):
            import numpy as np
            result["exploratory_interval"] = np.quantile(np.asarray(values)[samples].mean(axis=1), [.025, .975]).tolist()
    return result


def analyze(protocol, records, with_bootstrap):
    for cohort, setup in protocol["cohorts"].items():
        seeds = setup["seeds"]
        widths = tuple(setup["door_widths_grid"])
        samples = None
        if with_bootstrap:
            import numpy as np
            cfg = setup["bootstrap"]
            samples = np.random.default_rng(cfg["seed"]).integers(
                0, len(seeds), size=(cfg["seed_block_bootstrap_reps"], len(seeds)))
        print(f"{cohort}: {setup['attempts']} attempts in {len(seeds)} paired seed blocks")
        print("depth width rule first_closed third_closed landed contacts full_coverage exact_doors missed_third trace_classes route_classes")
        for depth, width, rule in product(DEPTHS, widths, RULES):
            rows = [records[cohort, seed, depth, width, rule] for seed in seeds]
            counts = Counter(room for r in rows for room in r["missed_third_rooms"].split(",") if room)
            routes = {r["executed_grid_route_class"] for r in rows if r["executed_grid_route_class"]}
            print(depth, width, rule,
                  *(sum(r[field] for r in rows) for field in ("first_closed", "third_closed", "landed", "obstacle_contact")),
                  sum(r["coverage_pct"] == 100 for r in rows), sum(r["exact_doors"] for r in rows),
                  json.dumps(dict(sorted(counts.items())), separators=(",", ":")),
                  len({r["pose_sequence_class"] for r in rows}),
                  len(routes) if routes else "NA")
        delta = {(seed, depth, width): {field:
                    records[cohort, seed, depth, width, "depth"][field] -
                    records[cohort, seed, depth, width, "crossing"][field] for field in METRICS}
                 for seed, depth, width in product(seeds, DEPTHS, widths)}
        effects = {f"{depth}_{width}": {field: difference(
                   [delta[seed, depth, width][field] for seed in seeds], samples) for field in METRICS}
                   for depth, width in product(DEPTHS, widths)}
        effects["depth_times_rule"] = {field: difference([
                mean(delta[seed, "deep", w][field] - delta[seed, "shallow", w][field] for w in widths)
                for seed in seeds], samples) for field in METRICS}
        if cohort == "factorial":
            effects["width_times_rule"] = {field: difference([
                mean(delta[seed, d, "wide"][field] - delta[seed, d, "narrow"][field] for d in DEPTHS)
                for seed in seeds], samples) for field in METRICS}
            effects["depth_times_width_times_rule"] = {field: difference([
                (delta[seed, "deep", "wide"][field] - delta[seed, "deep", "narrow"][field]) -
                (delta[seed, "shallow", "wide"][field] - delta[seed, "shallow", "narrow"][field])
                for seed in seeds], samples) for field in METRICS}
        print(json.dumps(effects, indent=2))
        if cohort == "transfer":
            for start in (3, 26):
                third = [sum(r["third_closed"] for r in records.values()
                             if (r["cohort"], r["depth"], r["rule"], r["home_y_grid"])
                             == (cohort, "shallow", rule, start)) for rule in RULES]
                print(f"shallow, home y={start}: {third[0]}/6 -> {third[1]}/6 third-row closures")


def engines():
    sys.path.insert(0, str(ENGINE))
    import room_depth_width_factorial as factorial
    import room_depth_width_transfer as transfer
    return factorial, transfer


def verify_geometry(protocol):
    factorial, transfer = engines()
    output = {"factorial": factorial.geometry_table(), "transfer": []}
    for seed, depth in product(transfer.SEEDS, factorial.DEPTHS):
        scene, depths = transfer.geometry(depth, transfer.MIXED, seed)
        output["transfer"].append({"seed": seed, "depth": depth, "door_width": transfer.MIXED,
                 "grid_m": factorial.benchmark.GRID_STEP_M, "home_cell": scene.home,
                 "physical_doors": [factorial.portal_json(g) for g in scene.portals],
                 "depth_cells_by_room": depths, "door_width_cells_by_room": [len(g.crossing) for g in scene.portals],
                 "door_centers": [g.key[0] for g in scene.portals], "free_cells": sorted(scene.cells),
                 "region_first": [sorted(c) for c in factorial.scoring.regions(scene, 1)],
                 "region_third": [sorted(c) for c in factorial.scoring.regions(scene, 3)]})
    for cohort, geometries in output.items():
        payload = (json.dumps(geometries, ensure_ascii=False, indent=2) + "\n").encode()
        observed = sha256(payload).hexdigest()
        expected = protocol["cohorts"][cohort]["source_geometry_sha256"]
        if observed != expected:
            raise ValueError(f"Frozen geometry mismatch for {cohort}: {observed}")
        print(f"{cohort}: {len(geometries)} generated maps match the frozen geometry digest {observed}")


def replay(record, cohort, seed, depth, width, output):
    factorial, transfer = engines()
    checks = {"first_closed": "first_row_closed", "third_closed": "third_row_closed",
              "landed": "home_landing_verified", "obstacle_contact": "physical_obstacle_contact",
              "exact_doors": "online_exact_doors_seen"}
    output.mkdir(parents=True, exist_ok=True)
    for rule in RULES:
        expected = record[cohort, seed, depth, width, rule]
        trace = output / f"{cohort}_{seed}_{depth}_{width}_{rule}.json.gz"
        if trace.exists():
            raise FileExistsError(trace)
        if cohort == "factorial":
            factorial.trial((seed, depth, width, rule, trace))
        else:
            transfer.transfer_trial((seed, depth, rule, trace))
        with gzip.open(trace, "rt") as f:
            observed = json.load(f)
        for public_name, execution_name in checks.items():
            if expected[public_name] != observed[execution_name]:
                raise ValueError(f"Replay outcome differs for {rule}: {public_name}")
        print(rule, "matched first row, third row, landing, contact and door count;",
              f"time difference {observed['physical_sim_time_s'] - expected['time_s']:.6f} s;",
              f"length difference {observed['raw_path_length_m'] - expected['trace_length_m']:.6f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("analyze", "geometry", "replay"), nargs="?", default="analyze")
    parser.add_argument("--bootstrap", action="store_true", help="include exploratory NumPy seed-block intervals")
    parser.add_argument("--cohort", choices=("factorial", "transfer"), default="factorial")
    parser.add_argument("--seed", type=int, help="defaults to the first frozen seed of the chosen cohort")
    parser.add_argument("--depth", choices=DEPTHS, default="shallow")
    parser.add_argument("--width", choices=("narrow", "wide", "mixed"))
    parser.add_argument("--out", type=Path, help="retain generated traces in this directory")
    args = parser.parse_args()
    protocol, records = load_reference()
    if args.command == "analyze":
        analyze(protocol, records, args.bootstrap)
    elif args.command == "geometry":
        verify_geometry(protocol)
    else:
        setup = protocol["cohorts"][args.cohort]
        seed = args.seed if args.seed is not None else setup["seeds"][0]
        width = args.width or next(iter(setup["door_widths_grid"]))
        if seed not in setup["seeds"] or width not in setup["door_widths_grid"]:
            parser.error("seed and width must be part of the selected frozen cohort")
        if args.out is None:
            with TemporaryDirectory() as work:
                replay(records, args.cohort, seed, args.depth, width, Path(work))
        else:
            replay(records, args.cohort, seed, args.depth, width, args.out)


if __name__ == "__main__":
    main()
