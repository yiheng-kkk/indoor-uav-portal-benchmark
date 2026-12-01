"""Held-out transfer of the room-depth contrast with mixed door widths and both starts."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import gzip
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import random
from statistics import mean
from time import monotonic
from unittest.mock import patch

import numpy as np

import room_depth_width_factorial as frozen
import room_depth_width_effects as effects


SEEDS = tuple(range(2026120223, 2026120235))
SOURCE_LIST = (*frozen.SOURCES, Path(__file__).name)
SOURCE_ROOT = Path(__file__).resolve().parent
CELLS = tuple(product(frozen.DEPTHS, frozen.RULES))
MIXED = "mixed"


def geometry(depth, width, seed):
    assert width == MIXED
    index = SEEDS.index(seed)
    rng = random.Random(seed)
    base = tuple(rng.randint(5, 7) for _ in frozen.BANDS)
    depths = tuple(value + frozen.DEPTHS[depth] for value in base)
    narrow = set(rng.sample(list(range(len(frozen.BANDS))), 2 + (index//2) % 2))
    widths = tuple(3 if i in narrow else 5 for i in range(len(frozen.BANDS)))
    home = (18, 3 if index % 2 == 0 else 26)
    cells = frozen.benchmark.square((16,2), (20,27))
    regions, doors = [], []
    for d, width_cells, (low, high, side) in zip(depths, widths, frozen.BANDS):
        half = width_cells // 2
        y = rng.randint(low+half, high-half)
        x = 15 if side < 0 else 21
        x0, x1 = sorted((x+side,x+d*side))
        room = frozen.benchmark.square((x0, low), (x1, high))
        door = frozen.benchmark.Portal(tuple(((x,j), (x+side,j)) for j in range(y-half,y+half+1)),
                                       (side,0))
        cells.update(room)
        cells.update(a for a,_ in door.crossing)
        regions.append(frozenset(p for p in room if (p[0]-x)*side>=3))
        doors.append(door)
    return frozen.benchmark.Scenario(cells,tuple(regions),tuple(doors),home), depths


def source_hashes():
    return {name:frozen.digest(SOURCE_ROOT/name) for name in SOURCE_LIST}


def freeze(out):
    parent = out.parent/"冻结.json"
    prior = json.loads(parent.read_text())
    assert not set(SEEDS)&set(prior["seed_blocks"])
    for row in prior["previous_room_result_seed_audit"].values():
        assert not set(SEEDS)&set(row["seeds"])
    assert prior["source_sha256"] == frozen.source_hashes()
    output_file = out/"冻结.json"
    if output_file.exists():
        raise FileExistsError(output_file)
    layouts = []
    for seed, depth in product(SEEDS, frozen.DEPTHS):
        scene, depths = geometry(depth,MIXED,seed)
        doors = [frozen.portal_json(g) for g in scene.portals]
        layouts.append({"seed":seed,"depth":depth,"door_width":MIXED,"grid_m":frozen.benchmark.GRID_STEP_M,
                        "home_cell":scene.home,"physical_doors":doors,"depth_cells_by_room":depths,
                        "door_width_cells_by_room":[len(g.crossing) for g in scene.portals],
                        "door_centers":[g.key[0] for g in scene.portals],"free_cells":sorted(scene.cells),
                        "region_first":[sorted(c) for c in frozen.scoring.regions(scene,1)],
                        "region_third":[sorted(c) for c in frozen.scoring.regions(scene,3)]})
    sh = [r for r in layouts if r["depth"]=="shallow"]
    assert len({tuple(r["depth_cells_by_room"]) for r in sh})==12
    strata = Counter((r["home_cell"][1], r["door_width_cells_by_room"].count(3)) for r in sh)
    assert set(strata.values())=={3} and len(strata)==4
    geoms = out/"冻结几何.json"
    frozen.write_json(geoms,layouts)
    frozen.write_json(output_file,{"first_frozen_utc":datetime.now(timezone.utc).isoformat(),
        "seed_blocks":SEEDS,"n":len(SEEDS)*len(CELLS),"parent_frozen_sha256":frozen.digest(parent),
        "geometry_sha256":frozen.digest(geoms),"protocol_sha256":frozen.digest(out/"冻结协议.md"),
        "source_sha256":source_hashes(),"primary":prior["endpoint_primary"],
        "secondary":prior["endpoints_secondary"],"depth_contrast":"deep is paired shallow plus four cells",
        "width_placement":"mixed within each map, fixed across the four trials of each seed",
        "door_center_sampling":"integer uniform within each band's admissible inclusive range",
        "home_by_seed_index":"south when even, north when odd, six per side",
        "narrow_count_by_seed_index":"two plus floor(index/2) mod two",
        "plant_wind_seed":"equal to the held-out seed; shared within its paired block",
        "uncertainty":{**prior["uncertainty"],"seed":2026120278}})


class DocumentedEdges(frozen.AllDoorPlant):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.executed_edges = []

    def move(self, origin, target, exploring):
        result = super().move(origin,target,exploring)
        self.executed_edges.append((tuple(origin),tuple(target),exploring))
        return result

    def metrics(self):
        return {**super().metrics(),"executed_grid_edges":self.executed_edges}


def transfer_trial(task):
    seed, depth, rule, raw_file = task
    with patch.multiple(frozen, geometry=geometry, PLANT_SEED=seed, AllDoorPlant=DocumentedEdges):
        return frozen.trial((seed,depth,MIXED,rule,raw_file))


def run(out, workers):
    plan = json.loads((out/"冻结.json").read_text())
    assert plan["source_sha256"]==source_hashes() and tuple(plan["seed_blocks"])==SEEDS
    assert plan["geometry_sha256"]==frozen.digest(out/"冻结几何.json")
    assert plan["protocol_sha256"]==frozen.digest(out/"冻结协议.md")
    assert plan["parent_frozen_sha256"]==frozen.digest(out.parent/"冻结.json")
    raw = out/"原始架次"
    raw.mkdir(exist_ok=True)
    if not (out/"真值隔离核验.json").exists():
        with patch.multiple(frozen, geometry=geometry, SEEDS=SEEDS, WIDTHS={MIXED:None}):
            frozen.truth_label_isolation(out)
    tasks = [(seed,depth,rule,raw/f"{seed}_{depth}_{rule}.json.gz")
             for seed,(depth,rule) in product(SEEDS,CELLS)]
    todo = [task for task in tasks if not task[-1].exists()]
    start = monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(transfer_trial,todo,chunksize=1):
            pass
    frozen.write_json(out/"执行收据.json",{"platform":platform.platform(),"python":platform.python_version(),
        "numpy":version("numpy"),"pybullet":version("pybullet"),"workers":workers,
        "run_seconds_excluding_truth_check":monotonic()-start, "scheduled":len(tasks),
        "executed_in_this_invocation":len(todo),"raw_sha256":{p.name:frozen.digest(p) for *_,p in tasks}})


def canonical_digest(value):
    return frozen.sha256(json.dumps(value,separators=(",",":")).encode()).hexdigest()


def read_results(out, execution):
    for name, sha in execution["raw_sha256"].items():
        path = out/"原始架次"/name
        assert frozen.digest(path)==sha
        with gzip.open(path,"rt") as f:
            row = json.load(f)
        reached = {depth:sorted(int(i) for i in row[f"physical_first_{depth}_row_s"]) for depth in ("first","third")}
        yield {"seed":row["seed"],"depth":row["geometry_depth"],"rule":row["arm"],
               **{m:row[m] for m in effects.METRICS},
               "first_rooms_missed":[i for i in range(1,6) if i not in reached["first"]],
               "third_rooms_missed":[i for i in range(1,6) if i not in reached["third"]],
               "first_entry_count":row["first_entry_count"],"third_entry_count":row["third_entry_count"],
               "home_landing_verified":row["home_landing_verified"],"physical_status":row["physical_status"],
               "coverage_pct":row.get("coverage_pct"),"extra_openings":row["online_extra_segment_geometries"],
               "physical_pose_samples":len(row["native_pose"]),
               "physical_pose_sha256":canonical_digest(row["native_pose"]),
               "executed_grid_edges_sha256":canonical_digest(row["executed_grid_edges"]),
               "executed_grid_edge_count":len(row["executed_grid_edges"])}


def summarize(out):
    plan = json.loads((out/"冻结.json").read_text())
    execution = json.loads((out/"执行收据.json").read_text())
    labels = json.loads((out/"真值隔离核验.json").read_text())
    geoms = json.loads((out/"冻结几何.json").read_text())
    all_rows = list(read_results(out,execution))
    rows = {(r["seed"],r["depth"],r["rule"]):r for r in all_rows}
    expected = {(seed,depth,rule) for seed,(depth,rule) in product(SEEDS,CELLS)}
    assert set(rows)==expected and len(rows)==len(labels)==len(all_rows)==plan["n"]
    geometry_index = {(row["seed"],row["depth"]):row for row in geoms}
    data = [{**r,"start": "south" if geometry_index[r["seed"],r["depth"]]["home_cell"][1]==3 else "north",
             "door_width_cells_by_room":geometry_index[r["seed"],r["depth"]]["door_width_cells_by_room"]}
            for r in all_rows]
    effects.csv_output(out/"逐架.csv",data)
    pairs = []
    for seed,depth in product(SEEDS,frozen.DEPTHS):
        crossing, deep = (rows[seed,depth,rule] for rule in frozen.RULES)
        pairs.append({"seed":seed,"depth":depth,
                      **{f"{m}_{arm}":r[m] for m in effects.METRICS
                         for arm,r in zip(frozen.RULES,(crossing,deep))},
                      **{f"diff_{m}":float(deep[m])-float(crossing[m]) for m in effects.METRICS}})
    effects.csv_output(out/"配对逐种子.csv",pairs)
    cfg = plan["uncertainty"]
    bootstrap = np.random.default_rng(cfg["seed"]).integers(0,len(SEEDS),
                                          size=(cfg["seed_block_bootstrap_reps"],len(SEEDS)))
    groups = []
    for depth,rule in CELLS:
        g = [rows[seed,depth,rule] for seed in SEEDS]
        groups.append({"depth":depth,"rule":rule,"n":len(g),
                       "first_row_closed":sum(r["first_row_closed"] for r in g),
                       "third_row_closed":sum(r["third_row_closed"] for r in g),
                       "home_landed":sum(r["home_landing_verified"] for r in g),
                       "contact":sum(r["physical_obstacle_contact"] for r in g),
                       "full_free_coverage":sum(r["coverage_pct"]==100 for r in g),
                       "time_mean_s":mean(r["physical_sim_time_s"] for r in g),
                       "length_mean_m":mean(r["raw_path_length_m"] for r in g),
                       "truth_doors_exact":sum(r["online_exact_doors_seen"] for r in g),
                       "extra_geometry":sum(r["extra_openings"] for r in g),
                       "unique_full_precision_traces":len({r["physical_pose_sha256"] for r in g}),
                       "unique_executed_grid_routes":len({r["executed_grid_edges_sha256"] for r in g}),
                       "first_missed_by_room":dict(Counter(i for r in g for i in r["first_rooms_missed"])),
                       "third_missed_by_room":dict(Counter(i for r in g for i in r["third_rooms_missed"])),
                       "outcomes":dict(Counter(r["physical_status"] for r in g))})
    by_depth = {d:{m:effects.simple_summary([r[f"diff_{m}"] for r in pairs if r["depth"]==d],bootstrap)
                   for m in effects.METRICS} for d in frozen.DEPTHS}
    pair = {(r["seed"],r["depth"]):r for r in pairs}
    interaction = {m:effects.simple_summary([pair[seed,"deep"][f"diff_{m}"]-pair[seed,"shallow"][f"diff_{m}"]
                                            for seed in SEEDS],bootstrap) for m in effects.METRICS}
    frozen.write_json(out/"汇总.json",{"planned":plan["n"],"records":len(rows),
        "n_seed_blocks":len(SEEDS),"matched_depth_pairs":len(pairs),
        "true_label_redaction_checks":len(labels),"groups":groups,"paired_by_depth":by_depth,
        "depth_times_rule_deep_minus_shallow":interaction})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","run","summarize"))
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--workers",type=int,choices=(2,3,4),default=4)
    args = parser.parse_args()
    if args.phase=="freeze":
        freeze(args.out)
    elif args.phase=="run":
        run(args.out,args.workers)
    else:
        summarize(args.out)


if __name__=="__main__":
    main()
