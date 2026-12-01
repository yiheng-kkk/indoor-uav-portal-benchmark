"""Compare entry-confirmation rules with online occupancy-only corridor detections."""

from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import itertools
import json
from pathlib import Path
import random
from statistics import median

from benchmark import LAYOUTS, Ledger, Portal, Sensor, add, create_layout, execute, rays


ROOT = Path(__file__).resolve().parents[1]
REGIMES = {"nominal": (9, 0.), "short": (6, 0.), "short_drop": (6, .20)}
POLICIES = {"frontier": ("near", Ledger, False), "crossing": ("near_entry", None, False),
            "depth": ("near_entry", Ledger, False), "deferred": ("near_entry", Ledger, True)}
SEEDS = range(100,112)


def detect_openings(free, walls, home_x):
    """Find laterally connected free runs flanked by observed wall jambs."""
    result = []
    for s in (-1, 1):
        candidates = [home_x+s*i for i in range(2, 5)]
        support = {x: sum(a == x and (a-s, y) in free for a,y in walls) for x in candidates}
        x = max(candidates, key=lambda col: (support[col], -abs(home_x-col)))
        if support[x] < 4:
            continue
        ys = sorted(y for a,y in free if a == x and (x-s,y) in free and (x+s,y) in free)
        for _, group in itertools.groupby(enumerate(ys), lambda p: p[1]-p[0]):
            run = [y for _,y in group]
            if 3 <= len(run) <= 6 and {(x,run[0]-1),(x,run[-1]+1)} <= walls:
                result.append(Portal(tuple(((x,y),(x+s,y)) for y in run), (s,0)))
    return tuple(result)


class RangeSensor(Sensor):
    def __init__(self, scenario, radius, drop, seed):
        super().__init__(scenario, radius)
        self.drop = drop
        self.seed = seed
        self.known_free = set()
        self.known_walls = set()
        self.detected = {}

    def read(self, p):
        if p not in self.memory:
            f,w = {p},set()
            rng = random.Random(1_000_003 * self.seed + 119 * p[0] + 43 * p[1])
            for offset in self.offsets:
                if self.drop and rng.random() < self.drop:
                    continue
                for q in rays(p,add(p,offset)):
                    if q not in self.scenario.cells:
                        w.add(q)
                        break
                    f.add(q)
            self.memory[p] = f,w
        free, walls = self.memory[p]
        self.known_free.update(free)
        self.known_walls.update(walls)
        gates = detect_openings(self.known_free,self.known_walls,self.scenario.home[0])
        self.detected.update({g.key:g for g in gates})
        return free,walls,gates


class CrossingLedger(Ledger):
    def advance(self, a, b):
        super().advance(a,b)
        self.visited.update(key for key,gate in self.portals.items() if (a,b) in gate.crossing)


def fixed_observer(family, seed, regime):
    scenario = create_layout(family,seed)
    sensor = RangeSensor(scenario,*REGIMES[regime],seed)
    x,y = scenario.home
    for yy in (*range(y,28), *range(27,1,-1)):
        sensor.read((x,yy))
    labels = set(scenario.portals)
    predictions = set(sensor.detected.values())
    return {"layout":family,"seed":seed,"regime":regime,"tp":len(labels & predictions),
            "fp":len(predictions-labels),"fn":len(labels-predictions)}


def mission(task):
    family, seed, regime, policy = task
    method, ledger, defer = POLICIES[policy]
    scenario = create_layout(family,seed)
    sensor = RangeSensor(scenario,*REGIMES[regime],seed)
    output = execute(family,seed,method,sensor=sensor,ledger_type=ledger or CrossingLedger,
                     defer_entry_routes=defer)
    truth_edges = {gate.key:gate for gate in scenario.portals}
    # Classify a first inward crossing independently of the ledger. A block
    # ends at the next reverse crossing or on reaching the entry-depth target.
    runs = {key:{"crossings":0,"shallow_reversals":0} for key in truth_edges}
    traversed = {edge:(key,True) for key,gate in truth_edges.items() for edge in gate.crossing}
    traversed.update({(b,a):(key,False) for key,gate in truth_edges.items() for a,b in gate.crossing})
    crossing = set()
    reached_depth = set()
    exploration = output["path"][:round(output["explore_s"])+1]
    for a,b in zip(exploration,exploration[1:]):
        if contact := traversed.get((a,b)):
            key, direction = contact
            if direction:
                crossing.add(key)
                reached_depth.discard(key)
                runs[key]["crossings"] += 1
            elif key in crossing:
                runs[key]["shallow_reversals"] += int(key not in reached_depth)
                crossing.discard(key)
        reached_depth.update(key for key in crossing if truth_edges[key].inside(b,3))
    return {"layout":family,"seed":seed,"regime":regime,"policy":policy,
            **{k:output[k] for k in ("success","trajectory_home","entered_rooms","status","coverage_pct",
                                     "path_m","cycle_s","first_all_rooms_s","portal_detections",
                                     "portal_confirmations","duplicate_edges")},
            "crossings":sum(x["crossings"] for x in runs.values()),
            "shallow_reversals":sum(x["shallow_reversals"] for x in runs.values())}


def csv_out(path, rows):
    with path.open("w",encoding="utf-8",newline="") as f:
        write=csv.DictWriter(f,fieldnames=tuple(rows[0]))
        write.writeheader()
        write.writerows(rows)


def main():
    out=ROOT/"数据"
    cases=list(itertools.product(LAYOUTS,SEEDS,REGIMES,POLICIES))
    with ProcessPoolExecutor(max_workers=8) as pool:
        records=list(pool.map(mission,cases,chunksize=4))
    observations=[fixed_observer(*case) for case in itertools.product(LAYOUTS,SEEDS,REGIMES)]
    csv_out(out/"在线入口任务逐轮.csv",records)
    csv_out(out/"在线入口检测逐场景.csv",observations)
    blocks=[]
    for regime, policy in itertools.product(REGIMES,POLICIES):
        group=[r for r in records if r["regime"]==regime and r["policy"]==policy]
        done=[r for r in group if r["success"]]
        blocks.append({"regime":regime,"policy":policy,"n":len(group),"complete":len(done),
                       "five_entered":sum(r["entered_rooms"]==5 for r in group),
                       "coverage_median_pct":median(r["coverage_pct"] for r in group),
                       "path_median_m":median(r["path_m"] for r in group),
                       "cycle_success_median_s":median(r["cycle_s"] for r in done) if done else None,
                       "shallow_reversals":sum(r["shallow_reversals"] for r in group)})
    fixed=[{"regime":regime,**{k:sum(r[k] for r in observations if r["regime"]==regime)
                              for k in ("tp","fp","fn")}} for regime in REGIMES]
    result={"runs":len(records),"geometry_blocks":len(LAYOUTS)*len(SEEDS),
            "frozen_seeds":list(SEEDS),"fixed_observation":fixed,"aggregates":blocks,
            "source_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/"在线入口实验汇总.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
