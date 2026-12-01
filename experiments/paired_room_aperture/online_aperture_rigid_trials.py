"""Prospective Bullet missions with a range-derived opening stream."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from functools import partial
import gzip
import hashlib
from importlib.metadata import version
from itertools import product
import json
import math
from pathlib import Path
import sys

import numpy as np

import rigid_room
from benchmark import create_layout, GRID_STEP_M, LAYOUTS
from online_aperture_experiment import RangeSensor, REGIMES


SEEDS = range(112,116)
ARMS = ("frontier", "online_depth", "ideal_depth")
CONDITIONS = ("nominal", "short_drop")
BODY_BOUND = math.hypot(rigid_room.BODY_RADIUS,rigid_room.BODY_HALF_HEIGHT)


class SensedRange(RangeSensor):
    def __init__(self, scenario, _, *, condition, seed, ideal):
        super().__init__(scenario,*REGIMES[condition],seed)
        self.ideal = ideal

    def read(self,p):
        free, walls, opening = super().read(p)
        if self.ideal:
            opening = tuple(g for g in self.scenario.portals if
                            sum(a in free and b in free for a,b in g.crossing)>=2)
        return free,walls,opening


def whole_body_enters(x,y,cells):
    i,j = round(x/GRID_STEP_M), round(y/GRID_STEP_M)
    if (i,j) not in cells:
        return False
    half=GRID_STEP_M/2
    for di,dj in product((-1,0,1),repeat=2):
        col,row=i+di,j+dj
        if (col,row) in cells:
            continue
        dx=max(abs(x-col*GRID_STEP_M)-half,0.)
        dy=max(abs(y-row*GRID_STEP_M)-half,0.)
        if math.hypot(dx,dy)<=BODY_BOUND:
            return False
    return True


def evaluate(task):
    family, seed, condition, arm = task
    previous_plant,previous_sensor=rigid_room.QuadrotorPlant,rigid_room.Sensor
    rigid_room.QuadrotorPlant=partial(previous_plant,compensate_takeoff=True)
    rigid_room.Sensor=partial(SensedRange,condition=condition,seed=seed,ideal=arm=="ideal_depth")
    try:
        mode="near" if arm=="frontier" else "near_entry"
        row=rigid_room.flight((family,seed,mode,True,True,True))
    finally:
        rigid_room.QuadrotorPlant,rigid_room.Sensor=previous_plant,previous_sensor
    scenario=create_layout(family,seed)
    first={}
    travel=0.
    prior=None
    for t,x,y,z,*_,phase in row["trace"]:
        if phase=="explore":
            for k,cells in enumerate(scenario.rooms,1):
                if k not in first and whole_body_enters(x,y,cells):
                    first[k]=t
        here=(x,y,z)
        if prior is not None:
            travel+=math.dist(here,prior)
        prior=here
    td=row.get("touchdown") or {}
    landed=bool(td.get("ground_contact") and td["home_dwell_s"]>=3 and
                td["home_dwell_max_error_m"]<=.10 and td["land_error_m"]<=.10 and
                td["post_contact_motor_max_n"]<.01 and row["phase_at_exit"]=="contact")
    closed=bool(landed and len(first)==5 and not row["physical_obstacle_contact"])
    return {**row,"arm":arm,"sensor":condition,"rooms_full":len(first),"first_room_full_s":first,
            "home_landing_verified":landed,"full_closure_verified":closed,"raw_path_length_m":travel}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=8)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    tasks=list(product(LAYOUTS,SEEDS,CONDITIONS,ARMS))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows=list(pool.map(evaluate,tasks,chunksize=1))
    assert len(rows)==72
    chosen=("layout","seed","sensor","arm","rooms_full","home_landing_verified","full_closure_verified",
            "physical_status","physical_obstacle_contact","physical_sim_time_s","raw_path_length_m",
            "coverage_pct","first_room_full_s","touchdown")
    with (args.out/"在线入口刚体逐轮.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=chosen)
        writer.writeheader()
        writer.writerows({k:r.get(k) for k in chosen} for r in rows)
    with gzip.GzipFile(args.out/"在线入口刚体位姿.json.gz","wb",mtime=0) as f:
        f.write(json.dumps(rows,separators=(",",":"),allow_nan=False).encode())
    groups=[]
    for c,a in product(CONDITIONS,ARMS):
        arm=[r for r in rows if r["sensor"]==c and r["arm"]==a]
        groups.append({"sensor":c,"arm":a,"n":len(arm),
                       "closed":sum(r["full_closure_verified"] for r in arm),
                       "entered_five":sum(r["rooms_full"]==5 for r in arm),
                       "contact":sum(r["physical_obstacle_contact"] for r in arm),
                       "home_landed":sum(r["home_landing_verified"] for r in arm),
                       "outcomes":[r["physical_status"] for r in arm]})
    summary={"python":sys.version.split()[0],"bullet":version("pybullet"),
             "source_sha256":{n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                              for n in ("benchmark.py","rigid_room.py","online_aperture_experiment.py",
                                        "online_aperture_rigid_trials.py")},
             "records":len(rows),"body_bound_m":BODY_BOUND,"groups":groups}
    (args.out/"在线入口刚体汇总.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
