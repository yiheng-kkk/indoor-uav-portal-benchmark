"""No-flight checks: same input separates histories, walls remain, a real reopening cannot reset twice."""
import itertools
import json
import math
from pathlib import Path

import numpy as np

from bridge_policy import UpstreamSearch,common
from footprint import Footprint,known_free_short_chord
from history_gate import MODES,history_planner

ROOT=Path(__file__).resolve().parent


def stage(mode,native):
    raw,meta=[],[]
    visit=Footprint(meta.append)
    plan=history_planner(mode,native,visit,raw.append,meta.append)()
    return visit,plan,raw,meta


def identical_input(n):
    corridor=set(itertools.product(range(4,14),range(3,16)))
    room=set(itertools.product(range(14,25),range(5,14)))
    current=(8,9)
    actual_xy=(2.,2.25)
    observed=common.Laser(corridor|room).scan(np.array([*actual_xy,1.12]))
    assert not n.search(*observed,current)
    output={}
    for mode in MODES:
        trial,policy,raw,meta=stage(mode,n)
        for t,xy in ((12,(1.25,2.)),(24,(1.5,2.)),(36,actual_xy)):
            trial.nav_state(t,xy,True)
            trial.sample_latest("test_received_pos")
        policy.update(*observed,36)
        goal=policy.frontier(policy.routes(current)[1],math.inf)
        gate=next(x for x in meta if x["event"]=="history_gate")
        output[mode]={"goal":goal,"gate":gate,"snapshot":meta[-1]["uncovered_count"],
                      "native":raw[-1],"sample_records":sum(x["event"]=="visit_sample" for x in meta)}
    assert output["retain"]["goal"]!=output["reset"]["goal"]
    assert output["retain"]["native"]==output["reset"]["native"]
    assert output["retain"]["gate"]["active_samples_after"]==3
    assert output["reset"]["gate"]["active_samples_after"]==1
    assert all(p["sample_records"]==3 for p in output.values())
    return output


def wall_and_corner():
    free={(x,y) for x,y in itertools.product(range(-1,5),range(-1,5))}
    assert known_free_short_chord((.75,0.),(0,0),free)
    assert not known_free_short_chord((.75,0.),(0,0),free-{(2,0)})
    assert not known_free_short_chord((.5,.5),(0,0),free-{(1,0)})
    return {"wall_blocks_euclidean_radius":True,"closed_corner_touch_blocks":True}


def replay_actual_reopen(n):
    example=json.loads((ROOT/"重开原件快照.json").read_bytes())
    out={}
    for mode in MODES:
        visit,policy,raw,meta=stage(mode,n)
        sample_steps=[]
        original=example["states"][0]
        for snap in example["states"]:
            step=snap["step"]
            pos=snap["actual_xy"]
            if snap==original:
                visit.nav_state(step-12,(pos[0]-.05,pos[1]),True)
                visit.sample_latest("fixture_earlier_control")
            visit.nav_state(step,pos,True)
            visit.sample_latest("query")
            current=tuple(snap["current"])
            policy.update(set(map(tuple,snap["free"])),set(map(tuple,snap["wall"])),step)
            visit_before=visit.sample_count
            policy.frontier(policy.routes(current)[1],math.inf)
            assert len(raw[-1]["native_sorted"])==snap["native_cluster_count"]
            sample_steps.append({"step":step,"native_cluster_count":len(raw[-1]["native_sorted"]),
                                 "sample_count_before":visit_before,"sample_count_after":visit.sample_count})
        events=[r for r in meta if r["event"]=="history_gate"]
        assert len(events)==1
        assert events[0]["step"]==original["step"]
        assert sum(r["event"]=="resume_core" for r in meta)==1
        assert sample_steps[-1]["sample_count_before"]==sample_steps[-1]["sample_count_after"]
        assert sample_steps[-1]["sample_count_after"]>=3
        assert sample_steps[0]["sample_count_before"]-sample_steps[0]["sample_count_after"]==(mode=="reset")
        out[mode]={"history_gate":events,"replayed_native_returns":sample_steps}
    return {"source_rank":example["rank"],"source_hashes":example["archive_checksums"],"modes":out}


def main():
    n=UpstreamSearch()
    print(json.dumps({"recorded_flights_started":0,"same_input_historical_difference":identical_input(n),
        "wall_and_corner":wall_and_corner(),"real_upstream_reopening_replay":replay_actual_reopen(n)},
        ensure_ascii=False,indent=2,default=lambda a:a.item() if isinstance(a,np.generic) else str(a)))


if __name__=="__main__":
    main()
