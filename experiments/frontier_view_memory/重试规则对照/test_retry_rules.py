"""Exercise gate boundaries and replay observed inputs without starting flights."""
from pathlib import Path
from hashlib import sha256
import argparse
import itertools
import json
import math

import numpy as np

from run_rules import ARMS,load_executor,retry_map


def mark(item, site):
    if hasattr(item,"mark_frontier_without_gain"):
        item.mark_frontier_without_gain(site)
    else:
        item.tried.add(site)


def tag(item, site):
    return site in item.tried


def reachability(states, site):
    return {key:state.frontier({site:1},math.inf) for key,state in states.items()}


def test_disk():
    mode = "radius"
    module = load_executor(mode)
    m = retry_map(module,mode)()
    target = (0,0)
    # Existing observations cannot unlock. The closed boundary does.
    m.update({(1,1)},set(),1)
    mark(m,target)
    m.update({(1,1)},set(),2)
    assert tag(m,target)
    m.update({(18,1)},set(),3)
    assert tag(m,target)
    m.update(set(),{(18,0)},4)
    assert not tag(m,target)
    mark(m,target)
    m.update({(0,17)},set(),5)
    assert not tag(m,target)
    return {"existing_kept_block":True,"beyond_4_5_m_kept_block":True,
            "wall_at_4_5_m_unblocked":True,"free_inside_4_5_m_unblocked":True}


def test_walls():
    source = load_executor("global_reset")
    left = {(x,y) for x,y in itertools.product(range(-7,5),range(-6,7))}
    right = {(x,y) for x,y in itertools.product(range(7,17),range(-6,7))}
    seen = source.Laser(left|right).scan(np.array([0.,0.,1.12]))
    assert not (seen[0] & right)
    states = {mode:retry_map(load_executor(mode),mode)() for mode in ARMS}
    for v in states.values():
        v.update(*seen,1)
    assert set(reachability(states,(0,0)).values())=={None}
    return {"hidden_free":len(right),"observed_hidden_free":0,"modes_only_unchanged_gate":list(states)}


def replay(path):
    events = [json.loads(l) for l in (path/"decisions.jsonl").read_text().splitlines()]
    observations = json.loads((path/"observations.json").read_bytes())
    by_step = {}
    for i,kind in enumerate(("free","wall")):
        for x,y,step,_ in observations[kind]:
            by_step.setdefault(step,[set(),set()])[i].add((x,y))
    states = {mode:retry_map(load_executor(mode),mode)() for mode in ARMS}
    output = {}
    target = None
    for line,event in enumerate(events,1):
        if line>651: break
        cell = tuple(event["cell"])
        if event["event"]=="target":
            target = tuple(event["goal"])
            if line in (153,648):
                outputs = {key:v.frontier(v.routes(cell)[1],math.inf) for key,v in states.items()}
                assert outputs["global_reset"]==target
                assert outputs["permanent"]!=target
                assert (outputs["view_signature"]==target)==(line==648)
                if line==648:
                    assert outputs["radius"]==target
                output[line]={"t_s":event["t_s"],"raw_target":target,"output":outputs}
        elif event["event"]=="scan":
            free,wall = by_step.get(event["step"],[set(),set()])
            if line==31:
                assert all(tag(m,(7,7)) for m in states.values())
            for state in states.values():
                counts = state.update(free,wall,event["step"])
                assert counts==(event["new_free"],event["new_wall"])
                if not any(counts) and cell==target:
                    mark(state,cell)
            if line==31:
                assert not tag(states["global_reset"],(7,7))
                assert all(tag(states[m],(7,7)) for m in ("permanent","radius","view_signature"))
                output[line]={"t_s":event["t_s"],"old_target":(7,7),
                              "nearest_new_m":min(.25*math.dist(c,(7,7)) for c in free|wall),
                              "failure_record_preserved":{mode:tag(v,(7,7)) for mode,v in states.items()}}
            if line==651:
                assert len(free)==1 and not wall
                output[line]={"positive_original_actual_new_free_cell":next(iter(free)),"t_s":event["t_s"]}
    return {"source_file_sha256":{f:sha256((path/f).read_bytes()).hexdigest()
                                  for f in ("decisions.jsonl","observations.json")},
            "cases_by_raw_line":output}


def main():
    p=argparse.ArgumentParser()
    p.add_argument("real_source",type=Path)
    a=p.parse_args()
    print(json.dumps({"disk":test_disk(),"wall":test_walls(),"archived_flight":replay(a.real_source),
                      "physical_flights_started":0},indent=2,
                     default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))


if __name__=="__main__":
    main()
