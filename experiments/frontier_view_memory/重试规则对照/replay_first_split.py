"""Replay a fixed pair's common measured inputs into the two frozen target selectors."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from run_rules import load_executor, retry_map

ROOT=Path(__file__).resolve().parent


def read_events(folder):
    return [(line,json.loads(text)) for line,text in enumerate(
        (folder/"decisions.jsonl").read_text().splitlines(),1)]


def choices(log):
    return [(line,event) for line,event in log if event["event"]=="frontier_exhausted" or
            (event["event"]=="target" and event["phase"]=="frontier")]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("rank",type=int)
    args=p.parse_args()
    selected=json.loads((ROOT/"户型选择清单.json").read_bytes())["selected"]
    house = next(x["house_id"] for x in selected if x["rank"]==args.rank)
    modes = ("permanent","view_signature")
    paths=[ROOT/"逐架"/m/f"{house}__frontier_return" for m in modes]
    logs=list(map(read_events,paths))
    planned=list(map(choices,logs))
    split_a,split_b=next((a,b) for a,b in zip(*planned) if a[1].get("goal")!=b[1].get("goal"))
    line_b,event_b=split_b
    target=tuple(event_b["goal"])
    maps = defaultdict(lambda:[set(),set()])
    measured=json.loads((paths[1]/"observations.json").read_bytes())
    for i, label in enumerate(("free","wall")):
        for x,y,step,_ in measured[label]:
            maps[step][i].add((x,y))
    # All scans before the branch are the same data for both policy objects.
    states=[retry_map(load_executor(mode),mode)() for mode in modes]
    last=None
    active=None
    changes=[]
    for line,e in logs[1]:
        if line==line_b:
            break
        if e["event"]=="target":
            active=tuple(e["goal"])
        if e["event"]=="scan":
            delta=maps[e["step"]]
            for m in states:
                assert m.update(*delta,e["step"])==(e["new_free"],e["new_wall"])
            if last and (actual:=sorted(states[1].unknown_signature(target))) != last["latest_signature"]:
                last["latest_signature"]=actual
                changes.append({"observed_at_line":line,"observed_at_s":e["t_s"],
                                "first_new_free_cells":sorted(delta[0]),"first_new_wall_cells":sorted(delta[1]),
                                "signature_after_this_scan":actual})
            if tuple(e["cell"])==active:
                if not (e["new_free"]+e["new_wall"]):
                    states[0].tried.add(active)
                    states[1].mark_frontier_without_gain(active)
                    if active==target:
                        original=sorted(states[1].tried[target])
                        last={"line":line,"t_s":e["t_s"],"actual_xy":e["at_actual_xy"],
                              "recorded_signature":original,"latest_signature":original}
                        changes=[]
                active=None
    current=tuple(event_b["cell"])
    eligible=[m.frontier(m.routes(current)[1],math.inf) for m in states]
    assert [tuple(out[1]["goal"]) if "goal" in out[1] else None for out in (split_a,split_b)]==eligible
    assert last and target in states[0].tried
    assert last["recorded_signature"]!=last["latest_signature"] and changes
    result={"rank":args.rank,"house_id":house,"original_raw_inputs":{mode:{
                name:sha(path/name) for name in ("decisions.jsonl","observations.json")
            } for mode,path in zip(modes,paths)},
            "first_no_gain":last,"changes_after_no_gain":changes,"target_grid_cell":target,
            "first_split_s":event_b["t_s"],"first_split_logs":dict(zip(modes,(split_a,split_b))),
            "replayed_goal_outputs":dict(zip(modes,eligible)),"no_new_flight":True}
    print(json.dumps(result,indent=2,default=lambda item:item.item() if isinstance(item,np.generic) else str(item)))


if __name__=="__main__":
    main()
