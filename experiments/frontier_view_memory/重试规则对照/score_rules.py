"""Independently score all four arms from frozen raw records, paired by house."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from itertools import zip_longest
import json
from math import comb
from pathlib import Path
from statistics import median
import sys
from time import sleep

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from score_external import Mission,read_json

ARMS = ("global_reset","permanent","radius","view_signature")
OBJECTIVES = ("full_mission","full_without_60s_stall","full_without_30s_gap")


def digest(path):
    with path.open("rb") as stream:
        h=sha256()
        for block in iter(lambda:stream.read(1<<20),b""): h.update(block)
        return h.hexdigest()


def behavior(mission):
    events = mission.events
    outcome = Counter()
    prior_failed = set()
    route = None
    repeats = []
    for event in events:
        if event["event"]=="return_begin": break
        if event["event"]=="target":
            if route is not None:
                outcome["previous_target_preempted"]+=1
            goal=tuple(event["goal"])
            route = goal,event["t_s"],goal in prior_failed
            outcome["frontier_target_requests"]+=1
        if event["event"]=="scan" and route and tuple(event["cell"])==route[0]:
            goal,t,repeat = route
            free,wall = event["new_free"],event["new_wall"]
            gain = free+wall
            outcome["actual_frontier_arrivals"]+=1
            if repeat:
                outcome["retry_gained" if gain else "retry_zero_novelty"]+=1
                repeats.append({"goal":goal,"requested_s":t,"reached_s":event["t_s"],
                                "first_free":free,"first_wall":wall})
            if not gain:
                outcome["all_zero_novelty"]+=1
                prior_failed.add(goal)
            route = None
    return {k:outcome[k] for k in ("frontier_target_requests","previous_target_preempted",
             "actual_frontier_arrivals","retry_gained","retry_zero_novelty","all_zero_novelty")} | {
             "distinct_failed_sites":len(prior_failed),"actual_revisits":repeats}


def budgets(missions):
    records={}
    signature=missions[-1]
    for control,baseline in zip(ARMS[:-1],missions[:-1]):
        alternatives=(baseline,signature)
        if any(m is None or m.begin is None for m in alternatives):
            records[control]={"common_exploration_s":None,"common_exploration_m":None}
            continue
        t=min(float(m.t[m.cut]-m.t[m.begin]) for m in alternatives)
        d=min(m.path_m() for m in alternatives)
        names=(control,"view_signature")
        records[control]={"common_exploration_s":t,"common_exploration_m":d,
            "by_time":{mode:m.score_to(min(m.cut,m.begin+round(t*120))) for mode,m in zip(names,alternatives)},
            "by_3d_distance":{mode:m.at_distance(d) for mode,m in zip(names,alternatives)}}
    return records


def check_prefix(a,b):
    if a is None or b is None:
        return None
    def choices(m):
        return [(r["step"],r["event"],r.get("goal"),r.get("route")) for r in m.events
                if r["event"] in ("target","frontier_exhausted")]
    branch=next(((left,right) for left,right in zip_longest(choices(a),choices(b)) if left!=right),None)
    step=min((x[0] for x in branch if x is not None),default=None) if branch else None
    stop=min(len(a.xyz),len(b.xyz),step+1 if step is not None else len(a.xyz))
    assert np.array_equal(a.xyz[:stop],b.xyz[:stop])
    return {"checked_equal_xyz_samples":stop,"first_decision_step":step,"first_decision":branch}


def score_house(item,wait):
    name=item["house_id"]
    scene, truth = (ROOT/genre/f"{name}.json" for genre in ("户型","离线房区"))
    assert digest(scene)==item["scene_sha256"] and digest(truth)==item["labels_sha256"]
    scene, truth = read_json(scene),read_json(truth)
    results, missions = {}, []
    for mode in ARMS:
        path=ROOT/"逐架"/mode/f"{name}__frontier_return"
        timing=path/"timing.json"
        if wait:
            while not timing.exists():
                if (ROOT/"中止收据.json").exists(): break
                sleep(2)
        if not timing.exists() or (path/"infrastructure_failure.json").exists():
            missions.append(None)
            status="execution_error" if timing.exists() else "raw_record_missing"
            results[mode]={"terminal":status,"full_mission":False,"full_without_60s_stall":False,
                           "full_without_30s_gap":False,"penalized_duration_s":1800.,
                           "available":False}
            continue
        m=Mission(path,scene,truth)
        assert m.arm=="frontier_return" and m.summary["input_sha256"]==item["scene_sha256"]
        assert m.summary["step"] <= 216000 and not m.summary["additional_edges_started"]
        assert m.summary["seed"]==scene["seed"] and m.summary["home_cell"]==scene["home_cell"]
        obs=read_json(path/"observations.json")
        first={tuple(r[:2]):r[2] for r in obs["free"]}
        for event in m.events:
            if event["event"]!="edge_start": continue
            x,y=event["destination"]
            assert abs(x-event["cell"][0])+abs(y-event["cell"][1])==1
            assert all(first.get((x+dx,y+dy),float("inf"))<=event["step"]
                       for dx in (-1,0,1) for dy in (-1,0,1))
        scores=m.result()
        scores["full_without_30s_gap"]=bool(scores["full_mission"] and not (
                scores["exploration_progress"]["over_30_s"] or scores["home_progress"]["over_30_s"]))
        scores["penalized_duration_s"]=scores["controls_end_s"] if scores["full_mission"] else 1800.
        scores["frontier_exhausted_with_unvisited_rooms"]=bool(m.frontier_end is not None and scores["rooms_seen"]<5)
        scores["missed_regions"]=[r["region"] for r in scores["first_entries"] if r["first_occupancy_s"] is None]
        scores["available"]=True
        scores["timing"]=read_json(timing)
        scores["behavior"]=behavior(m)
        if mode=="permanent":
            assert not scores["behavior"]["retry_gained"] and not scores["behavior"]["retry_zero_novelty"]
        independent=bool(scores["rooms_seen"]==5 and m.return_at is not None and
                         scores["dwell_completed_s"] is not None and scores["first_landing_floor_contact_s"] is not None and
                         scores["dwell_completed_s"]<scores["first_landing_floor_contact_s"]<=scores["controls_end_s"]<=1800 and
                         scores["final_grounded_off"] and scores["obstacle_contact_steps"]==0)
        assert independent==scores["full_mission"]
        results[mode]=scores
        missions.append(m)
    exact_prefix={mode:check_prefix(missions[0],missions[i]) for i,mode in enumerate(ARMS) if i}
    return {"rank":item["rank"],"house_id":name,"variants":results,"budget":budgets(missions),
            "verified_common_prefix_against_global":exact_prefix}


def paired(pairs,comparison,endpoint):
    a,b=([p["variants"][mode][endpoint] for p in pairs] for mode in comparison)
    gain=sum(not x and y for x,y in zip(a,b))
    loss=sum(x and not y for x,y in zip(a,b))
    n=gain+loss
    p= min(1.,2*sum(comb(n,i) for i in range(min(gain,loss)+1))/2**n) if n else 1.
    return {"control_success":sum(a),"signature_success":sum(b),"gain":gain,"loss":loss,
            "both":sum(x and y for x,y in zip(a,b)),"neither":sum(not x and not y for x,y in zip(a,b)),
            "paired_risk_difference":(gain-loss)/len(pairs),"exact_two_sided_sign_p":p}


def report(pairs):
    counters={}
    for mode in ARMS:
        rows=[r["variants"][mode] for r in pairs]
        known=[r for r in rows if r["available"]]
        def med(field):
            raw=[r[field] for r in known if r.get(field) is not None]
            return median(raw) if raw else None
        counters[mode]={"n":len(rows),"raw_evaluable":len(known),"terminal":dict(Counter(r["terminal"] for r in rows)),
                        "endpoint":{k:sum(r[k] for r in rows) for k in OBJECTIVES},
                        "all_four_other_rooms_entered":sum(r["other_rooms_entered"]==4 for r in known),
                        "frontier_exhausted_missing_a_room":sum(r["frontier_exhausted_with_unvisited_rooms"] for r in known),
                        "observed_coverage_median":median([r["free_observed"]/r["free_denominator"] for r in known]) if known else None,
                        "obstacle_contact_runs":sum(bool(r["obstacle_contact_steps"]) for r in known),
                        "raw_medians":{k:med(k) for k in ("controls_end_s","path_3d_m","rooms_seen")},
                        "penalized_duration_s_median":median(r["penalized_duration_s"] for r in rows),
                        "runtime":{"wall_s_median":median(r["timing"]["concurrent_wall_s"] for r in known) if known else None,
                                   "cpu_s_median":median(r["timing"]["flight_process_cpu_s"] for r in known) if known else None,
                                   "target_selection_cpu_s_median":median(r["timing"]["operations"]["frontier"]["process_cpu_s"] for r in known) if known else None},
                        "behavior":{k:sum(r["behavior"][k] for r in known) for k in
                           ("all_zero_novelty","retry_zero_novelty","retry_gained","frontier_target_requests")}}
    effect={}
    for control in ARMS[:3]:
        effect[control]={k:paired(pairs,(control,"view_signature"),k) for k in OBJECTIVES}
        for key in ("by_time","by_3d_distance"):
            eligible=[r["budget"][control][key] for r in pairs if key in r["budget"][control]]
            changes=[r["view_signature"]["free_observed"]/r["view_signature"]["free_denominator"] -
                     r[control]["free_observed"]/r[control]["free_denominator"] for r in eligible]
            effect[control][key]={"paired_both_explored_n":len(changes),
                                 "paired_coverage_diff_median":median(changes) if changes else None}
    return {"planned_houses":24,"planned_flights":96,"summary":counters,
            "primary":effect["permanent"]["full_mission"],"comparison_control_by_endpoint":effect}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait",action="store_true")
    args=parser.parse_args()
    lock=read_json(ROOT/"执行冻结.json")
    for name,expected in lock["scoring_dependencies"].items():
        assert digest(ROOT.parent/name)==expected
    assert digest(Path(__file__))==lock["sha256"][Path(__file__).name]
    out=ROOT/"独立评分"
    out.mkdir(exist_ok=True)
    selection=read_json(ROOT/"户型选择清单.json")["selected"]
    all_pairs=[]
    for item in selection:
        r=score_house(item,args.wait)
        all_pairs.append(r)
        (out/f"{item['rank']:02d}_逐架.json").write_text(json.dumps(r,ensure_ascii=False,indent=2)+"\n")
        print(item["rank"],[(arm,a["terminal"],a["full_mission"]) for arm,a in r["variants"].items()],flush=True)
    (out/"配对结果.json").write_text(json.dumps(report(all_pairs),ensure_ascii=False,indent=2)+"\n")
    rows=[]
    for item in all_pairs:
        for arm,r in item["variants"].items():
            fields=("terminal","available","full_mission","full_without_60s_stall","full_without_30s_gap",
                    "rooms_seen","other_rooms_entered","frontier_exhausted_with_unvisited_rooms",
                    "free_observed","free_denominator","controls_end_s","penalized_duration_s","path_3d_m","obstacle_contact_steps")
            rows.append({"rank":item["rank"],"house_id":item["house_id"],"mode":arm,
                         **{k:r.get(k) for k in fields},
                         **{k:r.get("behavior",{}).get(k) for k in ("retry_zero_novelty","retry_gained")},
                         **{k:r.get("timing",{}).get(k) for k in ("flight_process_cpu_s","concurrent_wall_s")}})
    with (out/"九十六架.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
