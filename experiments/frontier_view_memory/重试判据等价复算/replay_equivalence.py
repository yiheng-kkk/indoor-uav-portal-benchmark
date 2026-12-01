"""Replay frozen and membership-based frontier decisions on the same measured history."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys
from time import process_time,perf_counter

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"执行源"))
import view_signature as frozen


class MembershipPlanner(frozen.ViewedMap):
    def frontier(self, steps, allowance):
        ordered = sorted((cost,cell) for cell,cost in steps.items() if 0 < cost <= allowance)
        for _,cell in ordered:
            if not self.sees_unknown(cell):
                continue
            old = self.tried.get(cell)
            if old is None or any(g in self.free_at_step or g in self.wall_at_step for g in old):
                return cell
        return None


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def decode(record):
    base=ROOT/"输入"/str(record["rank"])
    for file,sha in record["sha256"].items():
        assert digest(base/file)==sha
    receipt=json.loads((base/"summary.json").read_bytes())
    assert (receipt["house_id"],receipt["arm"])==(record["house_id"],"frontier_return")
    events=[(i,json.loads(l)) for i,l in enumerate((base/"decisions.jsonl").read_text().splitlines(),1)]
    actual=json.loads((base/"observations.json").read_bytes())
    deltas=defaultdict(lambda:(set(),set()))
    indices=[]
    for i,label in enumerate(("free","wall")):
        seen=set()
        for x,y,step,t in actual[label]:
            assert abs(t-step/120)<1e-9 and (x,y) not in seen
            seen.add((x,y))
            deltas[step][i].add((x,y))
        indices.append(seen)
    assert not indices[0]&indices[1]
    assert all(any(deltas[step]) for step in deltas)
    return receipt,events,deltas


def replay(loaded, classes, cap=None):
    receipt,events,deltas=loaded
    states=[cl() for cl in classes]
    clock=[{"update_cpu_s":0.,"select_cpu_s":0.,"record_failure_cpu_s":0.,"route_cpu_s":0.} for _ in states]
    counts={"scan_events":0,"scan_with_new_observations":0,"new_free":0,"new_wall":0,
            "no_gain_goal_arrival":0,"frontier_target":0,"no_frontier_target":0,
            "fixed_return_goal":0,"exploration_started":False,"terminal":receipt["terminal"]}
    goal=None
    active_frontier=False
    matched_scan_steps=set()
    wall_start,proc_start=perf_counter(),process_time()
    for line,e in events:
        phase = e.get("phase")
        cell = tuple(e["cell"])
        kind = e["event"]
        if kind=="exploration_begin":
            counts["exploration_started"]=True
        if kind=="scan":
            measured=deltas.get(e["step"],(set(),set()))
            counts["scan_events"]+=1
            counts["new_free"]+=len(measured[0])
            counts["new_wall"]+=len(measured[1])
            counts["scan_with_new_observations"]+=int(any(measured))
            if any(measured):
                assert e["step"] not in matched_scan_steps
                matched_scan_steps.add(e["step"])
            about_to_record = active_frontier and cell==goal and not any(measured)
            if about_to_record:
                counts["no_gain_goal_arrival"]+=1
            for planner,stats in zip(states,clock):
                now=process_time()
                got=planner.update(*measured,e["step"])
                stats["update_cpu_s"]+=process_time()-now
                assert got==(e["new_free"],e["new_wall"]),(line,e["step"],got)
                if about_to_record:
                    now=process_time()
                    planner.mark_frontier_without_gain(cell)
                    stats["record_failure_cpu_s"]+=process_time()-now
        considered = kind=="frontier_exhausted" or (kind=="target" and phase in ("frontier","return"))
        if not considered:
            continue
        goal=tuple(e["goal"]) if kind=="target" else None
        active_frontier=kind=="target" and phase=="frontier"
        fixed=kind=="target" and phase=="return"
        for planner,stats in zip(states,clock):
            start=process_time()
            parent,steps=planner.routes(cell)
            stats["route_cpu_s"]+=process_time()-start
            if fixed:
                assert goal==tuple(receipt["home_cell"])
                assert frozen.route_to(goal,parent)==[tuple(x) for x in e["route"]]
                continue
            start=process_time()
            choice=planner.frontier(steps,math.inf)
            stats["select_cpu_s"]+=process_time()-start
            assert choice==goal,(receipt["house_id"],line,e["t_s"],planner.__class__.__name__,choice,goal)
            if choice is not None:
                assert frozen.route_to(choice,parent)==[tuple(x) for x in e["route"]]
        if fixed:
            counts["fixed_return_goal"]+=1
        elif goal is None:
            counts["no_frontier_target"]+=1
        else:
            counts["frontier_target"]+=1
        if cap is not None and counts["frontier_target"]>=cap:
            break
    if cap is None:
        assert matched_scan_steps==set(deltas)
    return {"counts":counts,"total_process_cpu_s":process_time()-proc_start,
            "total_wall_s":perf_counter()-wall_start,"operations":clock}


def full(record):
    result=replay(decode(record),(frozen.ViewedMap,MembershipPlanner))
    return {"rank":record["rank"],"house_id":record["house_id"],"input_sha256":record["sha256"],**result}


def proof_counterexample():
    # The first cell used to be known free, then is forgotten.
    at_failure=((1,0),)
    later=((0,0),)
    known_after=set()
    assert at_failure!=later and not any(p in known_after for p in at_failure)
    return {"fixed_ray":[[0,0],[1,0]],"failure_map":["known_free","unknown"],
            "later_map":["unknown","unknown"],"stored_first_unknown":[[1,0]],
            "current_first_unknown":[[0,0]],"old_rule_changed":True,
            "stored_member_now_known":False,"current_sees_unknown":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=4,choices=(1,2,3,4))
    parser.add_argument("--timing",action="store_true")
    parser.add_argument("--rank",type=int,help="smoke-check one existing archive")
    args=parser.parse_args()
    m=json.loads((ROOT/"输入清单.json").read_bytes())
    assert all(digest(ROOT/"执行源"/k)==v for k,v in m["source_sha256"].items())
    assert digest(Path(__file__))==m["replay_runner_sha256"]
    assert m["source_sha256"]["view_signature.py"]=="b6c2c34851a2abd1aa763d55b8eaf03b28112c9fd52a5ccb3521cd880887b25b"
    records=m["cases"]
    counterexample=proof_counterexample()
    if args.timing:
        # Frozen ranks, fixed first 128 choices, before looking at measured runtimes.
        samples=[decode(r) for r in records if r["rank"] in (13,25)]
        classes={"frozen":frozen.ViewedMap,"membership":MembershipPlanner}
        schedule=(("frozen","membership"),("membership","frozen"),("frozen","membership"))
        results={k:[] for k in classes}
        for pair in schedule:
            for mode in pair:
                per_plan=[replay(case,(classes[mode],),cap=128) for case in samples]
                results[mode].append({
                    "counts":[r["counts"] for r in per_plan],
                    "total_process_cpu_s":sum(r["total_process_cpu_s"] for r in per_plan),
                    "total_wall_s":sum(r["total_wall_s"] for r in per_plan),
                    **{f:sum(r["operations"][0][f] for r in per_plan) for f in per_plan[0]["operations"][0]},
                })
        metrics=("total_process_cpu_s","total_wall_s","update_cpu_s","select_cpu_s","record_failure_cpu_s","route_cpu_s")
        print(json.dumps({"isolated_single_process":True,"ranks":[13,25],"selected_prefix_per_case":128,
                          "schedule":schedule,"clock_includes_function_call_overhead":True,
                          "decode_cpu_excluded_from_replay_total":True,"raw":results,
                          "medians":{k:{metric:median(t[metric] for t in v) for metric in metrics}
                                     for k,v in results.items()}},indent=2))
        return
    if args.rank is not None:
        records=[r for r in records if r["rank"]==args.rank]
        assert len(records)==1
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        rows=[]
        for output in workers.map(full,records):
            rows.append(output)
            print(output["rank"],output["counts"]["frontier_target"],file=sys.stderr,flush=True)
    fields=("scan_events","scan_with_new_observations","new_free","new_wall","no_gain_goal_arrival",
            "frontier_target","no_frontier_target","fixed_return_goal")
    counts={k:sum(x["counts"][k] for x in rows) for k in fields}
    print(json.dumps({"input_manifest_sha256":digest(ROOT/"输入清单.json"),"replayed_archives":len(rows),
                     "effective_exploration_trajectories":sum(x["counts"]["exploration_started"] for x in rows),
                     "physically_started_new_flights":0,"identical_outputs":sum(counts[k] for k in
                         ("frontier_target","no_frontier_target","fixed_return_goal")),
                     "total":counts,"counterexample":counterexample,"rows":rows},indent=2))


if __name__=="__main__":
    main()
