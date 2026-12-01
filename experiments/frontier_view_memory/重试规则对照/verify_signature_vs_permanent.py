"""Compare actual physical histories and observation sequences of two retry rules."""
import argparse
from collections import Counter, defaultdict
from itertools import zip_longest
import json
from pathlib import Path
from time import sleep

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
PAIR=("permanent","view_signature")
POSE=("step","t_s","x","y","z","qx","qy","qz","qw")


def read(path):
    return json.loads(path.read_bytes())


def raw_pair(rank, house):
    paths=[ROOT/"逐架"/rule/f"{house}__frontier_return" for rule in PAIR]
    for path in paths:
        if (path/"infrastructure_failure.json").exists() or not (path/"timing.json").exists():
            return {"rank":rank,"house_id":house,"paired_available":False}
    data = [pd.read_csv(path/"trajectory.csv.gz", usecols=POSE, float_precision="round_trip")
            .loc[:,list(POSE)].to_numpy() for path in paths]
    for pose in data:
        np.testing.assert_array_equal(pose[:,0],np.arange(len(pose)))
    minimum=min(map(len,data))
    first_poses=np.flatnonzero(np.any(data[0][:minimum]!=data[1][:minimum],axis=1))
    pose_split=int(first_poses[0]) if first_poses.size else (minimum if len(data[0])!=len(data[1]) else None)
    maps=[by_step(path/"observations.json") for path in paths]
    obs_split=next((t for t in sorted(set(maps[0])|set(maps[1])) if maps[0].get(t)!=maps[1].get(t)),None)

    decisions = [list(enumerate((json.loads(line) for line in (path/"decisions.jsonl").read_text().splitlines()),1))
                 for path in paths]
    significant=[]
    for log in decisions:
        significant.append([(number,e) for number,e in log if
            e["event"]=="frontier_exhausted" or (e["event"]=="target" and e["phase"]=="frontier")])
    def key(item):
        if item is None: return None
        _,e=item
        return e["step"],e["event"],e.get("goal"),e.get("route")
    branch=next(((a,b) for a,b in zip_longest(*significant) if key(a)!=key(b)),None)
    retry_records = scan_retries(decisions[1],maps[1])
    event=None
    if branch:
        a,b=branch
        assert a is not None and b is not None
        al,ae=a
        bl,be=b
        step=ae["step"]
        assert step==be["step"] and ae["cell"]==be["cell"]
        assert be["event"]=="target" and be["phase"]=="frontier"
        assert pose_split is None or pose_split>step
        assert obs_split is None or obs_split>step
        target=tuple(be["goal"])
        record = find_failed_scan_before(decisions[1],target,bl)
        assert record is not None
        event={"step":step,"sim_s":ae["t_s"],"prior_equal_pose_rows_including_step":step+1,
               "prior_equal_first_observation_steps":sum(t<=step for t in maps[0]),
               "prior_equal_first_observation_cells":sum(len(set(c)) for t,c in maps[0].items() if t<=step),
               "permanent":{"line":al,"event":ae},"view_signature":{"line":bl,"event":be},
               "previous_no_gain_scan":{"line":record[0],"event":record[1]},
               "actual_retry_followup":next((r for r in retry_records if r["target_line"]==bl),None)}
    else:
        assert pose_split is None and obs_split is None
    return {"rank":rank,"house_id":house,"paired_available":True,
            "whole_pose_sequence_exact":pose_split is None,
            "whole_first_observation_sequence_exact":obs_split is None,
            "pose_rows":dict(zip(PAIR,map(len,data))),
            "first_pose_difference_step":pose_split,"first_observation_difference_step":obs_split,
            "first_differing_frontier_decision":event,
            "signature_actual_revisits":retry_records,
            "signature_revisits_gained":sum(r["new_free"]+r["new_wall"]>0 for r in retry_records),
            "signature_revisits_zero":sum(r["new_free"]+r["new_wall"]==0 for r in retry_records)}


def by_step(path):
    rows=read(path)
    by=defaultdict(list)
    for kind in ("free","wall"):
        for x,y,step,t in rows[kind]:
            assert abs(step/120-t)<1e-10
            by[step].append((kind,x,y))
    return {k:sorted(v) for k,v in by.items()}


def scan_retries(lines,observations):
    failed={}
    attempts=[]
    active=None
    for line,e in lines:
        if e["event"]=="return_begin": break
        if e["event"]=="target": active=line,e,tuple(e["goal"])
        if e["event"]=="scan" and active and tuple(e["cell"])==active[2]:
            target_line,target_event,goal=active
            new_any=e["new_free"]+e["new_wall"]
            delta=observations.get(e["step"],[])
            assert (sum(v[0]=="free" for v in delta),sum(v[0]=="wall" for v in delta))==(e["new_free"],e["new_wall"])
            if goal in failed:
                attempts.append({"goal":goal,"target_line":target_line,"requested_s":target_event["t_s"],
                                 "reached_scan_line":line,"reached_s":e["t_s"],"actual_xy":e["at_actual_xy"],
                                 "new_free":e["new_free"],"new_wall":e["new_wall"],"first_observed":delta,
                                 "previous_no_gain_scan_line":failed[goal]})
            if not new_any: failed[goal]=line
            active=None
    return attempts


def find_failed_scan_before(lines,goal,until_line):
    failures=[]
    active=None
    for line,e in lines:
        if line>=until_line:break
        if e["event"]=="target":active=tuple(e["goal"])
        if e["event"]=="scan" and tuple(e["cell"])==active:
            if active==goal and not (e["new_free"]+e["new_wall"]):
                failures.append((line,e))
            active=None
    return failures[-1] if failures else None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wait",action="store_true")
    args=p.parse_args()
    manifest=read(ROOT/"户型选择清单.json")
    out=ROOT/"签名与永久机制"
    out.mkdir(exist_ok=True)
    pairs=[]
    for sel in manifest["selected"]:
        rank,house=sel["rank"],sel["house_id"]
        score_file=ROOT/"独立评分"/f"{rank:02d}_逐架.json"
        if args.wait:
            while not score_file.exists():
                if (ROOT/"中止收据.json").exists(): break
                sleep(2)
        r=raw_pair(rank,house)
        if r["paired_available"]:
            s=read(score_file)["variants"]
            truth=s["view_signature"]["behavior"]
            assert truth["retry_gained"]==r["signature_revisits_gained"]
            assert truth["retry_zero_novelty"]==r["signature_revisits_zero"]
            r["primary_outcome"]={mode:s[mode]["full_mission"] for mode in PAIR}
        (out/f"{rank:02d}.json").write_text(json.dumps(r,indent=2)+"\n")
        pairs.append(r)
        print(rank,r.get("whole_pose_sequence_exact"),r.get("signature_revisits_gained"),flush=True)
    ready=[r for r in pairs if r["paired_available"]]
    candidate=[r for r in ready if r["first_differing_frontier_decision"]]
    with_gain=[r for r in candidate if (r["first_differing_frontier_decision"]["actual_retry_followup"] or
                                      {}).get("first_observed")]
    witness=next(iter(with_gain or candidate),None)
    primary=read(ROOT/"独立评分/配对结果.json")["primary"]
    result={"registered_houses":len(pairs),"paired_originals_evaluable":len(ready),
            "whole_pose_identical":sum(r["whole_pose_sequence_exact"] for r in ready),
            "whole_first_observation_identical":sum(r["whole_first_observation_sequence_exact"] for r in ready),
            "identical_pose_and_first_observation":sum(r["whole_pose_sequence_exact"] and
                r["whole_first_observation_sequence_exact"] for r in ready),
            "first_decision_diverged":len(candidate),
            "all_divergences_have_common_physics_and_observations":True,
            "signature_actual_revisits_gained":sum(r["signature_revisits_gained"] for r in ready),
            "signature_actual_revisits_zero":sum(r["signature_revisits_zero"] for r in ready),
            "signature_revisit_actual_new_free":sum(v["new_free"] for r in ready for v in r["signature_actual_revisits"]),
            "signature_revisit_actual_new_wall":sum(v["new_wall"] for r in ready for v in r["signature_actual_revisits"]),
            "registered_primary":primary,
            "witness_selection":"first frozen rank whose first differing target is reached and yields new measurements; "
                                "if absent, first frozen differing rank",
            "illustrative_pair":witness,"cases":[{"rank":r["rank"],"house_id":r["house_id"],
                          **{k:v for k,v in r.items() if k in ("paired_available","whole_pose_sequence_exact",
                          "whole_first_observation_sequence_exact","first_pose_difference_step","first_observation_difference_step",
                          "signature_revisits_gained","signature_revisits_zero","primary_outcome")}} for r in pairs]}
    (out/"机制汇总.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
