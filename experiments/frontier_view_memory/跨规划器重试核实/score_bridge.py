"""Score archived missions and classify exposures to repeat decisions."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from math import comb
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from score_external import Mission

MODES=("upstream_bridge","permanent","view_signature")


def read(path):
    return json.loads(path.read_bytes())


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def behavior(path,mission):
    with gzip.open(path/"native_plans.jsonl.gz","rt") as raw:
        trace=[json.loads(line) for line in raw]
    halted=Counter()
    counts=Counter()
    primary=[]
    assigned={}
    for row in trace:
        if row["event"]=="reached_without_gain":
            counts["actual_no_gain_arrivals"]+=1
            primary.append((row["step"],tuple(row["cell"])))
            continue
        x=row["native_sorted"]
        counts["native_queries"]+=1
        assert all(a["cost"]<=b["cost"] for a,b in zip(x,x[1:]))
        if not x:
            counts["upstream_no_cluster"]+=1
        if x and not any(c["centroid_exact_grid_center"] for c in x):
            counts["all_raw_centroids_off_grid"]+=1
        if x and not x[0]["centroid_exact_grid_center"]:
            counts["top_raw_centroid_off_grid"]+=1
        if x and not x[0]["centroid_cell_reachable_safe"]:
            counts["top_raw_centroid_cell_inadmissible"]+=1
        if row["selected"] is None:
            halted[row["none_reason"]]+=1
        if row["baseline_first_previously_failed"]:
            counts["baseline_first_previously_failed_same_history"]+=1
        if row["selected_previously_failed"]:
            counts["previously_failed_site_dispatched"]+=1
        if row["selected"] is not None:
            assigned[row["step"],tuple(row["selected"])]=row
    goal=None
    selected=[]
    failures=[]
    counts["actual_retry_arrivals"]=0
    counts["retry_arrivals_new"]=0
    counts["retry_arrivals_zero"]=0
    gained=[]
    for event in mission.events:
        if event["event"]=="return_begin":
            break
        if event["event"]=="target":
            goal = tuple(event["goal"])
            row=assigned[event["step"],goal]
            selected.append((event["step"],goal))
        elif event["event"]=="scan" and tuple(event["cell"])==goal:
            new=event["new_free"]+event["new_wall"]
            if row["selected_previously_failed"]:
                counts["actual_retry_arrivals"]+=1
                counts["retry_arrivals_new" if new else "retry_arrivals_zero"]+=1
                counts["free_new_on_retry"]+=event["new_free"]
                counts["wall_new_on_retry"]+=event["new_wall"]
                if new:
                    gained.append({"target":goal,"requested_step":row["step"],"reached":event})
            if not new:
                failures.append((event["step"],goal))
            goal=None
    assert selected==list(assigned) and failures==primary
    return {"counts":dict(counts),"terminal_reasons":dict(halted),"productive_retries":gained}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=ROOT/"逐架")
    args=p.parse_args()
    lock=read(ROOT/"登记锁.json")
    for f,h in lock["scoring_dependencies"].items():
        assert pin(ROOT.parent/f)==h
    selection=read(ROOT/"户型选择清单.json")["selected"]
    ledger=[json.loads(row) for row in (args.runs/"完成.jsonl").read_text().splitlines()]
    assert len(ledger)==36 and len({(row["house_id"], row["mode"]) for row in ledger})==36
    cases=[]
    for item in selection:
        house=item["house_id"]
        scenes=[ROOT/k/f"{house}.json" for k in ("户型","离线房区")]
        assert [pin(path) for path in scenes]==[item[k] for k in ("scene_sha256","labels_sha256")]
        score={}
        for mode in MODES:
            case=args.runs/mode/(house+"__frontier_return")
            if (case/"infrastructure_failure.json").exists():
                score[mode]={"full_mission":False,"completion_eligible":False,"terminal":"execution_error"}
                continue
            mission=Mission(case,*map(read,scenes))
            s=mission.result()
            s["completion_eligible"]=True
            s["full_without_30s_gap"]=bool(s["full_mission"] and not s["exploration_progress"]["over_30_s"]
                                          and not s["home_progress"]["over_30_s"])
            s["behavior"]=behavior(case,mission)
            s["native_plans_sha256"]=pin(case/"native_plans.jsonl.gz")
            score[mode]=s
        cases.append({"rank":item["rank"],"house_id":house,"variants":score})
    summary={}
    base="upstream_bridge"
    for mode in MODES:
        records=[r["variants"][mode] for r in cases]
        transitions=Counter((c["variants"][base]["full_mission"],c["variants"][mode]["full_mission"]) for c in cases)
        improve,worsen=transitions[(False,True)],transitions[(True,False)]
        d=improve+worsen
        prob=min(1.,2*sum(comb(d,i) for i in range(min(improve,worsen)+1))/2**d) if d else 1.
        count=Counter()
        for r in records:
            count.update(r.get("behavior",{}).get("counts",{}))
        summary[mode]={"terminal_counts":dict(Counter(r["terminal"] for r in records)),
                       "closed":sum(r["full_mission"] for r in records),
                       "saw_5":sum(r.get("rooms_seen")==5 for r in records),
                       "closed_without_gt60":sum(r.get("full_without_60s_stall",False) for r in records),
                       "closed_without_gt30":sum(r.get("full_without_30s_gap",False) for r in records),
                       "gain_vs_upstream":improve,"loss_vs_upstream":worsen,"exact_two_sided_p_vs_upstream":prob,
                       "baseline_exposure_in_own_history_houses":sum(bool(
                           r.get("behavior",{}).get("counts",{}).get("baseline_first_previously_failed_same_history"))
                                                                 for r in records),
                       "actual_retry_arrival_houses":sum(bool(
                           r.get("behavior",{}).get("counts",{}).get("actual_retry_arrivals")) for r in records),
                       "behavior":dict(count)}
    (ROOT/"逐架离线评分.json").write_text(json.dumps({"n_houses":len(cases),"n_slots":36,
       "summary":summary,"cases":cases},ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
