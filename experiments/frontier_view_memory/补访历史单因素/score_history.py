"""Independently score matched elapsed penalty time and the actual-history switch."""
from collections import Counter
from itertools import zip_longest
import csv
import json
import math
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import binomtest

from score_footprint import (ALTITUDE, digest, equal_budgets, hash_cells,
                             independent_cover, load_lines, mission_for, observed_los, read)

ROOT=Path(__file__).resolve().parent
MODES=("retain","reset")
STOP_STEP=216000


def physical_keys(m):
    return ((r["step"],r["event"],r.get("phase"),r.get("goal"),r.get("route"))
            for r in m.events if r["event"] in ("target","frontier_exhausted"))


def first_difference(a,b):
    if a is None or b is None:
        return None
    first=next(((x,y) for x,y in zip_longest(physical_keys(a),physical_keys(b)) if x!=y),None)
    step=min((x[0] for x in first if x is not None),default=None) if first else None
    end=min(len(a.xyz),len(b.xyz)) if step is None else step+1
    assert np.array_equal(a.xyz[:end],b.xyz[:end])
    observations=[read(m.path/"observations.json") for m in (a,b)]
    assert all([r for r in observations[0][k] if r[2]<end]==
               [r for r in observations[1][k] if r[2]<end] for k in ("free","wall"))
    if first is None:
        assert len(a.xyz)==len(b.xyz)
    return {"time_s":None if step is None else step/120,"equal_xyz_rows":end,
            "equal_observation_history":True,"first_decision_pair":first}


def inspect(m,mode):
    events=load_lines(m.path/"footprint.jsonl.gz")
    native=load_lines(m.path/"native_plans.jsonl.gz")
    actual=read(m.path/"observations.json")
    gate=[r for r in events if r["event"]=="history_gate"]
    query=[r for r in events if r["event"]=="footprint_query"]
    samples=[(r["step"],tuple(r["xy"])) for r in events if r["event"]=="visit_sample"]
    empty=[r for r in native if r.get("none_reason")=="upstream_no_frontier"]
    assert len(gate)<=1 and len(gate)==bool(empty)
    start=gate[0]["step"] if gate else None
    assert not query or query[0]["step"]==start==empty[0]["step"]
    if m.begin is not None:
        scheduled={m.begin} | {i for i in range(m.begin+1,m.cut+1) if i%12==0 and m.phase[i]=="frontier"}
        scheduled.update(r["step"] for r in native if r["event"]=="select")
        assert {i for i,x in samples}=={i for i in scheduled if ALTITUDE[0]<=m.xyz[i,2]<=ALTITUDE[1]}
    assert all(np.array_equal(m.xyz[i,:2],xy) and ALTITUDE[0]<=m.xyz[i,2]<=ALTITUDE[1]
               for i,xy in samples)
    live=samples if mode=="retain" or start is None else [(i,x) for i,x in samples if i>=start]
    lookup=dict(live)
    if gate:
        e=gate[0]
        valid=ALTITUDE[0]<=m.xyz[start,2]<=ALTITUDE[1]
        assert valid==e["height_band_eligible"] and np.array_equal(m.xyz[start,:2],e["actual_xy"])
        assert e["active_samples_before"]==sum(i<=start for i,_ in samples)
        assert e["reset_applied"]==(mode=="reset")
        assert e["active_samples_after"]==(e["active_samples_before"] if mode=="retain" else int(valid))
    first=query[0] if query else None
    finish=next((q for q in query if q["status"]=="all_known_reachable_covered"),None)
    for q in {r["step"]:r for r in (first,finish) if r}.values():
        step=q["step"]
        a,r,w=independent_cover(actual,live,step,tuple(q["current"]))
        assert len(r)==q["reachable_centers"] and len(w)==q["known_coverage_count"]
        assert hash_cells(r)==q["reachable_sha256"] and hash_cells(set(r)-set(w))==q["uncovered_sha256"]
        assert q["actual_sample_count"]==sum(i<=step for i,_ in live)
        assert a["free"]=={tuple(x) for x in q["known_free_cells"]}
        assert a["wall"]=={tuple(x) for x in q["known_wall_cells"]}
        assert r=={(x,y):k for x,y,k in q["reachable_centers_and_shortest_edges"]}
        for x,y,i in q["covered_center_witness_steps"]:
            assert (x,y) in w and observed_los(lookup[i],(x*.25,y*.25),a["free"])
        missing=set(r)-set(w)
        allowed=[site for site in missing if r[site]>0]
        best=min(allowed,key=lambda g:(r[g],g)) if allowed else None
        assert q["target"]==(list(best) if best is not None else None)
    return {"history_gate":gate[0] if gate else None,
            "gap_at_native_exhaustion":first["uncovered_count"] if first else None,
            "first_supplement_target":first["target"] if first else None,
            "footprint_complete_s":finish["step"]/120 if finish else None,
            "native_reopen_count":sum(r["event"]=="resume_core" for r in events),
            "closed_maps_for_replay":len(query),
            "raw_navigation_samples":len(samples),"active_navigation_samples":len(live),
            "supplement_dispatches":sum(r["target"] is not None for r in query),
            "source_sha256":{k:digest(m.path/k) for k in ("footprint.jsonl.gz","native_plans.jsonl.gz")}}


def summarize(values):
    if not values:
        return {"n":0}
    return {"n":len(values),"median":median(values),"lt0":sum(i<0 for i in values),
            "eq0":sum(i==0 for i in values),"gt0":sum(i>0 for i in values)}


def main():
    ns=read(ROOT/"户型选择清单.json")
    lockfile=ROOT/"登记锁.json"
    env=read(ROOT/"逐架/环境.json")
    assert digest(lockfile)==env["registration_sha256"]
    for name,h in read(lockfile)["sha256"].items():
        assert digest(ROOT/name)==h
    assert digest(ROOT/"执行批准.json")==env["approval_sha256"]
    entries=[json.loads(r) for r in (ROOT/"逐架/完成.jsonl").read_text().splitlines()]
    slots={(r["rank"],r["mode"]):r for r in entries}
    assert len(entries)==len(slots)==24
    pairs=[]
    hashes=[]
    for item in ns["selected"]:
        h,rank=item["house_id"],item["rank"]
        inputs=[ROOT/f"{k}/{h}.json" for k in ("户型","离线房区")]
        assert [digest(path) for path in inputs]==[item["scene_sha256"],item["labels_sha256"]]
        world,tr=map(read,inputs)
        gotten,scores=[],{}
        for mode in MODES:
            slot=slots[rank,mode]
            assert slot["house_id"]==h and slot["source"]==f"{h}__frontier_return"
            folder=ROOT/"逐架"/mode/slot["source"]
            listing={f.name:digest(f) for f in sorted(folder.iterdir())}
            hashes.extend(f"{k}  {folder.relative_to(ROOT)/name}" for name,k in listing.items())
            m=mission_for(folder,world,tr)
            gotten.append(m)
            if m is None:
                assert "infrastructure_failure.json" in listing
                scores[mode]={"terminal":"execution_error","evaluable":False,"full_mission":False,
                              "penalized_steps":STOP_STEP}
                continue
            assert len(listing)==8
            x=m.result()
            x["evaluable"]=True
            assert x["terminal"]==slot["terminal"] and x["sources"]["poses"]==listing["trajectory.csv.gz"]
            x["full_without_30s_gap"]=bool(x["full_mission"] and
                         not (x["exploration_progress"]["over_30_s"] or x["home_progress"]["over_30_s"]))
            x["penalized_steps"]=m.summary["step"] if x["full_mission"] else STOP_STEP
            x["history"]=inspect(m,mode)
            scores[mode]=x
        first=first_difference(*gotten)
        a,b=(scores[mode].get("history",{}).get("history_gate") for mode in MODES)
        if all(z is not None for z in gotten):
            assert (a is None)==(b is None)
        if a and b:
            same=("step","actual_xy","height_band_eligible","active_samples_before","unchanged_map_revision")
            assert all(a[q]==b[q] for q in same)
            assert first["time_s"] is None or first["time_s"]>=a["step"]/120
        pairs.append({"rank":rank,"house_id":h,"scores":scores,"first_difference":first,
                      "equal_exploration_budget":equal_budgets(*gotten)})
        print(rank,[x["terminal"] for x in scores.values()],flush=True)
    diffs=[(x["scores"]["retain"]["penalized_steps"]-x["scores"]["reset"]["penalized_steps"])/120 for x in pairs]
    primary=summarize(diffs)
    wins,loss=primary["lt0"],primary["gt0"]
    p=min(1.,2*sum(math.comb(wins+loss,k) for k in range(min(wins,loss)+1))/2**(wins+loss)) if wins+loss else 1.
    assert (not wins+loss) or abs(p-binomtest(wins,wins+loss).pvalue)<1e-15
    primary["exact_two_sided_sign_p"]=p
    primary["contrast"]="retain_minus_reset_penalty_s"
    available=[row for row in pairs if all(row["scores"][g]["evaluable"] for g in MODES)]
    summary={}
    for mode in MODES:
        rows=[p["scores"][mode] for p in pairs]
        all_seen=[r for r in rows if r["evaluable"]]
        summary[mode]={"n":len(rows),"terminal_counts":dict(Counter(r["terminal"] for r in rows)),
            "full_mission":sum(r["full_mission"] for r in rows),
            "full_without_60s_stall":sum(r.get("full_without_60s_stall",False) for r in rows),
            "full_without_30s_gap":sum(r.get("full_without_30s_gap",False) for r in rows),
            "contact_runs":sum(r.get("obstacle_contact_steps",0)>0 for r in all_seen),
            "first_true_exhaustion":sum(r["history"]["history_gate"] is not None for r in all_seen),
            "footprint_completed":sum(r["history"]["footprint_complete_s"] is not None for r in all_seen),
            "median_raw_control_s":median(r["controls_end_s"] for r in all_seen) if all_seen else None,
            "median_raw_distance_m":median(r["path_3d_m"] for r in all_seen) if all_seen else None,
            "median_first_footprint_gap":median(r["history"]["gap_at_native_exhaustion"] for r in all_seen
                          if r["history"]["gap_at_native_exhaustion"] is not None)
                          if any(r["history"]["gap_at_native_exhaustion"] is not None for r in all_seen) else None}
    budgets={}
    for field in ("scores_at_equal_time","scores_at_equal_3d_path"):
        y=[r["equal_exploration_budget"][field] for r in pairs if r["equal_exploration_budget"]]
        budgets[field]={"other_rooms_entered":summarize([a["other_rooms_entered"]-b["other_rooms_entered"] for a,b in y]),
                        "observation_coverage_fraction":summarize([a["free_observed"]/a["free_denominator"]-b["free_observed"]/b["free_denominator"] for a,b in y])}
    out={"cohort_n":len(pairs),"flights":len(entries),"primary":primary,"summary":summary,
         "paired_raw_control_time_s":summarize([r["scores"]["retain"]["controls_end_s"]-r["scores"]["reset"]["controls_end_s"] for r in available]),
         "paired_raw_distance_m":summarize([r["scores"]["retain"]["path_3d_m"]-r["scores"]["reset"]["path_3d_m"] for r in available]),
         "equal_budgets":budgets,"first_decision_difference_houses":sum(
             r["first_difference"] is not None and r["first_difference"]["time_s"] is not None for r in pairs),
         "raw_file_checksums":len(hashes),"pairs":pairs}
    (ROOT/"逐户评分.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
    (ROOT/"逐架SHA256.txt").write_text("\n".join(hashes)+"\n")
    rows=[]
    for r in pairs:
        for mode,s in r["scores"].items():
            stamp=(s.get("history",{}).get("history_gate") or {}).get("step")
            rows.append({"rank":r["rank"],"house_id":r["house_id"],"mode":mode,
                **{k:s.get(k) for k in ("terminal","full_mission","full_without_60s_stall","full_without_30s_gap",
                    "controls_end_s","path_3d_m","rooms_seen","other_rooms_entered","obstacle_contact_steps")},
                "penalty_s":s["penalized_steps"]/120,"first_exhaustion_s":stamp/120 if stamp is not None else None,
                "footprint_complete_s":s.get("history",{}).get("footprint_complete_s")})
    with (ROOT/"二十四架.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
