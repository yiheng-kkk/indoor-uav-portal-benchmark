"""Blind baseline example selection, independent room scoring and footprint witnesses."""
import argparse
from collections import Counter,deque
import csv
from datetime import datetime,timezone
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np
from scipy.spatial import cKDTree
from shapely.geometry import LineString,box

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from score_external import Mission

MODES=("immediate_return","nearest","snake")
ALTITUDE=(.92,1.32)
R=.75
BODY_RADIUS=math.hypot(.165,.045)
GRID=.25
DELTAS=((-1,0),(0,-1),(0,1),(1,0))


def read(p):
    return json.loads(p.read_bytes())


def load_lines(p):
    with gzip.open(p,"rt") as stream:
        return [json.loads(l) for l in stream]


def digest(p):
    h=sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def hash_cells(cells):
    return sha256(json.dumps(sorted(cells),separators=(",",":")).encode()).hexdigest()


def reachable(free,current):
    safe={(a,b) for a,b in free
          if all((a+dx,b+dy) in free for dx in (-1,0,1) for dy in (-1,0,1))}
    if current not in safe:
        return {}
    distance={current:0}
    queue=deque([current])
    while queue:
        pivot=queue.popleft()
        for x,y in DELTAS:
            other=pivot[0]+x,pivot[1]+y
            if other in safe and other not in distance:
                distance[other]=distance[pivot]+1
                queue.append(other)
    return distance


def observed_los(sample,goal,free):
    if math.dist(sample,goal)>R:
        return False
    low=[math.ceil(min(a,b)/GRID-.5) for a,b in zip(sample,goal)]
    high=[math.floor(max(a,b)/GRID+.5) for a,b in zip(sample,goal)]
    line=None
    for x in range(low[0],high[0]+1):
        for y in range(low[1],high[1]+1):
            if (x,y) in free:
                continue
            if line is None:
                line=LineString((sample,goal))
            cx,cy=float(x)*GRID,float(y)*GRID
            wall=box(cx-GRID/2,cy-GRID/2,cx+GRID/2,cy+GRID/2)
            if line.distance(wall)<=1e-12:
                return False
    return True


def independent_cover(observations,samples,step,cell):
    room={k:{(x,y) for x,y,k0,_ in observations[k] if k0<=step} for k in ("free","wall")}
    routes=reachable(room["free"],cell)
    selected=[(t,xy) for t,xy in samples if t<=step]
    visited={}
    if routes and selected:
        stamps,points=zip(*selected)
        sites=sorted(routes)
        goals=np.asarray(sites)*GRID
        tree=cKDTree(points)
        possible=tree.query_ball_point(goals,r=R)
        for site,g,near in zip(sites,goals,possible):
            for index in sorted(near):
                if observed_los(points[index],g,room["free"]):
                    visited[site]=stamps[index]
                    break
    return room,routes,visited


def room_certificate(m,step,routes,visited):
    result=[]
    tolerance=R+BODY_RADIUS
    for k,current in enumerate(m.boxes):
        a,b,c,d=current
        witnesses=[]
        for site in sorted(routes):
            x,y=site[0]*GRID,site[1]*GRID
            if min(x-a,c-x,y-b,d-y)<=tolerance:
                continue
            if any(math.hypot(max(q[0]-x,x-q[2],0.),max(q[1]-y,y-q[3],0.))<=tolerance
                   for j,q in enumerate(m.boxes) if j!=k):
                continue
            witnesses.append(site)
        visited_sites=[g for g in witnesses if g in visited]
        if visited_sites:
            goal=min(visited_sites,key=lambda g:(visited[g],g))
            stamp=visited[goal]
            assert stamp<=step and m.inside[k,stamp]
            proof={"cell":goal,"witness_step":stamp,"witness_s":float(m.t[stamp]),
                   "sample_xyz":m.xyz[stamp].tolist(),"earliest_independently_scored_occupancy_in_prefix_s":
                               float(m.t[m.begin+np.flatnonzero(m.inside[k,m.begin:step+1])[0]])}
        else:
            proof=None
        result.append({"region":k+1,"deep_supported_cells":len(witnesses),
                       "covered_deep_cells":len(visited_sites),"witness":proof})
    return {"regions_with_geometric_support":sum(bool(q["deep_supported_cells"]) for q in result),
            "proved_regions":sum(q["witness"] is not None for q in result),"regions":result}


def inspect_footprints(m,folder):
    events=load_lines(folder/"footprint.jsonl.gz")
    native=load_lines(folder/"native_plans.jsonl.gz")
    raw=read(folder/"observations.json")
    accepted=[(r["step"],tuple(r["xy"])) for r in events if r["event"]=="visit_sample"]
    queries=[r for r in events if r["event"]=="footprint_query"]
    if m.begin is None:
        assert not accepted and not queries
        return {"first_exhausted":None,"complete":None,"cutoff":None,"accepted_nav_samples":0,
                "supplement_dispatches":0,"return_to_original_core":0}
    actual_snap_steps={idx for idx,_ in accepted}
    prescribed={m.begin} | {i for i in range(m.begin+1,m.cut+1) if i%12==0 and m.phase[i]=="frontier"}
    prescribed.update(r["step"] for r in native if r["event"]=="select")
    assert actual_snap_steps=={i for i in prescribed if ALTITUDE[0]<=m.xyz[i,2]<=ALTITUDE[1]}
    assert list(sorted(actual_snap_steps))==[s for s,_ in accepted]
    assert all(np.array_equal(m.xyz[int(i),:2],xy) for i,xy in accepted)
    by_step={i:xy for i,xy in accepted}
    cache={}

    def audit(step,cell,receipt=None):
        cell=tuple(cell)
        if (step,cell) not in cache:
            known,graph,vis=independent_cover(raw,accepted,step,cell)
            cache[step,cell]=(known,graph,vis,room_certificate(m,step,graph,vis))
        known,graph,vis,certificate=cache[step,cell]
        if receipt is not None:
            assert tuple(receipt["current"])==cell
            assert receipt["reachable_centers"]==len(graph)
            assert receipt["known_coverage_count"]==len(vis)
            assert receipt["uncovered_count"]==len(graph)-len(vis)
            assert receipt["reachable_sha256"]==hash_cells(graph)
            assert receipt["uncovered_sha256"]==hash_cells(set(graph)-set(vis))
            if "known_free_cells" in receipt:
                assert all(known[k]=={tuple(r) for r in receipt[f"known_{k}_cells"]} for k in ("free","wall"))
                assert graph=={(x,y):s for x,y,s in receipt["reachable_centers_and_shortest_edges"]}
                for x,y,t in receipt["covered_center_witness_steps"]:
                    assert (x,y) in vis and t<=step
                    assert observed_los(by_step[t],(x*GRID,y*GRID),known["free"])
        return {"step":step,"sim_s":float(m.t[step]),"current":cell,
                "known_reachable":len(graph),"covered":len(vis),"uncovered":len(graph)-len(vis),
                "no_uncovered_on_current_map":bool(graph and len(vis)==len(graph)),
                "room_certificate":certificate}
    first=queries[0] if queries else None
    complete=next((e for e in queries if e["status"]=="all_known_reachable_covered"),None)
    q_first=audit(first["step"],first["current"],first) if first else None
    q_complete=audit(complete["step"],complete["current"],complete) if complete else None
    if q_complete:
        assert q_complete["no_uncovered_on_current_map"]
    final=queries[-1] if queries and queries[-1]["target"] is None else None
    x,y=m.xyz[m.cut,:2]
    last_cell=tuple(np.floor(np.array([x,y])/GRID+.5).astype(int).tolist())
    cut=audit(m.cut,last_cell,final if final is not None and final["step"]==m.cut else None)
    return {"first_exhausted":q_first,"complete":q_complete,"cutoff":cut,
            "accepted_nav_samples":len(accepted),
            "supplement_dispatches":sum(e["target"] is not None for e in queries),
            "return_to_original_core":sum(e["event"]=="resume_core" for e in events),
            "adaptation_limited":sum(e["event"]=="native_adaptation_limited" for e in events)}


def mission_for(folder,scene,truth):
    if (folder/"infrastructure_failure.json").exists():
        return None
    m=Mission(folder,scene,truth)
    m.inside &= (ALTITUDE[0]<=m.xyz[:,2]) & (m.xyz[:,2]<=ALTITUDE[1])
    return m


def binary(s):
    if s is None:
        return {"full_mission":False,"full_without_60s_stall":False,"full_without_30s_gap":False,
                "terminal":"execution_error","evaluable":False}
    r=s.result()
    r["evaluable"]=True
    r["full_without_30s_gap"]=bool(r["full_mission"] and
        not r["exploration_progress"]["over_30_s"] and not r["home_progress"]["over_30_s"])
    return r


def equal_budgets(a,b):
    if a is None or b is None or a.begin is None or b.begin is None:
        return None
    same_t=min(float(m.t[m.cut]-m.t[m.begin]) for m in (a,b))
    same_d=min(m.path_m() for m in (a,b))
    return {"common_elapsed_sim_s":same_t,"common_3d_m":same_d,
            "scores_at_equal_time":[m.score_to(min(m.cut,m.begin+round(120*same_t))) for m in (a,b)],
            "scores_at_equal_3d_path":[m.at_distance(same_d) for m in (a,b)]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=ROOT/"逐架")
    args=p.parse_args()
    lock=read(ROOT/"登记锁.json")
    for f,h in lock["scoring_dependencies"].items():
        assert digest(ROOT.parent/f)==h
    manifest=read(ROOT/"户型选择清单.json")["selected"]
    def get(item,mode):
        h=item["house_id"]
        truths=[ROOT/name/f"{h}.json" for name in ("户型","离线房区")]
        assert [digest(path) for path in truths]==[item["scene_sha256"],item["labels_sha256"]]
        return mission_for(args.runs/mode/f"{h}__frontier_return",*map(read,truths))

    # Commit the example by baseline-only data before opening either supplemental arm.
    chosen=None
    for item in manifest:
        m=get(item,"immediate_return")
        if m is None or m.begin is None:
            continue
        queries=load_lines(m.path/"footprint.jsonl.gz")
        initial=next((r for r in queries if r["event"]=="footprint_query" and r["first_upstream_exhaustion"]),None)
        if initial and m.score_to(initial["step"])["rooms_seen"]<5:
            chosen={"house_id":item["house_id"],"rank":item["rank"],"baseline_exhausted_step":initial["step"],
                    "baseline_rooms_seen":m.score_to(initial["step"])["rooms_seen"],
                    "baseline_footprint_log_sha256":digest(m.path/"footprint.jsonl.gz")}
            break
    (ROOT/"选例收据.json").write_text(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),
            "selection_rule":"lowest frozen rank whose baseline reaches genuine native exhaustion and has missed rooms",
            "only_baseline_accessed_by_scorer_before_selection":True,"example":chosen},indent=2)+"\n")
    ledger=[json.loads(x) for x in (args.runs/"完成.jsonl").read_text().splitlines()]
    assert len(ledger)==len({(a["house_id"],a["mode"]) for a in ledger})==72
    cases=[]
    for item in manifest:
        missions={mode:get(item,mode) for mode in MODES}
        scores={}
        for mode,m in missions.items():
            result=binary(m)
            if m is not None:
                result["footprint"]=inspect_footprints(m,m.path)
                result["footprint_log_sha256"]=digest(m.path/"footprint.jsonl.gz")
            scores[mode]=result
        first=[s.get("footprint",{}).get("first_exhausted") for s in scores.values()]
        if all(f is not None for f in first):
            assert len({f["step"] for f in first})==1
            stop=first[0]["step"]
            comparable=list(missions.values())
            a=comparable[0]
            for m in comparable[1:]:
                assert np.array_equal(a.xyz[:stop+1],m.xyz[:stop+1])
                oa=read(a.path/"observations.json")
                ob=read(m.path/"observations.json")
                assert all([c for c in oa[k] if c[2]<=stop]==[c for c in ob[k] if c[2]<=stop]
                           for k in ("free","wall"))
        pair={"nearest_minus_immediate":equal_budgets(missions["immediate_return"],missions["nearest"]),
              "nearest_minus_snake":equal_budgets(missions["snake"],missions["nearest"])}
        cases.append({"rank":item["rank"],"house_id":item["house_id"],"scores":scores,"matching_budgets":pair})
        print(item["rank"],[p["terminal"] for p in scores.values()],flush=True)

    def signs(mode):
        a=[c["scores"][mode]["full_mission"] for c in cases]
        b=[c["scores"]["nearest"]["full_mission"] for c in cases]
        gain=sum(not x and y for x,y in zip(a,b))
        loss=sum(x and not y for x,y in zip(a,b))
        n=gain+loss
        p=min(1.,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n) if n else 1.
        return {"nearest_complete":sum(b),"control_complete":sum(a),"gain":gain,"loss":loss,
                "both":sum(x and y for x,y in zip(a,b)),"neither":sum(not x and not y for x,y in zip(a,b)),
                "difference":(gain-loss)/len(a),"exact_p_two_sided":p}

    summary={}
    for mode in MODES:
        y=[c["scores"][mode] for c in cases]
        good=[r for r in y if r["evaluable"]]
        def count_flag(field):
            return sum(bool(r.get(field)) for r in y)
        summary[mode]={"physical_sources":len(good),"terminal_counts":dict(Counter(r["terminal"] for r in y)),
             "full_mission":count_flag("full_mission"),"full_without_60s_stall":count_flag("full_without_60s_stall"),
             "full_without_30s_gap":count_flag("full_without_30s_gap"),"reentered_start":count_flag("reentered_start"),
             "entered_all_other_four":sum(r["other_rooms_entered"]==4 for r in good),
             "footprint_complete":sum(r["footprint"]["complete"] is not None for r in good),
             "supplement_dispatched_cases":sum(r["footprint"]["supplement_dispatches"]>0 for r in good),
             "positive_gap_at_true_exhaustion":sum(r["footprint"]["first_exhausted"] is not None and
                           r["footprint"]["first_exhausted"]["uncovered"]>0 for r in good),
             "median_raw_terminal_s":median(r["controls_end_s"] for r in good) if good else None,
             "median_actual_3d_m":median(r["path_3d_m"] for r in good) if good else None,
             "median_penalized_mission_s":median(r.get("controls_end_s",1800.) if r["full_mission"] else 1800. for r in y),
             "cases_with_obstacle_contact":sum(bool(r["obstacle_contact_steps"]) for r in good)}
    results={"total_houses":len(cases),"total_runs":len(cases)*3,"mode_summary":summary,
             "primary_nearest_vs_immediate":signs("immediate_return"),"secondary_nearest_vs_snake":signs("snake"),
             "example":chosen,"cases":cases}
    (ROOT/"逐架离线评分.json").write_text(json.dumps(results,ensure_ascii=False,indent=2)+"\n")
    rows=[]
    for h in cases:
        for mode,r in h["scores"].items():
            fields=("terminal","full_mission","full_without_60s_stall","full_without_30s_gap","rooms_seen",
                    "other_rooms_entered","reentered_start","free_observed","free_denominator","controls_end_s","path_3d_m",
                    "obstacle_contact_steps")
            f=r.get("footprint",{})
            rows.append({"rank":h["rank"],"house_id":h["house_id"],"mode":mode,**{k:r.get(k) for k in fields},
                         "first_exhaustion_s":(f.get("first_exhausted") or {}).get("sim_s"),
                         "first_exhaustion_footprint_gap":(f.get("first_exhausted") or {}).get("uncovered"),
                         "complete_s":(f.get("complete") or {}).get("sim_s"),"supplement_dispatches":f.get("supplement_dispatches"),
                         "proved_rooms_at_cut":((f.get("cutoff") or {}).get("room_certificate") or {}).get("proved_regions")})
    with (ROOT/"七十二架.csv").open("w",newline="") as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    main()
