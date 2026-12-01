"""Paired outcomes of the two frozen frontier-memory rules on the second HouseExpo set."""
import argparse
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from score_external import Mission, read_json

MODES=("global_reset","view_signature")


def paired_milestones(left,right):
    left_targets=[(e["step"],e["phase"],tuple(e["goal"])) for e in left.events if e["event"]=="target"]
    right_targets=[(e["step"],e["phase"],tuple(e["goal"])) for e in right.events if e["event"]=="target"]
    first=next(((a,b) for a,b in zip_longest(left_targets,right_targets) if a!=b),None)
    n=min(len(left.xyz),len(right.xyz))
    differences=np.flatnonzero(np.any(left.xyz[:n]!=right.xyz[:n],axis=1))
    first_pose=int(differences[0]) if len(differences) else None
    event_step=(min(e[0] for e in first if e is not None) if first else None)
    if event_step is not None and first_pose is not None and first_pose<event_step:
        raise ValueError("Raw trajectories diverged before the first differing target")
    return dict(first_changed_target=first,first_target_difference_s=event_step/120 if event_step is not None else None,
                first_position_difference_s=first_pose/120 if first_pose is not None else None,
                same_common_xyz_steps=first_pose if first_pose is not None else n)


def equal_budgets(alternatives):
    if any(m.begin is None for m in alternatives):
        return dict(common_explore_s=None,common_explore_m=None,at_common_time=None,at_common_distance=None)
    duration=min(m.t[m.cut]-m.t[m.begin] for m in alternatives)
    distance=min(m.path_m() for m in alternatives)
    by_time,by_distance={},{}
    for mode,m in zip(MODES,alternatives):
        cutoff=min(m.cut,m.begin+int(round(duration*120)))
        by_time[mode]=dict(step=cutoff,t_s=float(m.t[cutoff]),**m.score_to(cutoff))
        by_distance[mode]=m.at_distance(distance)
    return dict(common_explore_s=float(duration),common_explore_m=distance,at_common_time=by_time,
                at_common_distance=by_distance)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("--out",type=Path,default=ROOT/"独立评分")
    args=parser.parse_args()
    protocol=read_json(ROOT/"户型选择清单.json")
    manifest=read_json(args.runs/"run_manifest.json")
    if tuple(manifest["variants"])!=MODES or manifest["geometry_manifest_sha256"]!=sha256((ROOT/"户型选择清单.json").read_bytes()).hexdigest():
        raise ValueError("Wrong variants or public floor plan sequence")
    records,pairs=[],[]
    for item in protocol["selected"]:
        h=item["house_id"]
        scene_path,truth_path=(ROOT/n/(h+".json") for n in ("户型","离线房区"))
        for path,key in ((scene_path,"scene_sha256"),(truth_path,"labels_sha256")):
            if sha256(path.read_bytes()).hexdigest()!=item[key]:
                raise ValueError(f"Sealed input changed: {path}")
        scene,truth=read_json(scene_path),read_json(truth_path)
        missions=[]
        for mode in MODES:
            m=Mission(args.runs/mode/(h+"__frontier_return"),scene,truth)
            if m.arm!="frontier_return" or m.summary["input_sha256"]!=item["scene_sha256"]:
                raise ValueError("Unexpected arm, input or receipt")
            missions.append(m)
            score=m.result()
            score.update(variant=mode,rank=item["rank"],
                         full_without_30s_gap=bool(score["full_mission"] and
                             not score["exploration_progress"]["over_30_s"] and not score["home_progress"]["over_30_s"]),
                         penalized_duration_s=score["controls_end_s"] if score["full_mission"] else 1800.)
            records.append(score)
        pairs.append(dict(rank=item["rank"],house_id=h,**equal_budgets(missions),**paired_milestones(*missions)))
    if len(records)!=24 or {r["rank"] for r in records}!=set(range(13,25)):
        raise ValueError("Incomplete paired cohort")
    flat=pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,(list,dict))} for r in records])
    first,second=[flat[flat.variant==m].set_index("house_id").sort_index() for m in MODES]
    counts={}
    for name in ("full_mission","full_without_60s_stall","full_without_30s_gap"):
        a=first[name].to_numpy(bool); b=second[name].to_numpy(bool)
        gain,loss=int(sum(~a&b)),int(sum(a&~b))
        counts[name]={"both":int(sum(a&b)),"neither":int(sum(~a&~b)),"gain":gain,"loss":loss,
              "exact_two_sided_p":float(binomtest(gain,gain+loss).pvalue) if gain+loss else 1.}
    args.out.mkdir(parents=True,exist_ok=True)
    flat.to_csv(args.out/"二十四架.csv",index=False)
    for filename,payload in (("逐架独立评分.json",records),("配对时标与预算.json",pairs),("配对闭环.json",counts)):
        (args.out/filename).write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    print(json.dumps(counts))


if __name__=="__main__":
    main()
