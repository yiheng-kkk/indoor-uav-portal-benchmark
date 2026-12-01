"""Average reachable-free coverage over the complete matched time and distance windows."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from score_external import support_cells


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def average(rising, horizon, denominator):
    """Each first observation contributes the rest of the window once."""
    x=np.sort(np.array(rising,dtype=float))
    assert horizon>0 and np.all(x>=-1e-7)
    x=np.clip(x,0,horizon)
    mean=100*np.sum(horizon-x)/(denominator*horizon)
    times=np.unique(np.r_[0,x,horizon])
    count=np.searchsorted(x,times[:-1],side="right")
    direct=100*np.sum(count*np.diff(times))/(denominator*horizon)
    assert abs(mean-direct)<1e-9
    return float(mean)


def case(rank):
    score=json.loads((ROOT/"独立评分"/f"{rank}_逐架.json").read_bytes())
    house=score["house_id"]
    common=score["budget"]["permanent"]
    out={"rank":rank,"house":house,"arms":{}}
    if common["common_exploration_s"] is None:
        out["status"]="no_common_exploration"
        return out
    out.update(status="scored",time_s=common["common_exploration_s"],distance_m=common["common_exploration_m"])
    scene=ROOT/"户型"/(house+".json")
    ref=support_cells(json.loads(scene.read_bytes()))
    out["reference_cells"]=len(ref)
    out["geometry_sha256"]=digest(scene)
    for arm in ("permanent","view_signature"):
        p=ROOT/"逐架"/arm/(house+"__frontier_return")
        observations=p/"observations.json"
        decisions=p/"decisions.jsonl"
        events=[json.loads(line) for line in decisions.read_text().splitlines()]
        start=next(e for e in events if e["event"]=="exploration_begin")
        scans={e["step"]:e for e in events if e["event"]=="scan"}
        first=[x for x in json.loads(observations.read_bytes())["free"] if tuple(x[:2]) in ref]
        assert len(first)==len({tuple(x[:2]) for x in first})
        times=[];distances=[]
        for _,_,step,stamp in first:
            scan=scans[step]
            assert abs(scan["t_s"]-stamp)<1e-9
            times.append(stamp-start["t_s"])
            distances.append(scan["path_3d_m"]-start["path_3d_m"])
        out["arms"][arm]={
            "time_average_pct":average(times,out["time_s"],len(ref)),
            "distance_average_pct":average(distances,out["distance_m"],len(ref)),
            "step_log_sha256":digest(decisions),"first_observations_sha256":digest(observations)}
        for idx,frame,support in [(times,"by_time",out["time_s"]),(distances,"by_3d_distance",out["distance_m"])]:
            at_cut=sum(z<=support+1e-7 for z in idx)
            assert at_cut==common[frame][arm]["free_observed"]==len(ref)
    for key in ("time_average_pct","distance_average_pct"):
        out[key+"_difference_pp"]=out["arms"]["view_signature"][key]-out["arms"]["permanent"][key]
    return out


if __name__=="__main__":
    rows=[case(index) for index in range(25,49)]
    summary={}
    for key in ("time_average_pct_difference_pp","distance_average_pct_difference_pp"):
        a=np.array([v[key] for v in rows if v["status"]=="scored"])
        summary[key]={"n":len(a),"positive":int(np.sum(a>1e-8)),"negative":int(np.sum(a< -1e-8)),
                      "tied":int(np.sum(abs(a)<=1e-8)),"min":float(min(a)),"median":float(np.median(a)),
                      "max":float(max(a)),"mean":float(np.mean(a))}
    dest=ROOT/"配对过程覆盖.json"
    dest.write_text(json.dumps({"posthoc":True,"protocol_sha256":digest(ROOT/"配对过程覆盖口径.md"),
                                "implementation_sha256":digest(Path(__file__)),"summary":summary,"cases":rows},
                               ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(summary))
