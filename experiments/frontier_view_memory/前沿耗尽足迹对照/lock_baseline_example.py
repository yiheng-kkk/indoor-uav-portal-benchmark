"""Freeze an illustrative case using only baseline archives, before arm comparison."""
from datetime import datetime,timezone
from hashlib import sha256
import json
from pathlib import Path
import time

from score_footprint import ROOT,load_lines,mission_for,read


def main():
    selected=read(ROOT/"户型选择清单.json")["selected"]
    checks=[]
    example=None
    for item in selected:
        house=item["house_id"]
        baseline=ROOT/"逐架/immediate_return"/f"{house}__frontier_return"
        while not (baseline/"timing.json").exists():
            time.sleep(3)
        scene,truth=[ROOT/group/f"{house}.json" for group in ("户型","离线房区")]
        for p,k in ((scene,"scene_sha256"),(truth,"labels_sha256")):
            assert sha256(p.read_bytes()).hexdigest()==item[k]
        m=mission_for(baseline,read(scene),read(truth))
        if m is None or m.begin is None:
            checks.append({"rank":item["rank"],"house_id":house,"eligible":False})
            continue
        points=load_lines(baseline/"footprint.jsonl.gz")
        e=next((r for r in points if r["event"]=="footprint_query" and r["first_upstream_exhaustion"]),None)
        visits=m.score_to(e["step"]) if e else None
        checks.append({"rank":item["rank"],"house_id":house,"eligible":bool(e and visits["rooms_seen"]<5)})
        if checks[-1]["eligible"]:
            example={"rank":item["rank"],"house_id":house,"empty_core_step":e["step"],
                     "empty_core_s":e["step"]/120,"arrival_rooms_before_return":visits["rooms_seen"],
                     "uncovered_known_safe_centers":e["uncovered_count"],"reachable_known_safe_centers":e["reachable_centers"],
                     "baseline_footprint_sha256":sha256((baseline/"footprint.jsonl.gz").read_bytes()).hexdigest()}
            break
    path=ROOT/"基线盲选收据.json"
    payload={"utc":datetime.now(timezone.utc).isoformat(),"checked_baseline_only":checks,
             "opened_treatment_records":0,"example":example}
    with path.open("x") as out:
        out.write(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(payload,ensure_ascii=False))


if __name__=="__main__":
    main()
