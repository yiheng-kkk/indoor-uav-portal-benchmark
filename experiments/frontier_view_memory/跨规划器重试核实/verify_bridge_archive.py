"""Audit fixed slots, native rankings, and shared physical history from closed archives."""
from collections import Counter
import gzip
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
MODES=("upstream_bridge","permanent","view_signature")


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    h=sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


def native_plans(run):
    with gzip.open(run/"native_plans.jsonl.gz","rt") as fp:
        rows=[json.loads(line) for line in fp]
    return [r for r in rows if r["event"]=="select"]


def physical_signature(run, end=None):
    h=sha256()
    with gzip.open(run/"trajectory.csv.gz","rb") as fp:
        for i, line in enumerate(fp):
            if end is not None and i>end+1:
                break
            h.update(line)
    return h.hexdigest()


def seen_prefix(run,stop):
    observations=read(run/"observations.json")
    return [[r for r in observations[category] if stop is None or r[2]<=stop]
            for category in ("free","wall")]


def pair(base,comp):
    a,b = native_plans(base),native_plans(comp)
    branch=None
    for x,y in zip_longest(a,b):
        assert x is not None and y is not None
        assert x["step"]==y["step"] and x["current"]==y["current"]
        assert x["native_sorted"]==y["native_sorted"]
        assert x["baseline_first_eligible_in_same_history"]==y["baseline_first_eligible_in_same_history"]
        if x["selected"] != y["selected"]:
            branch={"step":x["step"],"sim_s":x["step"]/120,"baseline_selected":x["selected"],
                    "other_selected":y["selected"],"baseline_previously_failed":x["selected_previously_failed"],
                    "other_blocked":y["blocked_cluster_sites"]}
            assert x["selected_previously_failed"]
            break
    end=None if branch is None else branch["step"]
    assert physical_signature(base,end)==physical_signature(comp,end)
    assert seen_prefix(base,end)==seen_prefix(comp,end)
    return {"first_choice_difference":branch,"full_physical_history_identical":branch is None,
            "common_prefix_verified":True}


def main():
    root=ROOT/"逐架"
    lock=read(ROOT/"登记锁.json")
    assert digest(ROOT/"libhouseexpo_frontiers.so")==read(root/"环境.json")["library_sha256"]
    assert digest(ROOT/"登记锁.json")==read(root/"环境.json")["registration_sha256"]
    for name,h in lock["sha256"].items():
        assert digest(ROOT/name)==h
    scored=read(ROOT/"逐架离线评分.json")
    ledger=[json.loads(line) for line in (root/"完成.jsonl").read_text().splitlines()]
    keys={(r["rank"],r["mode"]):r for r in ledger}
    assert len(ledger)==len(keys)==36
    balanced=[]
    hashes=[]
    for house in scored["cases"]:
        runs={}
        for mode in MODES:
            k=keys[house["rank"],mode]
            assert k["house_id"]==house["house_id"]
            path=root/mode/k["source"]
            runs[mode]=path
            s=house["variants"][mode]
            assert s["terminal"]==k["terminal"]
            for p in sorted(path.iterdir()):
                if p.is_file():
                    hashes.append(f"{digest(p)}  {p.relative_to(ROOT)}")
            if s["completion_eligible"]:
                assert s["native_plans_sha256"]==digest(path/"native_plans.jsonl.gz")
                assert s["sources"]["poses"]==digest(path/"trajectory.csv.gz")
                obs={(x,y):step for x,y,step,_ in read(path/"observations.json")["free"]}
                for line in (path/"decisions.jsonl").read_text().splitlines():
                    e=json.loads(line)
                    if e["event"]!="edge_start": continue
                    x,y=e["destination"]
                    assert all(obs.get((x+i,y+j),float("inf"))<=e["step"]
                               for i in (-1,0,1) for j in (-1,0,1))
        args={mode:pair(runs["upstream_bridge"],runs[mode])
              if all(house["variants"][k]["completion_eligible"] for k in ("upstream_bridge",mode))
              else {"common_prefix_verified":False,"missing_evidence":True} for mode in MODES[1:]}
        balanced.append({"rank":house["rank"],"house_id":house["house_id"],"compared_to_upstream":args})
    (ROOT/"逐架SHA256.txt").write_text("\n".join(hashes)+"\n")
    (ROOT/"适配完整性核验.json").write_text(json.dumps({
        "complete_records":len(ledger),"checksummed_files":len(hashes),"cases":balanced,
        "comparison_summary":{mode:dict(Counter(
            "identical" if r["compared_to_upstream"][mode].get("full_physical_history_identical") else
            "diverged" if r["compared_to_upstream"][mode]["common_prefix_verified"] else "not_evaluable"
            for r in balanced)) for mode in MODES[1:]}
    },ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
