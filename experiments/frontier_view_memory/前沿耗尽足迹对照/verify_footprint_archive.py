"""Check scope and raw hashes and summarize preregistered paired measurements."""
from collections import Counter
from pathlib import Path
from statistics import median
import gzip
import json

from scipy.stats import binomtest

from score_footprint import ROOT,MODES,digest,read


def paired_count(x):
    return {"n":len(x),"increase":sum(v>0 for v in x),"tie":sum(v==0 for v in x),
            "decrease":sum(v<0 for v in x),"paired_median":median(x) if x else None}


def paired_measures(cases,control,key):
    raw=[]
    same={}
    for item in cases:
        x,y=(item["scores"][k] for k in (control,"nearest"))
        if x["evaluable"] and y["evaluable"]:
            raw.append((x,y))
    for label in ("scores_at_equal_time","scores_at_equal_3d_path"):
        budgets=[item["matching_budgets"][key][label] for item in cases if item["matching_budgets"][key]]
        same[label]={"paired_n":len(budgets),
                     "other_rooms_entered":paired_count([b["other_rooms_entered"]-a["other_rooms_entered"] for a,b in budgets]),
                     "actual_regions_occupied":paired_count([b["rooms_seen"]-a["rooms_seen"] for a,b in budgets]),
                     "observation_coverage_fraction":paired_count([
                           b["free_observed"]/b["free_denominator"] - a["free_observed"]/a["free_denominator"]
                           for a,b in budgets])}
    return {"paired_raw_terminal_time_s":paired_count([b["controls_end_s"]-a["controls_end_s"] for a,b in raw]),
            "paired_raw_3d_path_m":paired_count([b["path_3d_m"]-a["path_3d_m"] for a,b in raw]),
            "paired_penalized_duration_s":paired_count([
                (b["controls_end_s"] if b["full_mission"] else 1800.) -
                (a["controls_end_s"] if a["full_mission"] else 1800.) for a,b in raw]),
            "paired_whole_mission_other_rooms":paired_count([b["other_rooms_entered"]-a["other_rooms_entered"] for a,b in raw]),
            "equal_budget_comparisons":same}


def main():
    score=read(ROOT/"逐架离线评分.json")
    locked=read(ROOT/"登记锁.json")
    approved=read(ROOT/"执行批准.json")
    root=ROOT/"逐架"
    env=read(root/"环境.json")
    assert digest(ROOT/"登记锁.json")==approved["registration_sha256"]==env["registration_sha256"]
    assert digest(ROOT/"libhouseexpo_frontiers.so")==env["executing_library_sha256"]
    assert env["approval_sha256"]==digest(ROOT/"执行批准.json")
    for f,h in locked["sha256"].items():
        assert digest(ROOT/f)==h
    blind=read(ROOT/"基线盲选收据.json")
    picked=score["example"]
    if picked is not None:
        assert blind["opened_treatment_records"]==0 and picked["house_id"]==blind["example"]["house_id"]
        assert picked["baseline_footprint_log_sha256"]==blind["example"]["baseline_footprint_sha256"]
    else:
        assert blind["example"] is None
    cases=score["cases"]
    assert [c["rank"] for c in cases]==list(range(61,85))
    ledger=[json.loads(row) for row in (root/"完成.jsonl").read_text().splitlines()]
    lookup={(r["rank"],r["mode"]):r for r in ledger}
    assert len(lookup)==len(ledger)==72
    hashes=[]
    rank_receipt=[]
    for h in cases:
        metrics={}
        for mode in MODES:
            running=lookup[h["rank"],mode]
            slot=root/mode/running["source"]
            r=h["scores"][mode]
            assert running["house_id"]==h["house_id"] and running["terminal"]==r["terminal"]
            listing={p.name:digest(p) for p in sorted(slot.iterdir())}
            hashes.extend(f"{i}  {slot.relative_to(ROOT)/f}" for f,i in listing.items())
            if not r["evaluable"]:
                assert "infrastructure_failure.json" in listing
                continue
            assert len(listing)==8
            assert listing["trajectory.csv.gz"]==r["sources"]["poses"]
            assert listing["footprint.jsonl.gz"]==r["footprint_log_sha256"]
            assert listing["decisions.jsonl"]==r["sources"]["decisions"]
            assert listing["observations.json"]==r["sources"]["scans"]
            assert listing["contacts.jsonl.gz"]==r["sources"]["contacts"]
            assert listing["summary.json"]==r["sources"]["summary"]
            visits=r["footprint"]
            metrics[mode]={"started":r["exploration_begin_s"] is not None,
                           "full":r["full_mission"],"first_exhausted":visits["first_exhausted"],
                           "complete":visits["complete"],"adaptation_limited":visits.get("adaptation_limited",0),
                           "other_rooms_entered":r["other_rooms_entered"],"first_entries":r["first_entries"]}
        rank_receipt.append({"rank":h["rank"],"house_id":h["house_id"],"modes":metrics})
    primary=score["primary_nearest_vs_immediate"]
    dg,dl=primary["gain"],primary["loss"]
    p=binomtest(dg,dg+dl).pvalue if dg+dl else 1.
    assert abs(float(p)-primary["exact_p_two_sided"])<1e-14
    result={"cohort_rank_span":[61,84],"verified_assigned_slots":len(ledger),"checksummed_raw_files":len(hashes),
            "primary_p_two_sided_independent":float(p),"baseline_example_blinded_and_reproduced":True,
            "paired_terminal_and_equal_budget":{mode:paired_measures(cases,mode,key) for mode,key in
                    (("immediate_return","nearest_minus_immediate"),("snake","nearest_minus_snake"))},
            "raw_index":rank_receipt}
    (ROOT/"逐架SHA256.txt").write_text("\n".join(hashes)+"\n")
    (ROOT/"完整性和配对核验.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
