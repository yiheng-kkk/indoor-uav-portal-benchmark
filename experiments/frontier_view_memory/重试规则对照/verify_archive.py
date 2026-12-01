"""Check all archived jobs and independently verify the primary exact p-value."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import json

from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
ARMS = ("global_reset","permanent","radius","view_signature")
FILES = {
    "summary":"summary.json", "decisions":"decisions.jsonl", "poses":"trajectory.csv.gz",
    "scans":"observations.json", "contacts":"contacts.jsonl.gz", "timing":"timing.json",
}


def digest(path):
    result = sha256()
    with path.open("rb") as file:
        for block in iter(lambda:file.read(1<<20),b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def main():
    runs, scores = ROOT/"逐架", ROOT/"独立评分"
    lock=read(ROOT/"执行冻结.json")
    env=read(runs/"批次环境.json")
    assert env["registered_sha256"]==digest(ROOT/"执行冻结.json")
    for name, h in lock["sha256"].items():
        assert digest(ROOT/name)==h
    for name, h in lock["scoring_dependencies"].items():
        assert digest(ROOT.parent/name)==h
    cohort=read(ROOT/"户型选择清单.json")["selected"]
    ledger = [json.loads(line) for line in (runs/"完成.jsonl").read_text().splitlines()]
    assert len(ledger)==96
    slots={(r["rank"],r["mode"]):r for r in ledger}
    assert len(slots)==96
    rows=list(csv.DictReader((scores/"九十六架.csv").open()))
    assert len(rows)==96 and len({(r["rank"],r["mode"]) for r in rows})==96
    files, outcomes, pair_labels = [],Counter(),Counter()
    for case in cohort:
        r,h = case["rank"],case["house_id"]
        scored = read(scores/f"{r:02d}_逐架.json")["variants"]
        for arm in ARMS:
            key=slots[r,arm]
            assert h==key["house_id"] and key["source"]==f"{h}__frontier_return"
            folder=runs/arm/key["source"]
            item=scored[arm]
            assert key["terminal"]==item["terminal"]
            outcomes[arm,item["terminal"]]+=1
            fingerprints={p.name:digest(p) for p in sorted(folder.iterdir()) if p.is_file()}
            files.extend(f"{sha}  {folder.relative_to(ROOT)/name}" for name,sha in fingerprints.items())
            if item["available"]:
                assert set(fingerprints)==set(FILES.values())
                for label,sha in item["sources"].items():
                    assert fingerprints[FILES[label]]==sha
                assert item["timing"]["flight_process_cpu_s"]>0
            else:
                assert "infrastructure_failure.json" in fingerprints
        pair_labels[scored["permanent"]["full_mission"],scored["view_signature"]["full_mission"]]+=1
    gain,loss=pair_labels[False,True],pair_labels[True,False]
    observed_p=binomtest(gain,gain+loss).pvalue if gain+loss else 1.
    summary=read(scores/"配对结果.json")["primary"]
    assert gain==summary["gain"] and loss==summary["loss"]
    assert abs(observed_p-summary["exact_two_sided_sign_p"])<1e-14
    (ROOT/"原件SHA256.txt").write_text("\n".join(files)+"\n")
    (ROOT/"完整性收据.json").write_text(json.dumps({
        "sealed_runs":len(ledger),"raw_files_sha256":len(files),"all_source_pins_verified":True,
        "terminal":{"|".join(k):v for k,v in outcomes.items()},
        "primary_independent_scipy_p":float(observed_p),
        "primary_gain":gain,"primary_loss":loss,
        "paired_result_sha256":digest(scores/"配对结果.json"),
    },indent=2)+"\n")


if __name__=="__main__":
    main()
