"""Bind the rank-13 through rank-48 archived signature decisions and first observations."""
from hashlib import sha256
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parent
GROUPS=("二次留出","重试规则对照")
NAMES=("decisions.jsonl","observations.json","summary.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    dest = ROOT/"输入"
    dest.mkdir(exist_ok=False)
    records=[]
    for group in GROUPS:
        panel=ROOT.parent/group
        selection=panel/"户型选择清单.json"
        for item in json.loads(selection.read_bytes())["selected"]:
            rank,house=item["rank"],item["house_id"]
            source=panel/"逐架"/"view_signature"/f"{house}__frontier_return"
            expected={name:digest(source/name) for name in NAMES}
            folder=dest/str(rank)
            folder.mkdir()
            for name in NAMES:
                shutil.copyfile(source/name,folder/name)
                assert digest(folder/name)==expected[name]
            records.append({"rank":rank,"house_id":house,"origin":group,
                            "selection_manifest_sha256":digest(selection),"sha256":expected})
    assert [r["rank"] for r in records]==list(range(13,49))
    manifest={"cases":records,"source_sha256":{k.name:digest(k) for k in sorted((ROOT/"执行源").glob("*.py"))},
              "replay_runner_sha256":digest(ROOT/"replay_equivalence.py"),
              "logged_scan_basis":"actual first observations typed free or wall; matched to each logged scan"}
    (ROOT/"输入清单.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
