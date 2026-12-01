"""Reproduce eligible HouseExpo plans 13--24 under the original ordering and exclusions."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from select_plans import ARCHIVE_SHA, TEST_SHA, REVISION, dump, pin, select


def main():
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("archive",type=Path)
    args.add_argument("test_ids",type=Path)
    ns=args.parse_args()
    if pin(ns.archive)!=ARCHIVE_SHA or pin(ns.test_ids)!=TEST_SHA:
        raise ValueError("Source archive or split differs from the frozen input")
    test_ids=set(ns.test_ids.read_text().split())
    records={}
    with tarfile.open(ns.archive) as source:
        for item in source:
            name=Path(item.name).stem
            if not item.isfile() or name not in test_ids:
                continue
            payload=source.extractfile(item).read()
            scene=json.loads(payload)
            if scene["room_num"]==5:
                records[name]=(scene,sha256(payload).hexdigest())
    previous=json.loads((ROOT.parent/"户型选择清单.json").read_text())["selected"]
    a,b=ROOT/"户型",ROOT/"离线房区"
    for child in (a,b): child.mkdir(exist_ok=True)
    accepted=[]; skipped=[]
    for name in sorted(records,key=lambda s:sha256(("five-room-external-v1/"+s).encode()).hexdigest()):
        outcome=select(*records[name])
        if isinstance(outcome,str):
            skipped.append(dict(house_id=name,reason=outcome))
            continue
        scene,truth=outcome
        rank=len(accepted)+1
        if rank<=12:
            if name!=previous[rank-1]["house_id"]:
                raise ValueError("Original twelve do not reconstruct")
            accepted.append(previous[rank-1])
        else:
            accepted.append(dict(rank=rank,house_id=name,
                scene_sha256=dump(a/(name+".json"),scene),labels_sha256=dump(b/(name+".json"),truth)))
        if rank==24: break
    if len(accepted)!=24 or len({i["house_id"] for i in accepted})!=24:
        raise ValueError("The independent sample must contain twelve new IDs")
    receipt=ROOT/"登记.json"
    manifest=dump(ROOT/"户型选择清单.json",dict(selected=accepted[12:],prior_ids=[i["house_id"] for i in previous],
        earlier_exclusions=skipped,revision=REVISION,archive_sha256=ARCHIVE_SHA,test_split_sha256=TEST_SHA))
    if not receipt.exists():
        dump(receipt,dict(utc=datetime.now(timezone.utc).isoformat(),manifest_sha256=manifest,
                          protocol_sha256=pin(ROOT/"协议.md"),selector_sha256=pin(Path(__file__))))
    print(manifest)


if __name__=="__main__":
    main()
