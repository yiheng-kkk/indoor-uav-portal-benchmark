"""Select eligible HouseExpo test plans 85--96 after matching the first 84."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tarfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from select_plans import ARCHIVE_SHA, TEST_SHA, REVISION, dump, pin, select

PRIOR_SHA = [
    "c9b964970bf885767fba6da34693712c0f022ee12665232edbd78ae4c953b72a",
    "a289c2abcacf424faddd88e80dccf3147d00cb56dcbb6805f9f14db17fc2203a",
    "98a68af8f2df753d545ecfe4e4d16c654821ad53f4070a1fededf101bda43ef5",
    "9af24833bd8e12582bef18276a8f601c56bd947c5d3883c5f3f51c7f71eca780",
    "5e3406de9a03bb2f1c678fe09954e95126bc6d74c74eee99138ef95fda6ee3c8",
]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("test_split",type=Path)
    args=parser.parse_args()
    if pin(args.archive)!=ARCHIVE_SHA or pin(args.test_split)!=TEST_SHA:
        raise ValueError("Source archive and split must match the published pins")
    history=ROOT.parent/Path("五房闭环论文返修_20261201/数据/公开户型同执行器对照")
    prior_paths = [history/part/"户型选择清单.json" for part in
                   (".","二次留出","重试规则对照","跨规划器重试核实","前沿耗尽足迹对照")]
    assert [pin(p) for p in prior_paths]==PRIOR_SHA
    prior = [row for p in prior_paths for row in json.loads(p.read_bytes())["selected"]]
    assert len({r["house_id"] for r in prior})==84
    ids = set(args.test_split.read_text().split())
    candidates = {}
    with tarfile.open(args.archive) as archive:
        for member in archive:
            name = Path(member.name).stem
            if not member.isfile() or name not in ids:
                continue
            payload = archive.extractfile(member).read()
            source = json.loads(payload)
            assert source["id"] == name
            if source["room_num"] == 5:
                candidates[name] = source,sha256(payload).hexdigest()
    scenes, labels = ROOT/"户型",ROOT/"离线房区"
    scenes.mkdir(exist_ok=True)
    labels.mkdir(exist_ok=True)
    exclusions, accepted = [], []
    for name in sorted(candidates,key=lambda n:sha256(("five-room-external-v1/"+n).encode()).hexdigest()):
        result = select(*candidates[name])
        if isinstance(result,str):
            exclusions.append({"house_id":name,"reason":result})
            continue
        scene, truth = result
        rank = len(accepted)+1
        if rank <= 84:
            original = prior[rank-1]
            assert original["house_id"]==name
            for obj, field in ((scene,"scene_sha256"),(truth,"labels_sha256")):
                encoded = json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"))+"\n"
                assert sha256(encoded.encode()).hexdigest()==original[field]
            accepted.append(original)
        else:
            accepted.append({"rank":rank,"house_id":name,
                             "scene_sha256":dump(scenes/f"{name}.json",scene),
                             "labels_sha256":dump(labels/f"{name}.json",truth)})
        if rank==96:
            break
    assert len(accepted)==96 and len({r["house_id"] for r in accepted})==96
    m = dump(ROOT/"户型选择清单.json",{"revision":REVISION,"archive_sha256":ARCHIVE_SHA,
             "test_split_sha256":TEST_SHA,"prior_selection_sha256":PRIOR_SHA,
             "earlier_exclusions":exclusions,"prior_ids":[r["house_id"] for r in prior],
             "selected":accepted[84:]})
    print(m)


if __name__=="__main__":
    main()
