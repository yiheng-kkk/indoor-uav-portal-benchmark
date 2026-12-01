"""Bind three real shared-core states from the sealed rank-72 footprint flight."""
import gzip
from hashlib import sha256
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def source_rows(path):
    with gzip.open(path,"rt") as stream:
        return [json.loads(x) for x in stream]


def main():
    origin=ROOT.parent/"五房闭环论文返修_20261201/数据/公开户型同执行器对照/前沿耗尽足迹对照"
    row=next(x for x in read(origin/"户型选择清单.json")["selected"] if x["rank"]==72)
    run=origin/"逐架/nearest"/f"{row['house_id']}__frontier_return"
    foot=source_rows(run/"footprint.jsonl.gz")
    raw_native={r["step"]:r for r in source_rows(run/"native_plans.jsonl.gz") if r["event"]=="select"}
    all_visits={r["step"]:r["xy"] for r in foot if r["event"]=="visit_sample"}
    first=next(q["step"] for q in foot if q.get("first_upstream_exhaustion"))
    reopened=next(q["step"] for q in foot if q["event"]=="resume_core")
    later=next(q["step"] for q in foot if q["event"]=="footprint_query" and q["step"]>reopened)
    raw_map=read(run/"observations.json")
    cases=[]
    for step in (first,reopened,later):
        native=raw_native[step]
        cases.append({"step":step,"current":native["current"],
                      "native_cluster_count":len(native["native_sorted"]),
                      "native_goal":native["selected"],"actual_xy":all_visits[step],
                      "free":[[x,y] for x,y,i,_ in raw_map["free"] if i<=step],
                      "wall":[[x,y] for x,y,i,_ in raw_map["wall"] if i<=step]})
    assert [bool(r["native_cluster_count"]) for r in cases]==[False,True,False]
    assert cases[1]["native_goal"] is not None
    result={"rank":72,"house_id":row["house_id"],
            "archive_checksums":{f:sha256((run/f).read_bytes()).hexdigest()
                                 for f in ("footprint.jsonl.gz","native_plans.jsonl.gz","observations.json")},
            "states":cases}
    (ROOT/"重开原件快照.json").write_text(json.dumps(result,ensure_ascii=False,separators=(",",":"))+"\n")


if __name__=="__main__":
    main()
