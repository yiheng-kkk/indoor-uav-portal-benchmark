"""Run one sequenced two-arm batch with the unchanged nearest-footprint runner."""
import argparse
from datetime import datetime,timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform

from bridge_policy import ROOT,UpstreamSearch
from history_gate import MODES,history_planner
import run_footprint as common_run


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load():
    lock=read(ROOT/"登记锁.json")
    for file,h in lock["sha256"].items():
        assert pin(ROOT/file)==h,file
    m=read(ROOT/"户型选择清单.json")
    rows=m["selected"]
    assert [r["rank"] for r in rows]==list(range(85,97))
    assert len(set(m["prior_ids"])|{r["house_id"] for r in rows})==96
    assert all(pin(ROOT/"户型"/f"{r['house_id']}.json")==r["scene_sha256"] for r in rows)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"逐架")
    args=p.parse_args()
    cases=load()
    native=UpstreamSearch()
    lock=pin(ROOT/"登记锁.json")
    env={"workers":1,"assigned":24,"rank_range":[85,96],"modes":MODES,
         "time_limit_s":1800,"physics_hz":120,"registration_sha256":lock,
         "selection_sha256":pin(ROOT/"户型选择清单.json"),
         "executing_library_sha256":pin(ROOT/"libhouseexpo_frontiers.so"),
         "pybullet":version("pybullet"),"numpy":version("numpy"),"arch":platform.machine()}
    if not args.run:
        print(json.dumps({**env,"physical_flights_started":0}))
        return
    approval=ROOT/"执行批准.json"
    a=read(approval)
    assert a["registration_sha256"]==lock and a["authorized_runs"]==24
    args.out.mkdir(parents=True,exist_ok=False)
    for mode in MODES:
        (args.out/mode).mkdir()
    env.update(approval_sha256=pin(approval),utc_started=datetime.now(timezone.utc).isoformat())
    (args.out/"环境.json").write_text(json.dumps(env,indent=2)+"\n")
    initial=common_run.planner_class
    common_run.planner_class=history_planner
    try:
        with (args.out/"完成.jsonl").open("w",buffering=1) as stream:
            for item in cases:
                for mode in MODES:
                    msg=common_run.encode(common_run.run(mode,item,args.out,native))
                    stream.write(msg+"\n")
                    print(msg,flush=True)
    finally:
        common_run.planner_class=initial


if __name__=="__main__":
    main()
