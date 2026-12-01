"""One-process fixed HouseExpo campaign with a footprint check at true C++ exhaustion."""
import argparse
from datetime import datetime,timezone
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import perf_counter,process_time

import numpy as np

from bridge_policy import ROOT,ORIGINAL_MAP,UpstreamSearch,common
from footprint import ALTITUDE,Footprint,MODES,plant_class,planner_class,RADIUS

ORIGINAL_PLANT=common.LoggedPlant


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def load():
    lock=read(ROOT/"登记锁.json")
    for name,h in lock["sha256"].items():
        assert pin(ROOT/name)==h,name
    sel=read(ROOT/"户型选择清单.json")
    items=sel["selected"]
    assert [x["rank"] for x in items]==list(range(61,85))
    assert len({x["house_id"] for x in items}.union(sel["prior_ids"]))==84
    for item in items:
        assert pin(ROOT/"户型"/(item["house_id"]+".json"))==item["scene_sha256"]
    return items


def encode(x):
    return json.dumps(x,separators=(",",":"),allow_nan=False,
                      default=lambda q:q.item() if isinstance(q,np.generic) else str(q))


def run(mode,item,output,kernel):
    house=item["house_id"]
    entry=output/mode/f"{house}__frontier_return"
    native=output/mode/f"{house}.native.tmp.gz"
    footprint=output/mode/f"{house}.visit.tmp.gz"
    a,b=process_time(),perf_counter()
    with (gzip.open(native,"wt",compresslevel=3) as n,
          gzip.open(footprint,"wt",compresslevel=3) as f):
        def emit_n(event):
            n.write(encode(event)+"\n")
        def emit_f(event):
            f.write(encode(event)+"\n")
        samples=Footprint(emit_f)
        common.LoggedPlant=plant_class(samples)
        common.ViewedMap=planner_class(mode,kernel,samples,emit_n,emit_f)
        try:
            record=common.run((ROOT/"户型"/f"{house}.json","frontier_return",output/mode,1800*120))
        except Exception as err:
            entry.mkdir(parents=True,exist_ok=True)
            (entry/"infrastructure_failure.json").write_text(encode({
                "type":type(err).__name__,"detail":str(err)})+"\n")
            record={"house_id":house,"terminal":"execution_error","physical_s":None,
                    "source":entry.name,"arm":"frontier_return"}
        finally:
            common.LoggedPlant=ORIGINAL_PLANT
            common.ViewedMap=ORIGINAL_MAP
    native.rename(entry/"native_plans.jsonl.gz")
    footprint.rename(entry/"footprint.jsonl.gz")
    (entry/"timing.json").write_text(encode({
        "process_cpu_s":process_time()-a,"wall_s":perf_counter()-b})+"\n")
    return {"mode":mode,"rank":item["rank"],**record}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"逐架")
    args=p.parse_args()
    cases=load()
    native=UpstreamSearch()
    acceptance=ROOT/"执行批准.json"
    lock=pin(ROOT/"登记锁.json")
    provenance={"registration_sha256":lock,"selection_sha256":pin(ROOT/"户型选择清单.json"),
                "executing_library_sha256":pin(ROOT/"libhouseexpo_frontiers.so"),
                "workers":1,"rank_range":[61,84],"assigned_runs":72,"modes":MODES,
                "time_limit_s":1800,"physics_hz":120,"horizontal_radius_m":RADIUS,
                "altitude_for_online_samples_m":ALTITUDE,"python":platform.python_version(),
                "machine":platform.machine(),"pybullet":version("pybullet"),"numpy":version("numpy")}
    if not args.run:
        print(json.dumps({**provenance,"physical_flights_started":0}))
        return
    approval=read(acceptance)
    assert approval["registration_sha256"]==lock and approval["authorized_runs"]==72
    args.out.mkdir(parents=True,exist_ok=False)
    for mode in MODES:
        (args.out/mode).mkdir()
    provenance.update(started_utc=datetime.now(timezone.utc).isoformat(),approval_sha256=pin(acceptance))
    (args.out/"环境.json").write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+"\n")
    with (args.out/"完成.jsonl").open("w",buffering=1) as output:
        for item in cases:
            for mode in MODES:
                result=run(mode,item,args.out,native)
                msg=encode(result)
                output.write(msg+"\n")
                print(msg,flush=True)


if __name__=="__main__":
    main()
