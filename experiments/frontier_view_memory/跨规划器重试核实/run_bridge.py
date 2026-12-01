"""One-process, three-arm simulation using an actual upstream C++ frontier core."""
import argparse
from datetime import datetime,timezone
import gzip
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from time import process_time,perf_counter

import numpy as np
from bridge_policy import ROOT, MODES, ORIGINAL_MAP, UpstreamSearch, common, make_planner


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def load():
    lock=json.loads((ROOT/"登记锁.json").read_bytes())
    for rel,h in lock["sha256"].items():
        assert pin(ROOT/rel)==h,rel
    upstream=json.loads((ROOT/"上游源码锁.json").read_bytes())
    for item in upstream["files"]:
        assert pin(ROOT/item["local"])==item["sha256"],item["local"]
    manifest=json.loads((ROOT/"户型选择清单.json").read_bytes())
    rows=manifest["selected"]
    assert [x["rank"] for x in rows]==list(range(49,61))
    assert len({x["house_id"] for x in rows}.union(manifest["prior_ids"]))==60
    scenes=ROOT/"户型"
    assert len(list(scenes.glob("*.json")))==12
    for item in rows:
        assert pin(scenes/(item["house_id"]+".json"))==item["scene_sha256"]
    return rows


def run(mode,item,out,kernel):
    house=item["house_id"]
    entry=out/mode/(house+"__frontier_return")
    trace=out/mode/(house+".temporary.jsonl.gz")
    tic,w=process_time(),perf_counter()
    with gzip.open(trace,"wt",compresslevel=3) as fp:
        def emit(event):
            fp.write(json.dumps(event,separators=(",",":"),allow_nan=False,
                default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+"\n")
        common.ViewedMap=make_planner(mode,kernel,emit)
        try:
            record=common.run((ROOT/"户型"/f"{house}.json","frontier_return",out/mode,1800*120))
        except Exception as error:
            entry.mkdir(parents=True,exist_ok=True)
            (entry/"infrastructure_failure.json").write_text(json.dumps({
                "type":type(error).__name__,"detail":str(error)},indent=2)+"\n")
            record={"source":entry.name,"mode":mode,"house_id":house,"terminal":"execution_error",
                    "physical_s":None}
        finally:
            common.ViewedMap=ORIGINAL_MAP
    trace.rename(entry/"native_plans.jsonl.gz")
    timing={"rank":item["rank"],"mode":mode,"house_id":house,
            "process_cpu_s":process_time()-tic,"sequential_wall_s":perf_counter()-w}
    (entry/"timing.json").write_text(json.dumps(timing,indent=2)+"\n")
    return {"mode":mode,"rank":item["rank"],**record}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", action="store_true",help="begin the frozen 36 assigned slots, once authorized")
    p.add_argument("--out", type=Path,default=ROOT/"逐架")
    args=p.parse_args()
    rows=load()
    kernel=UpstreamSearch()
    if not args.run:
        print(json.dumps({"physical_flights_started":0,"planned_slots":36,"houses":len(rows),
                          "workers":1,"rank_range":[49,60],
                          "registration_sha256":pin(ROOT/"登记锁.json"),
                          "executing_compiled_kernel_sha256":pin(ROOT/"libhouseexpo_frontiers.so")}))
        return
    args.out.mkdir(parents=True,exist_ok=False)
    for mode in MODES:
        (args.out/mode).mkdir()
    env={"opened_utc":datetime.now(timezone.utc).isoformat(),"modes":MODES,"workers":1,
         "physics_hz":120,"time_budget_s":1800,"fixed_count":36,
         "registration_sha256":pin(ROOT/"登记锁.json"),
         "selection_sha256":pin(ROOT/"户型选择清单.json"),
         "interpreter":platform.python_version(),"arch":platform.machine(),
         "pybullet":version("pybullet"),"numpy":version("numpy"),
         "library_sha256":pin(ROOT/"libhouseexpo_frontiers.so")}
    (args.out/"环境.json").write_text(json.dumps(env,indent=2)+"\n")
    with (args.out/"完成.jsonl").open("w",buffering=1) as ledger:
        for item in rows:
            for mode in MODES:
                record=run(mode,item,args.out,kernel)
                blob=json.dumps(record)
                ledger.write(blob+"\n")
                print(blob,flush=True)


if __name__=="__main__":
    main()
