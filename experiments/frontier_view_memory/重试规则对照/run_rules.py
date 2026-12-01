"""Run the four preregistered retry policies on the same frozen HouseExpo executor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import platform
import sys
from time import perf_counter, process_time

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"执行源"
ARMS = ("global_reset","permanent","radius","view_signature")
SOURCE_SHA = {
    "global_reset.py":"f02845668ecfa3f6ff4b025c82fa97fb1a5e6856bc7d27efc44eef5d1aa12554",
    "view_signature.py":"b6c2c34851a2abd1aa763d55b8eaf03b28112c9fd52a5ccb3521cd880887b25b",
    "rigid_room.py":"0e731cea33748fdc0268a4f79659e86920803a1a806390fc24e44d9da2c704ca",
    "benchmark.py":"0fcc16242af4f88b6f87be70950abe8afaca2db92c476de6ddaad966aadeb67f",
}
sys.path.insert(0,str(SOURCE))


def sha(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load_executor(mode):
    name = "view_signature" if mode=="view_signature" else "global_reset"
    label = f"houseexpo_{mode}"
    spec = importlib.util.spec_from_file_location(label,SOURCE/f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[label] = module
    spec.loader.exec_module(module)
    return module


def retry_map(module, mode):
    frozen_class = module.ViewedMap
    if mode in ("global_reset","view_signature"):
        return frozen_class
    assert mode in ("permanent","radius")

    class RetainedFailures(frozen_class):
        def update(self, measured_free, measured_wall, step):
            # Keep the original map, contradiction and safety updates. Isolate
            # only its global clear from the record of failed frontier targets.
            failures = self.tried
            if mode=="radius" and failures:
                fresh = measured_free.difference(self.free_at_step) | measured_wall.difference(self.wall_at_step)
            else:
                fresh = ()
            self.tried = set()
            try:
                result = super().update(measured_free, measured_wall, step)
            finally:
                self.tried = failures
            if fresh:
                # Exact squared integer test for a closed 4.5 m disk.
                radius_steps = round(module.RANGE/module.GRID)
                reenabled = {site for site in failures
                             if any((site[0]-x)**2+(site[1]-y)**2 <= radius_steps**2 for x,y in fresh)}
                failures.difference_update(reenabled)
            return result
    return RetainedFailures


def with_cpu_timing(map_class, totals):
    class TimedMap(map_class):
        def update(self, *inputs):
            start = process_time()
            try:
                return super().update(*inputs)
            finally:
                totals["map_update"][0] += 1
                totals["map_update"][1] += process_time()-start

        def routes(self, *inputs):
            start = process_time()
            try:
                return super().routes(*inputs)
            finally:
                totals["routes"][0] += 1
                totals["routes"][1] += process_time()-start

        def frontier(self, *inputs):
            start = process_time()
            try:
                return super().frontier(*inputs)
            finally:
                totals["frontier"][0] += 1
                totals["frontier"][1] += process_time()-start

    return TimedMap


def run_job(mode, item, inputs, output):
    module = load_executor(mode)
    house_id = item["house_id"]
    timing = {phase:[0,0.] for phase in ("map_update","routes","frontier")}
    module.ViewedMap = with_cpu_timing(retry_map(module,mode),timing)
    w,c = perf_counter(),process_time()
    try:
        result = module.run((inputs/f"{house_id}.json","frontier_return",output/mode,1800*120))
    except Exception as error:
        # Preserve the one assigned slot and any already-produced raw evidence.
        name = f"{house_id}__frontier_return"
        path = output/mode/name
        path.mkdir(parents=True,exist_ok=True)
        (path/"infrastructure_failure.json").write_text(json.dumps({
            "mode":mode,"house_id":house_id,"type":type(error).__name__,"detail":str(error)
        },indent=2)+"\n")
        result = {"house_id":house_id,"arm":"frontier_return","terminal":"execution_error",
                  "physical_s":None,"source":name}
    elapsed, cpu = perf_counter()-w, process_time()-c
    path = output/mode/result["source"]
    receipt = {"mode":mode,"rank":item["rank"],"house_id":house_id,
               "flight_process_cpu_s":cpu,"concurrent_wall_s":elapsed,
               "operations":{phase:{"calls":calls,"process_cpu_s":duration}
                             for phase,(calls,duration) in timing.items()}}
    (path/"timing.json").write_text(json.dumps(receipt,indent=2)+"\n")
    return {"mode":mode,"rank":item["rank"],**result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"逐架")
    parser.add_argument("--check",action="store_true")
    args = parser.parse_args()
    registration = read(ROOT/"执行冻结.json")
    for file,expected in registration["sha256"].items():
        assert sha(ROOT/file)==expected, file
    assert all(sha(SOURCE/f)==digest for f,digest in SOURCE_SHA.items())
    sel = read(ROOT/"户型选择清单.json")
    items = sel["selected"]
    assert [r["rank"] for r in items] == list(range(25,49))
    assert len({r["house_id"] for r in items}.union(sel["prior_ids"]))==48
    inputs = ROOT/"户型"
    assert len(list(inputs.glob("*.json")))==24
    for item in items:
        assert sha(inputs/f"{item['house_id']}.json")==item["scene_sha256"]
    if args.check:
        print(json.dumps({"same_source":SOURCE_SHA,"cohort":len(items),"planned_flights":4*len(items),
                          "workers":4,"physical_flights_started":0}))
        return
    output = args.output
    output.mkdir(parents=True,exist_ok=False)
    for mode in ARMS:
        (output/mode).mkdir()
    ledger = {"opened_utc":datetime.now(timezone.utc).isoformat(),"arms":ARMS,"workers":4,
              "time_budget_s":1800,"physics_hz":120,"registered_sha256":sha(ROOT/"执行冻结.json"),
              "selection_sha256":sha(ROOT/"户型选择清单.json"),"source_sha256":SOURCE_SHA,
              "interpreter":platform.python_version(),"architecture":platform.machine(),
              "numpy":version("numpy"),"pybullet":version("pybullet"),"complete_jobs_expected":96}
    (output/"批次环境.json").write_text(json.dumps(ledger,indent=2)+"\n")
    with (output/"完成.jsonl").open("w",buffering=1) as stream:
        with ProcessPoolExecutor(max_workers=4) as workers:
            jobs = [workers.submit(run_job,mode,item,inputs,output) for item in items for mode in ARMS]
            for job in as_completed(jobs):
                result = job.result()
                line = json.dumps(result)
                stream.write(line+"\n")
                print(line,flush=True)


if __name__=="__main__":
    main()
