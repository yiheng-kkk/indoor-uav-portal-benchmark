"""Run a paired immediate-return comparison with exactly one scheduler patch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np
import pybullet as pb


FROZEN_SHA = "f02845668ecfa3f6ff4b025c82fa97fb1a5e6856bc7d27efc44eef5d1aa12554"
RETRY_SHA = "b6c2c34851a2abd1aa763d55b8eaf03b28112c9fd52a5ccb3521cd880887b25b"
MODES = ("global_reset", "view_signature")
SELECTION_SHA = "a289c2abcacf424faddd88e80dccf3147d00cb56dcbb6805f9f14db17fc2203a"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_module(name, source):
    spec = importlib.util.spec_from_file_location(name,source)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def run_flight(inputs):
    variant, module, geometry, output = inputs
    planner = load_module(variant, module)
    receipt = planner.run((geometry,"frontier_return",output/variant,1800*120))
    return {**receipt,"variant":variant}


def make_overlay(original, overlay, patch_path):
    shutil.copyfile(original,overlay)
    subprocess.run(["patch","--batch","-d",str(overlay.parent),"-p1","-i",str(patch_path.resolve())],
                   check=True,stdout=sys.stderr)
    assert sha(overlay) == RETRY_SHA


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--original",type=Path,required=True)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--selection-manifest",type=Path,required=True,
                        help="frozen HouseExpo selection manifest with ranks 13 to 24")
    parser.add_argument("--check",action="store_true",
                        help="validate geometry, frozen sources and patch without starting a flight")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=4,choices=(1,2,3,4))
    args = parser.parse_args()
    original = args.original.resolve()
    assert sha(args.selection_manifest) == SELECTION_SHA
    selection = json.loads(args.selection_manifest.read_bytes())
    chosen = selection["selected"]
    assert [s["rank"] for s in chosen] == list(range(13,25))
    assert not {s["house_id"] for s in chosen}.intersection(selection["prior_ids"])
    expected = {s["house_id"]+".json":s["scene_sha256"] for s in chosen}
    files = sorted(args.inputs.glob("*.json"))
    local_hashes = {f.name:sha(f) for f in files}
    assert sha(original) == FROZEN_SHA and len(files)==12 and local_hashes == expected
    plant = Path(load_module("verified_planner",original).rigid.__file__)
    plant_hash = sha(plant)
    geometry_model_hash = sha(plant.with_name("benchmark.py"))
    assert plant_hash == "0e731cea33748fdc0268a4f79659e86920803a1a806390fc24e44d9da2c704ca"
    assert geometry_model_hash == "0fcc16242af4f88b6f87be70950abe8afaca2db92c476de6ddaad966aadeb67f"
    patch_path = Path(__file__).with_name("frontier_retry.patch")
    if args.check:
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            overlay = Path(temp)/"run_houseexpo.py"
            make_overlay(original,overlay,patch_path)
            load_module("checked_candidate",overlay)
        print(json.dumps({"source_sha256":FROZEN_SHA,"candidate_sha256":RETRY_SHA,
                          "selection_manifest_sha256":SELECTION_SHA,
                          "geometry_count":len(files),"planned_flights":2*len(files),
                          "started_flights":0}))
        return
    root = args.output
    root.mkdir(parents=True,exist_ok=False)
    source = root/"source"
    source.mkdir()
    overlay = source/"run_houseexpo.py"
    make_overlay(original,overlay,patch_path)
    for mode in MODES:
        (root/mode).mkdir()
    env = {
        "execution_arm":"frontier_return", "variants":MODES,
        "absolute_time_budget_s":1800, "physics_step_hz":120, "worker_count":args.workers,
        "source_sha256":{"global_reset":FROZEN_SHA,"view_signature":RETRY_SHA,
                         "patch":sha(patch_path),"pair_runner":sha(Path(__file__)),
                         "physical_plant":plant_hash,"geometry_model":geometry_model_hash},
        "python":platform.python_version(), "machine":platform.machine(),
        "numpy":np.__version__, "pybullet":version("pybullet"),"pybullet_api":pb.getAPIVersion(),
        "geometry_sha256":local_hashes, "geometry_manifest_sha256":sha(args.selection_manifest),
    }
    (root/"run_manifest.json").write_text(json.dumps(env,indent=2)+"\n")
    jobs = [(mode,module,geometry,root) for geometry in files
            for mode,module in zip(MODES,(original,overlay))]
    with (root/"batch_exits.jsonl").open("w", buffering=1) as ledger:
        with ProcessPoolExecutor(max_workers=args.workers) as workers:
            for status in workers.map(run_flight,jobs):
                line = json.dumps(status)
                ledger.write(line+"\n")
                print(line,flush=True)


if __name__=="__main__":
    main()
