"""Independent sanity tests for physical scans, route, contact, budget and trace."""
import argparse
import csv
import gzip
import itertools
import json
import math
from pathlib import Path


def read_trace(path, phase_limit=None):
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream):
            if phase_limit is not None and int(row["step"]) > phase_limit:
                break
            yield row


def prepare(root):
    root.mkdir()
    rectangular = set(itertools.product(range(5, 33), range(5, 12)))
    branch = set(itertools.product(range(26, 33), range(12, 32)))
    isolated = set(itertools.product(range(18, 23), range(18, 24)))
    data = {"house_id":"fixture_L", "seed":974115, "grid_m":.25, "home_cell":[8,8],
            "free_cells":sorted(rectangular|branch|isolated)}
    (root / "fixture_L.json").write_text(json.dumps(data)+"\n")


def audit(root, positive, negative):
    geometry = json.loads((root / "fixture_L.json").read_bytes())
    all_free = set(map(tuple, geometry["free_cells"]))
    out = []
    reference = None
    for arm in ("frontier_return", "uniform", "farthest"):
        valid = positive / f"fixture_L__{arm}"
        cutoff = negative / f"fixture_L__{arm}"
        f = json.loads((valid / "summary.json").read_bytes())
        c = json.loads((cutoff / "summary.json").read_bytes())
        seen = json.loads((valid / "observations.json").read_bytes())
        scan = {(x,y) for x,y,_,_ in seen["free"]}
        wall = {(x,y) for x,y,_,_ in seen["wall"]}
        assert scan <= all_free and not (wall & all_free) and not (scan & wall)
        assert (29,25) in scan and not any(18 <= x <= 22 and 18 <= y <= 23 for x,y in scan)
        stage = f["frontier_end"]
        trace_prefix = list(read_trace(valid / "trajectory.csv.gz", stage["step"]))
        if reference is None:
            reference = stage, trace_prefix
        else:
            assert reference == (stage, trace_prefix)
        last = None
        dwell = []
        for row in read_trace(valid / "trajectory.csv.gz"):
            if row["phase"] == "home":
                dwell.append(row)
            last = row
        assert f["terminal"] == "landed_motors_stopped" and not f["unexpected_contact"]
        assert int(last["step"]) == f["step"] and last["disarmed"] == "1" and last["floor_contact"] == "1"
        assert len(dwell) >= 360 and max(math.dist([float(r["x"]),float(r["y"])], [2.,2.]) for r in dwell[-360:]) < .1
        assert f["additional_edges_completed"] == (0 if arm == "frontier_return" else 64)
        assert c["terminal"] == "mission_budget_reached" and c["step"] == 120
        assert c["frontier_end"] is None and c["landing"] is None
        assert f["frontier_end"]["t_s"] > 3.0
        out.append({"arm":arm, "t_s":f["t_s"], "cuts_at_s":c["t_s"], "frontier":stage,
                    "scan_free":len(scan), "scan_walls":len(wall), "physical_m":f["path_3d_m"]})
    print(json.dumps({"verified":out}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--positive", type=Path)
    parser.add_argument("--negative", type=Path)
    args = parser.parse_args()
    if args.positive and args.negative:
        audit(args.root, args.positive, args.negative)
    else:
        prepare(args.root)


if __name__ == "__main__":
    main()
