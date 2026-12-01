"""Compute positional tolerances for the occupancy witnesses on acquired map queries."""
import argparse
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


def room_slack(centers, boxes, index):
    """Signed distance left after allowing the body radius and the online witness radius."""
    if not len(centers):
        return np.empty(0)
    x, y = centers.T
    left, bottom, right, top = boxes[index]
    margin = np.minimum.reduce((x-left, y-bottom, right-x, top-y))
    for j, (xmin, ymin, xmax, ymax) in enumerate(boxes):
        if j == index:
            continue
        dx = np.maximum(np.maximum(xmin-x, x-xmax), 0.)
        dy = np.maximum(np.maximum(ymin-y, y-ymax), 0.)
        margin = np.minimum(margin, np.hypot(dx, dy))
    return margin - 0.75 - math.hypot(0.165, 0.045)


def load_events(path):
    selected = {}
    with gzip.open(path, "rt") as src:
        for line in src:
            ev = json.loads(line)
            if ev["event"] != "footprint_query":
                continue
            if ev["first_upstream_exhaustion"]:
                selected["first_exhausted"] = ev
            if ev["status"] == "all_known_reachable_covered" and "complete" not in selected:
                selected["complete"] = ev
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    folder = args.experiment
    scores_file = folder / "逐架离线评分.json"
    scores = json.loads(scores_file.read_bytes())
    assert len(scores["cases"]) == 24
    rows = []
    matched = []
    for case in scores["cases"]:
        house = case["house_id"]
        geometry = json.loads((folder / "户型" / (house + ".json")).read_bytes())
        boxes = [r["box_m"] for r in json.loads(
            (folder / "离线房区" / (house + ".json")).read_bytes())["evaluation_rooms"]]
        result = case["scores"]["nearest"]
        if not result["evaluable"]:
            continue
        raw = folder / "逐架/nearest" / (house + "__frontier_return") / "footprint.jsonl.gz"
        assert sha256(raw.read_bytes()).hexdigest() == result["footprint_log_sha256"]
        events = load_events(raw)
        for phase, ev in events.items():
            registered = result["footprint"][phase]
            assert ev["step"] == registered["step"]
            samples = np.array(ev["covered_center_witness_steps"], dtype=int).reshape(-1, 3)
            centers = samples[:, :2] * geometry["grid_m"]
            count = 0
            for idx, region in enumerate(registered["room_certificate"]["regions"]):
                slacks = room_slack(centers, boxes, idx)
                best = int(slacks.argmax()) if len(slacks) else None
                delta = float(slacks[best]) if best is not None else None
                proven = delta is not None and delta > 0.
                assert proven == (region["witness"] is not None)
                count += proven
                rows.append({"rank":case["rank"], "house_id":house, "phase":phase,
                             "query_step":ev["step"], "region":idx+1,
                             "max_extra_translation_m":delta,
                             "center_x_cell":None if best is None else int(samples[best, 0]),
                             "center_y_cell":None if best is None else int(samples[best, 1]),
                             "position_witness_step":None if best is None else int(samples[best, 2]),
                             "footprint_log_sha256":result["footprint_log_sha256"]})
            assert count == registered["room_certificate"]["proved_regions"]
        if "first_exhausted" in events and "complete" in events:
            matched.append(case["rank"])
    with (folder/"到访位置与区域配准裕量.csv").open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    checks = {}
    for phase in ("first_exhausted", "complete"):
        group = [r for r in rows if r["rank"] in matched and r["phase"] == phase]
        checks[phase] = {"house_region_records":len(group), "certified_by_extra_error_m": {
            str(t):sum(r["max_extra_translation_m"] is not None and r["max_extra_translation_m"] > t
                       for r in group) for t in (0., 0.10, 0.25, 0.50)}}
    report = {"method":"Post hoc geometry sensitivity. Bounds apply to horizontal position error plus independent rigid translations of the scoring rectangles. Layouts were not perturbed or reflown.",
              "arm":"nearest", "matched_plan_ranks":matched, "groups":checks,
              "all_query_region_rows":len(rows), "assigned_plans":24,
              "scores_sha256":sha256(scores_file.read_bytes()).hexdigest()}
    (folder/"到访位置裕量复算.json").write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")


if __name__ == "__main__":
    main()

