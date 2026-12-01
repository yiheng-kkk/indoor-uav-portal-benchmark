"""Paired equal-envelope collision benchmark on independent aperture draws."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import math
import random

import numpy as np
import pybullet as pb

import aperture_sweep_experiment as source


SEED = 2026120104
STRATA = ("wide_traverse", "boundary_traverse", "clear_climb", "lintel_climb")
ENVELOPES = {"nominal": (source.RADIUS, source.HALF_HEIGHT), "expanded": (.189, .084)}
PER_STRATUM = 60


def cases():
    rng = random.Random(SEED)
    for kind in STRATA:
        for _ in range(PER_STRATUM):
            depth = rng.uniform(.14, .56)
            sill = rng.uniform(.55, .76)
            angle = rng.uniform(-.66, .66)
            skew = math.tan(angle)
            offset = rng.uniform(-.018, .018)
            if kind.endswith("traverse"):
                start_x, end_x = -.5 * depth - .45, .5 * depth + .45
                start_y = offset + start_x * skew
                end_y = offset + end_x * skew
                if kind == "wide_traverse":
                    width, height = rng.uniform(.50, .81), rng.uniform(.22, .44)
                else:
                    width = 2 * (source.RADIUS + abs(offset) + .5 * depth * abs(skew) + rng.uniform(-.055, .025))
                    height = rng.uniform(.086, .175)
                start_z = 1.27
                end_z = sill + height / 2 + rng.uniform(-.012, .012)
            else:
                width, height = rng.uniform(.46, .67), rng.uniform(.24, .40)
                start_x, end_x = depth / 2 - rng.uniform(.02, .07), depth / 2 + .53
                start_y, end_y = offset, offset + .17 * skew
                start_z = sill + .090
                end_z = (sill + .63 * height if kind == "clear_climb"
                         else sill + height - source.HALF_HEIGHT + rng.uniform(-.022, .033))
            yield {"kind": kind, "depth": depth, "width": width, "sill": sill,
                   "lintel": sill + height, "phase": rng.uniform(-math.pi, math.pi),
                   "start": (start_x, start_y, start_z), "end": (end_x, end_y, end_z)}


def distances_clear(stages, boxes, radius, half_height):
    for start, end in stages:
        for lo, hi in boxes.values():
            overlap = source.interval(start[2], end[2], lo[2]-half_height, hi[2]+half_height)
            if overlap is None:
                continue
            a, b = (start[:2] + u * (end-start)[:2] for u in overlap)
            if source.segment_rectangle_square(a, b, lo[:2], hi[:2]) <= radius**2:
                return False
    return True


def rays_clear(client, stages, radius, half_height):
    start, pivot = stages[0]
    _, end = stages[1]
    tangent = end[:2] - pivot[:2]
    normal = np.array((-tangent[1], tangent[0])) / np.linalg.norm(tangent)
    ring = [(radius * math.cos(i * math.pi / 4), radius * math.sin(i * math.pi / 4))
            for i in range(8)]
    vertical_offsets = [(x, y, z) for (x, y), z in product(
        [(0., 0.)] + ring, (-half_height, half_height))]
    horizontal_offsets = [(*normal * x, z) for x, z in product(
        (-radius, 0., radius), (-half_height, 0., half_height))]
    beginnings = [start + off for off in vertical_offsets] + [pivot + off for off in horizontal_offsets]
    endings = [pivot + off for off in vertical_offsets] + [end + off for off in horizontal_offsets]
    hits = pb.rayTestBatch(beginnings, endings, physicsClientId=client)
    return all(hit[0] < 0 for hit in hits)


def trial(task):
    case, scenario = task
    start, end = np.array(scenario["start"]), np.array(scenario["end"])
    pivot = np.array([*start[:2], end[2]])
    stages = ((start, pivot), (pivot, end))
    boxes = source.bounds(scenario["depth"]/2, scenario["width"]/2, scenario["sill"], scenario["lintel"])
    client = pb.connect(pb.DIRECT)
    try:
        references = {}
        for label, (lo, hi) in boxes.items():
            lo, hi = np.array(lo), np.array(hi)
            shape = pb.createCollisionShape(pb.GEOM_BOX, halfExtents=(hi-lo)/2, physicsClientId=client)
            references[label] = pb.createMultiBody(0., shape, basePosition=(hi+lo)/2, physicsClientId=client)
        decisions = {}
        for name, (radius, half_height) in ENVELOPES.items():
            decisions["ray_" + name] = rays_clear(client, stages, radius, half_height)
            decisions["sweep_" + name] = distances_clear(stages, boxes, radius, half_height)
        shape = pb.createCollisionShape(pb.GEOM_CYLINDER, radius=source.RADIUS,
                                        height=2*source.HALF_HEIGHT, physicsClientId=client)
        vehicle = pb.createMultiBody(.52, shape, physicsClientId=client)
        output = []
        for perturbed in (False, True):
            contact = {}
            for step in (.002, .001):
                source.STEP = step
                contact[step] = source.contact_reference(client, vehicle, references, stages,
                                                         scenario["phase"], perturbed)
            output.append({"case": case, **scenario, "perturbed": perturbed, **decisions,
                           "contact_at_2mm": contact[.002]["contact"], **contact[.001]})
        return output
    finally:
        source.STEP = .002
        pb.disconnect(client)


def aggregate(rows):
    decisions = tuple(f"{method}_{env}" for method, env in product(("ray", "sweep"), ENVELOPES))
    for perturbed, kind in product((False, True), (*STRATA, "all")):
        selected = [r for r in rows if r["perturbed"] == perturbed and (kind == "all" or r["kind"] == kind)]
        for method in decisions:
            initial = sum(r["contact_progress"] is not None and float(r["contact_progress"]) == 0.
                          for r in selected)
            yield {"perturbed": perturbed, "kind": kind, "method": method, "n": len(selected),
                   "initial_contact": initial, "contact_free": sum(not r["contact"] for r in selected),
                   "admitted": sum(r[method] for r in selected),
                   "admitted_contact": sum(r[method] and r["contact"] for r in selected),
                   "rejected_contact_free": sum(not r[method] and not r["contact"] for r in selected),
                   "step_disagreements": sum(r["contact"] != r["contact_at_2mm"] for r in selected)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "等包络留出逐条.csv"
    if args.summarize_only:
        flag_fields = ("perturbed", "ray_nominal", "ray_expanded", "sweep_nominal",
                       "sweep_expanded", "contact_at_2mm", "contact")
        with path.open(encoding="utf-8") as raw:
            rows = list(csv.DictReader(raw))
        for row in rows:
            for name in flag_fields:
                value = row[name]
                assert value in ("True", "False")
                row[name] = value == "True"
            row["contact_progress"] = float(row["contact_progress"]) if row["contact_progress"] else None
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [r for pair in pool.map(trial, enumerate(cases()), chunksize=2) for r in pair]
        with path.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    assert len(rows) == 2 * len(STRATA) * PER_STRATUM
    assert len({(r["case"], r["perturbed"]) for r in rows}) == len(rows)
    results = list(aggregate(rows))
    summary = {"bullet": version("pybullet"), "source_sha256": {
                   s.name: sha256(s.read_bytes()).hexdigest()
                   for s in (Path(__file__), Path(source.__file__))},
               "rows": len(rows), "geometries": len(rows) // 2, "seed": SEED,
               "records_sha256": sha256(path.read_bytes()).hexdigest(), "groups": results}
    (args.out / "等包络留出汇总.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps([r for r in results if r["kind"] == "all"], indent=2))


if __name__ == "__main__":
    main()
