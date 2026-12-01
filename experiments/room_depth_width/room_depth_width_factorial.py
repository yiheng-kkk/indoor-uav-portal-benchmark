"""Frozen 2 × 2 × 2 room-depth, door-width and entry-confirmation experiment."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
from datetime import datetime, timezone
import gzip
from hashlib import sha256
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
import platform
import random
import sys
from time import monotonic
from unittest.mock import patch

import benchmark
import entry_confirmation_ablation as ablation
import online_aperture_rigid_trials as trials
from online_aperture_experiment import REGIMES, RangeSensor
import rigid_room
import room_depth_sensitivity as scoring


SEEDS = tuple(range(2026120211, 2026120223))
DEPTHS = {"shallow": 0, "deep": 4}
WIDTHS = {"narrow": 3, "wide": 5}
RULES = ("crossing", "depth")
BANDS = ((3, 9, -1), (11, 17, -1), (19, 25, -1), (3, 11, 1), (15, 24, 1))
HOME = (18, 3)
PLANT_SEED = 2026120201
SOURCES = ("benchmark.py", "entry_confirmation_ablation.py", "online_aperture_experiment.py",
           "online_aperture_rigid_trials.py", "rigid_room.py", "room_depth_sensitivity.py",
           "room_depth_width_factorial.py", "room_depth_width_effects.py")
PHYSICS_POSE_COLUMNS = ("sim_s", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw",
                        "vx_mps", "vy_mps", "vz_mps", "wx_radps", "wy_radps",
                        "wz_radps", "rotor_1_n", "rotor_2_n", "rotor_3_n",
                        "rotor_4_n", "phase")
HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def geometry(depth_kind, width_kind, seed):
    """The shared seed jitters the five room depths before applying the +4 treatment."""
    random_depth = random.Random(seed)
    room_depths = tuple(random_depth.randint(5, 7) + DEPTHS[depth_kind] for _ in BANDS)
    cells = benchmark.square((16, 2), (20, 27))
    rooms, portals = [], []
    half_gate = WIDTHS[width_kind] // 2
    for (low, high, side), d in zip(BANDS, room_depths):
        center = (low + high) // 2
        outer_x = 15 if side < 0 else 21
        room_x0, room_x1 = sorted((outer_x + side, outer_x + side * d))
        room = benchmark.square((room_x0, low), (room_x1, high))
        gate = benchmark.Portal(tuple(((outer_x, y), (outer_x + side, y))
                                      for y in range(center-half_gate, center+half_gate+1)),
                                (side, 0))
        cells.update(room)
        cells.update(a for a, _ in gate.crossing)
        rooms.append(frozenset((x, y) for x, y in room if (x - outer_x) * side >= 3))
        portals.append(gate)
    return benchmark.Scenario(cells, tuple(rooms), tuple(portals), HOME), room_depths


def portal_json(portal):
    return {"normal": portal.normal, "crossing": portal.crossing}


def geometry_table():
    table = []
    for seed, depth, width in product(SEEDS, DEPTHS, WIDTHS):
        s, depths = geometry(depth, width, seed)
        label = {"seed": seed, "depth": depth, "width": width, "depth_cells_by_room": depths,
                 "door_width_cells": WIDTHS[width], "door_clear_height_m": rigid_room.WALL_HEIGHT,
                 "grid_m": benchmark.GRID_STEP_M, "home_cell": HOME, "free_cells": sorted(s.cells),
                 "physical_doors": [portal_json(g) for g in s.portals],
                 "region_first": [sorted(c) for c in scoring.regions(s, 1)],
                 "region_third": [sorted(c) for c in scoring.regions(s, 3)]}
        table.append(label)
    shallow_narrow = [tuple(r["depth_cells_by_room"]) for r in table
                      if r["depth"] == "shallow" and r["width"] == "narrow"]
    assert len(set(shallow_narrow)) == len(SEEDS)
    return table


def source_hashes():
    return {name: digest(HERE / name) for name in SOURCES}


def freeze(out):
    out.mkdir(parents=True, exist_ok=True)
    locked = out / "冻结.json"
    protocol = out / "冻结协议.md"
    if locked.exists():
        raise FileExistsError(locked)
    data = HERE.parent / "数据"
    previous = {}
    for path in sorted(data.rglob("*.csv")):
        with path.open(encoding="utf-8-sig", errors="replace", newline="") as f:
            rows = csv.DictReader(f)
            if "seed" not in (rows.fieldnames or ()):
                continue
            seeds = sorted({int(row["seed"]) for row in rows if (row.get("seed") or "").isdigit()})
        if seeds:
            if set(seeds) & set(SEEDS):
                raise ValueError(f"Seed already used: {path}")
            previous[str(path.relative_to(data))] = {"seeds": seeds, "sha256": digest(path)}
    assert previous
    geometries = out / "冻结几何.json"
    write_json(geometries, geometry_table())
    plan = {"first_frozen_utc": datetime.now(timezone.utc).isoformat(),
            "seed_blocks": SEEDS, "design": [list(DEPTHS), list(WIDTHS), list(RULES)],
            "n": len(SEEDS)*len(DEPTHS)*len(WIDTHS)*len(RULES),
            "home_cell": HOME, "corridor_x": [16, 20], "corridor_y": [2, 27],
            "room_bands": BANDS, "depth_addition_cells": DEPTHS,
            "door_width_cells": WIDTHS, "door_vertical_geometry": "full-height; no sill or lintel boxes",
            "interior_partitions": 0, "grid_m": benchmark.GRID_STEP_M,
            "sensor": "nominal, online occupancy only", "sensor_params": REGIMES["nominal"],
            "method": "near_entry", "common_target_depth_cells": 3, "exploration_edge_limit": 800,
            "wind": True, "common_plant_wind_phase_seed": PLANT_SEED,
            "guard": True, "compensate": True, "compensate_takeoff": True,
            "endpoint_primary": "first_row_closed",
            "endpoints_secondary": ["third_row_closed", "physical_sim_time_s", "raw_path_length_m",
                                   "physical_obstacle_contact", "online_exact_doors_seen"],
            "effects": "depth confirmation minus crossing; paired seed; deep minus shallow, wide minus narrow, and mixed interaction",
            "uncertainty": {"seed_block_bootstrap_reps": 20000, "seed": 2026120277,
                            "interval_is_exploratory": True, "skip_interval_for_constant_block_contrast": True},
            "previous_room_result_seed_audit": previous, "geometry_sha256": digest(geometries),
            "protocol_sha256": digest(protocol), "source_sha256": source_hashes()}
    write_json(locked, plan)


class AllDoorPlant(rigid_room.QuadrotorPlant):
    """Build the same plant and omit the two fixed legacy window assemblies."""

    def __init__(self, scene, seed, *args, **kwargs):
        build = replace(scene, portals=tuple(
            benchmark.Portal((), gate.normal) if k in (1, 4) else gate
            for k, gate in enumerate(scene.portals)))
        super().__init__(build, PLANT_SEED, *args, **kwargs)
        self.scenario = scene
        self.pose = []
        self.joint_count = rigid_room.pb.getNumJoints(self.vehicle, physicsClientId=self.client)

    def step(self, *args, **kwargs):
        count = len(self.trace)
        try:
            return super().step(*args, **kwargs)
        finally:
            if len(self.trace) != count:
                p, velocity, quaternion, omega = self.state()
                self.pose.append([self.t, *p.tolist(), *quaternion, *velocity.tolist(),
                                  *omega.tolist(), *self.rotors.tolist(), self.last_mode])

    def metrics(self):
        return {**super().metrics(), "native_pose_columns": PHYSICS_POSE_COLUMNS,
                "native_pose": self.pose, "body_joint_count": self.joint_count}


def truth_label_isolation(out):
    """Verify the planner and detector keep identical outputs when truth labels are blanked."""
    rows = []
    for seed, depth, width, rule in product(SEEDS, DEPTHS, WIDTHS, RULES):
        scene, _ = geometry(depth, width, seed)
        redacted = replace(scene, rooms=tuple(frozenset() for _ in scene.rooms), portals=())
        observations = []
        for view in (scene, redacted):
            sensor = RangeSensor(view, *REGIMES["nominal"], seed)
            result = benchmark.execute("factorial", seed, "near_entry", sensor=sensor, ledger_type=ablation.ARMS[rule])
            flags = ("path", "status", "portal_detections", "portal_confirmations", "trajectory_home")
            observations.append(({key: result[key] for key in flags}, sensor.detected))
        if observations[0] != observations[1]:
            raise ValueError(f"Truth labels changed a decision in {(seed, depth, width, rule)}")
        rows.append({"seed": seed, "depth": depth, "width": width, "rule": rule,
                     "matching_discrete_path_status_and_gate_stream": True})
    write_json(out / "真值隔离核验.json", rows)


def trial(task):
    seed, depth, width, rule, file = task
    scene, _ = geometry(depth, width, seed)
    label_blind = replace(scene, portals=())
    sensing = []

    class ObservedNominal(trials.SensedRange):
        def __init__(self, scenario, radius, **kwargs):
            assert scenario is scene and kwargs["condition"] == "nominal" and not kwargs["ideal"]
            super().__init__(label_blind, radius, **kwargs)
            self.reads = 0
            self.observed_geometries = {}
            sensing.append(self)

        def read(self, p):
            known_free, known_walls, detections = super().read(p)
            self.reads += 1
            for gate in detections:
                event = self.observed_geometries.setdefault(gate, {"first_sensor_read": self.reads,
                    "first_viewpoint_cell": p, "reports": 0})
                event["reports"] += 1
            return known_free, known_walls, detections

    def same_scene(family, actual_seed):
        assert family == "factorial" and actual_seed == seed
        return scene

    with (patch.object(rigid_room, "create_layout", same_scene),
          patch.object(trials, "create_layout", same_scene),
          patch.object(ablation, "create_layout", same_scene),
          patch.object(rigid_room, "QuadrotorPlant", AllDoorPlant),
          patch.object(trials, "SensedRange", ObservedNominal)):
        row = ablation.trial(("factorial", seed, "nominal", rule))
    if len(sensing) != 1 or row["body_joint_count"] != 0:
        raise ValueError("Unexpected sensor or rigid-body construction")
    if not row["trace"] or len(row["trace"]) != len(row["native_pose"]):
        raise ValueError("Pose sampling differs from original physical trace")
    first, first_closed = scoring.score(row, 1, tuple(scoring.regions(scene, 1)))
    third, third_closed = scoring.score(row, 3, tuple(scoring.regions(scene, 3)))
    assert first_closed == row["first_row_closure"] and third_closed == row["three_row_closure"]
    truth = set(scene.portals)
    sensor = sensing[0]
    observed = sensor.observed_geometries
    exact = set(observed) & truth
    row.update(geometry_depth=depth, door_width=width, first_row_closed=first_closed,
               third_row_closed=third_closed, first_entry_count=len(first), third_entry_count=len(third),
               physical_first_first_row_s=first, physical_first_third_row_s=third,
               online_sensor_read_count=sensor.reads, online_exact_doors_seen=len(exact),
               online_truth_doors_missed=len(truth-exact), online_extra_segment_geometries=len(set(observed)-truth),
               online_door_reports=[{**portal_json(gate), **event, "exact_match_after_run": gate in truth}
                                    for gate, event in observed.items()])
    temporary = file.with_suffix(".tmp")
    with gzip.GzipFile(temporary, "wb", mtime=0) as stream:
        stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False).encode())
    temporary.replace(file)
    print(seed, depth, width, rule, first_closed, third_closed, row["physical_status"], flush=True)
    return str(file)


def run(out, workers):
    plan = json.loads((out / "冻结.json").read_text())
    assert plan["source_sha256"] == source_hashes()
    assert plan["geometry_sha256"] == digest(out / "冻结几何.json")
    assert plan["protocol_sha256"] == digest(out / "冻结协议.md")
    assert tuple(plan["seed_blocks"]) == SEEDS and plan["n"] == 96
    raw = out / "原始架次"
    raw.mkdir(exist_ok=True)
    tasks = [(seed, depth, width, rule, raw / f"{seed}_{depth}_{width}_{rule}.json.gz")
             for seed, depth, width, rule in product(SEEDS, DEPTHS, WIDTHS, RULES)]
    if not (out / "真值隔离核验.json").exists():
        truth_label_isolation(out)
    start = monotonic()
    todo = [task for task in tasks if not task[-1].exists()]
    with ProcessPoolExecutor(workers) as pool:
        for _ in pool.map(trial, todo, chunksize=1):
            pass
    if any(not t[-1].exists() for t in tasks):
        raise ValueError("Missing preregistered attempt")
    receipt = {"platform": platform.platform(), "python": platform.python_version(),
               "numpy": version("numpy"), "pybullet": version("pybullet"), "workers": workers,
               "run_seconds_excluding_truth_check": monotonic()-start, "scheduled": len(tasks),
               "executed_in_this_invocation": len(todo),
               "raw_sha256": {f.name: digest(f) for *_, f in tasks}}
    write_json(out / "执行收据.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, choices=(2, 3, 4), default=4)
    parser.add_argument("phase", choices=("freeze", "run"))
    args = parser.parse_args()
    if args.phase == "freeze":
        freeze(args.out)
    else:
        run(args.out, args.workers)


if __name__ == "__main__":
    main()
