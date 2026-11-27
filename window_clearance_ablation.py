"""Matched-window ablation using the published rigid-body runner.

The intervention changes only whether a rejected vertical scan is enforced.
Both variants evaluate identical vertical rays and log their decisions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path

import pybullet as pb

import rigid_room


class LoggedPlant(rigid_room.QuadrotorPlant):
    def __init__(self, *args, enforce_vertical, **kwargs):
        super().__init__(*args, **kwargs)
        self.enforce_vertical = enforce_vertical
        self.vertical_decisions = []
        self.first_obstacle_contact = None

    def clear_vertical(self, position, src_z, dst_z):
        feasible = super().clear_vertical(position, src_z, dst_z)
        allowed = feasible or not self.enforce_vertical
        self.vertical_decisions.append({
            "time_s": self.t,
            "origin_xy_m": position.tolist(),
            "from_z_m": float(src_z),
            "candidate_z_m": float(dst_z),
            "vertical_check_clear": feasible,
            "adjustment_allowed": allowed,
        })
        return allowed

    def step(self, *args, **kwargs):
        try:
            return super().step(*args, **kwargs)
        except rigid_room.InvalidFlight as error:
            if str(error) != "geometry_contact":
                raise
            contacts = pb.getContactPoints(bodyA=self.vehicle, physicsClientId=self.client)
            pos, _, orientation, _ = self.state()
            self.first_obstacle_contact = {
                "time_s": self.t,
                "body_xyz_m": pos.tolist(),
                "orientation_xyzw": list(orientation),
                "bodies": [
                    {
                        "aabb_m": pb.getAABB(contact[2], physicsClientId=self.client),
                        "point_on_obstacle_m": contact[6],
                    }
                    for contact in contacts if contact[2] in self.box_ids
                ],
            }
            raise

    def metrics(self):
        return {
            **super().metrics(),
            "vertical_decisions": self.vertical_decisions,
            "first_obstacle_contact": self.first_obstacle_contact,
        }


def run(task):
    layout, seed, enforce_vertical = task
    original_plant = rigid_room.QuadrotorPlant
    rigid_room.QuadrotorPlant = partial(LoggedPlant, enforce_vertical=enforce_vertical)
    try:
        result = rigid_room.flight((layout, seed, "near_entry", False, True, True))
    finally:
        rigid_room.QuadrotorPlant = original_plant
    result["enforce_vertical"] = enforce_vertical
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    tasks = [
        (layout, seed, enforce_vertical)
        for layout in rigid_room.LAYOUTS
        for seed in range(args.seeds)
        for enforce_vertical in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        result = list(executor.map(run, tasks))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "traces.json.gz").open("wb") as output:
        with gzip.GzipFile(filename="", mode="wb", fileobj=output, mtime=0) as file:
            file.write(json.dumps(result, separators=(",", ":"), allow_nan=False).encode())
    rows = [{k: v for k, v in row.items() if k != "trace"} for row in result]
    (args.out / "records.json").write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
    for r in rows:
        print(r["layout"], r["seed"], r["enforce_vertical"], r["physical_status"],
              r["success"], round(r["physical_sim_time_s"], 3))


if __name__ == "__main__":
    main()
