"""Hold out map seeds and vary physical aperture height and disturbance."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import gzip
import json
import math
from pathlib import Path

import rigid_room
from window_clearance_ablation import LoggedPlant


# Bounds are window sill top and lintel bottom, both in metres.
OPENINGS = {
    "nominal": (0.63, 0.97),
    "lowered": (0.48, 0.925),
    "raised": (0.73, 1.09),
    "narrow": (0.69, 0.91),
    "blocked": (0.765, 0.84),
}


class AperturePlant(LoggedPlant):
    def __init__(self, *args, opening, **kwargs):
        self.sill, self.lintel = OPENINGS[opening]
        self.window_bodies = []
        super().__init__(*args, **kwargs)

    def box(self, xyz, size, track=True):
        x, y, z = xyz
        half_x, half_y, half_z = size
        surface = None
        if math.isclose(z + half_z, rigid_room.SILL_HEIGHT, abs_tol=1e-9):
            z, half_z = self.sill / 2, self.sill / 2
            surface = "sill"
        elif math.isclose(z - half_z, rigid_room.WINDOW_CEILING, abs_tol=1e-9):
            z = (self.lintel + rigid_room.WALL_HEIGHT) / 2
            half_z = (rigid_room.WALL_HEIGHT - self.lintel) / 2
            surface = "lintel"
        body_id = super().box((x, y, z), (half_x, half_y, half_z), track)
        if surface is not None:
            self.window_bodies.append({
                "surface": surface,
                "bottom_m": z - half_z,
                "top_m": z + half_z,
            })
        return body_id

    def metrics(self):
        return {**super().metrics(), "window_bodies": self.window_bodies}


def run(task):
    layout, seed, opening, wind, enforce_vertical = task
    previous = rigid_room.QuadrotorPlant
    rigid_room.QuadrotorPlant = partial(AperturePlant, opening=opening, enforce_vertical=enforce_vertical)
    try:
        row = rigid_room.flight((layout, seed, "near_entry", wind, True, True))
    finally:
        rigid_room.QuadrotorPlant = previous
    return {**row, "opening": opening, "enforce_vertical": enforce_vertical}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=8)
    parser.add_argument("--seeds", type=int, default=6)
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs = [
        (layout, seed, opening, wind, enforce_vertical)
        for layout in rigid_room.LAYOUTS
        for seed in range(args.first_seed, args.first_seed + args.seeds)
        for opening in OPENINGS
        for wind in (False, True)
        for enforce_vertical in (False, True)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, runs))
    args.out.mkdir(parents=True, exist_ok=True)
    records = [{k: v for k, v in row.items() if k != "trace"} for row in rows]
    (args.out / "records.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
    with (args.out / "traces.json.gz").open("wb") as compressed:
        with gzip.GzipFile(filename="", mode="wb", fileobj=compressed, mtime=0) as f:
            f.write(json.dumps(rows, separators=(",", ":"), allow_nan=False).encode())
    for row in records:
        print(row["layout"], row["seed"], row["opening"], row["wind"], row["enforce_vertical"],
              row["physical_status"], row["success"], round(row["physical_sim_time_s"], 3))


if __name__ == "__main__":
    main()
