"""Matched-map, stopped-at-cell indoor exploration benchmark.

Python 3.10+. This simulator supplies occupancy rays and aperture detections to
the policy. Layout geometry and room boxes are read only by the sensor and the
evaluator. Vertical flight and ROS/PX4 are evaluated separately in the paper.
"""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import random
from statistics import mean, stdev

Cell = tuple[int, int]
DIRECTIONS = ((1, 0), (0, 1), (-1, 0), (0, -1))
LAYOUTS = ("shallow", "staggered", "crosslinked")
METHODS = {"near": (False, False), "gain": (True, False),
           "near_entry": (False, True), "gain_entry": (True, True)}
GRID_STEP_M = 0.50
HORIZONTAL_SPEED_M_S = 0.50
HOME_DWELL_S = 3.0
FLIGHT_HEIGHT_M = 1.35
VERTICAL_STEP_S = 0.05


def add(a: Cell, b: Cell) -> Cell:
    return a[0] + b[0], a[1] + b[1]


def neighbors(p: Cell):
    return (add(p, n) for n in DIRECTIONS)


def square(a: Cell, b: Cell):
    return {(x, y) for x in range(a[0], b[0] + 1) for y in range(a[1], b[1] + 1)}


def rays(start: Cell, end: Cell):
    """Integer samples along one sensing ray, excluding its origin."""
    x, y = start
    tx, ty = end
    dx, dy = abs(tx - x), -abs(ty - y)
    sx, sy = (1 if x < tx else -1), (1 if y < ty else -1)
    e = dx + dy
    while (x, y) != end:
        e2 = 2 * e
        if e2 >= dy:
            e += dy
            x += sx
        if e2 <= dx:
            e += dx
            y += sy
        yield x, y


@dataclass(frozen=True)
class Portal:
    """Idealized local aperture observation; contains geometry and no room label."""
    crossing: tuple[tuple[Cell, Cell], ...]
    normal: Cell

    @property
    def key(self):
        return self.crossing[len(self.crossing) // 2]

    def inside(self, p: Cell, depth: int):
        x, y = p
        return any(
            (x - a[0]) * self.normal[0] + (y - a[1]) * self.normal[1] >= depth
            and abs((x - a[0]) * self.normal[1] - (y - a[1]) * self.normal[0]) <= depth + 1
            for a, _ in self.crossing
        )


@dataclass(frozen=True)
class Scenario:
    cells: set[Cell]
    rooms: tuple[set[Cell], ...]
    portals: tuple[Portal, ...]
    home: Cell


def create_layout(kind: str, seed: int) -> Scenario:
    rng = random.Random(seed)
    depth = {"shallow": (5, 7), "staggered": (9, 12), "crosslinked": (8, 11)}[kind]
    width = {"shallow": 5, "staggered": 3, "crosslinked": 3}[kind]
    cells = square((16, 2), (20, 27))
    rooms, portals = [], []
    bands = ((3, 9, -1), (11, 17, -1), (19, 25, -1), (3, 11, 1), (15, 24, 1))
    for low, high, side in bands:
        d = rng.randint(*depth)
        center = (low + high) // 2 + rng.choice((-1, 0, 1))
        boundary = 15 if side < 0 else 21
        lo_x, hi_x = sorted((boundary + side, boundary + side * d))
        room = square((lo_x, low), (hi_x, high))
        if kind != "shallow":
            for fraction in (3, 6):
                x = boundary + side * fraction
                origin = rng.choice((low, high - 2))
                room -= {(x, origin + j) for j in range(3)}
        inside = frozenset(p for p in room if abs(p[0] - boundary) >= 3)
        rooms.append(inside)
        gates = []
        for y in range(center - width // 2, center + width // 2 + 1):
            outer = (boundary, y)
            inner = (boundary + side, y)
            gates.append((outer, inner))
            cells.add(outer)
        portals.append(Portal(tuple(gates), (side, 0)))
        cells.update(room)
    if kind == "crosslinked":
        # Open branches between rooms; the sensor still reports their hallway apertures.
        cells.update((x, y) for x in (11, 12, 13) for y in (10, 18))
        cells.update((x, y) for x in (23, 24, 25) for y in (12, 13, 14))
    initial = (18 + rng.choice((-1, 0, 1)), rng.choice((3, 26)))
    return Scenario(cells, tuple(rooms), tuple(portals), initial)


class Sensor:
    def __init__(self, scenario: Scenario, radius: int):
        self.scenario = scenario
        self.offsets = [(x, y) for x in range(-radius, radius + 1)
                        for y in range(-radius, radius + 1) if 0 < x*x + y*y <= radius*radius]
        self.memory = {}

    def read(self, p: Cell):
        if p in self.memory:
            return self.memory[p]
        free, walls = {p}, set()
        for offset in self.offsets:
            for q in rays(p, add(p, offset)):
                if q not in self.scenario.cells:
                    walls.add(q)
                    break
                free.add(q)
        portals = tuple(g for g in self.scenario.portals if
                        sum(a in free and b in free for a,b in g.crossing) >= 2)
        self.memory[p] = free, walls, portals
        return self.memory[p]


def search(start: Cell, free: set[Cell]):
    prev: dict[Cell, Cell | None] = {start: None}
    cost = {start: 0}
    q = deque((start,))
    while q:
        p = q.popleft()
        for n in neighbors(p):
            if n in free and n not in prev:
                prev[n] = p
                cost[n] = cost[p] + 1
                q.append(n)
    return prev, cost


def route(end: Cell, prev: dict[Cell, Cell | None]):
    result = [end]
    while (parent := prev[result[-1]]) is not None:
        result.append(parent)
    return result[::-1]


class Ledger:
    """Track geometric passage and entry depth on executed samples."""
    def __init__(self, depth: int):
        self.depth = depth
        self.portals = {}
        self.crossed = set()
        self.visited = set()

    def observe(self, detected):
        self.portals.update({g.key: g for g in detected})

    def advance(self, a: Cell, b: Cell):
        for key, gate in self.portals.items():
            if (b, a) in gate.crossing:
                self.crossed.discard(key)
            if (a, b) in gate.crossing:
                self.crossed.add(key)
            if key in self.crossed and gate.inside(b, self.depth):
                self.visited.add(key)

    def pending_routes(self, position, free, prev, cost):
        available = []
        for key, gate in self.portals.items():
            if key in self.visited:
                continue
            for a, b in gate.crossing:
                if b not in free:
                    continue
                if key in self.crossed and gate.inside(position, 1):
                    suffix = [position]
                    prefix = suffix
                elif a in cost:
                    prefix = route(a, prev) + [b]
                    suffix = [b]
                else:
                    continue
                entry = suffix[0]
                inner = {x for x in free if gate.inside(x, 1)} | {entry}
                subprev, subcost = search(entry, inner)
                candidates = [x for x in subcost if gate.inside(x, self.depth)]
                if candidates:
                    target = min(candidates, key=lambda x: (subcost[x], x))
                    path = prefix + route(target, subprev)[1:]
                    if len(path) > 1:
                        available.append(path)
        return available


def frontiers(position, free, walls, distances, use_gain):
    unknown = lambda p: p not in free and p not in walls
    choices = [p for p in distances if p != position and any(unknown(q) for q in neighbors(p))]
    if not choices:
        return None
    if not use_gain:
        return min(choices, key=lambda p: (distances[p], p))

    def score(p):
        x, y = p
        gain = sum(unknown((x+i, y+j)) for i in range(-2, 3)
                   for j in range(-2, 3) if abs(i)+abs(j) <= 3)
        return (-gain / (distances[p] + 2), distances[p], p)
    return min(choices, key=score)


def vertical_phase(initial: float, target: float):
    """Integrate bounded vertical tracking with unilateral ground contact."""
    height, velocity = initial, 0.0
    dwell_steps = 0
    for i in range(1, 401):
        target_speed = max(-0.35, min(0.45, 2.0 * (target - height)))
        acceleration = max(-1.0, min(1.0, 5.0 * (target_speed - velocity)))
        velocity += acceleration * VERTICAL_STEP_S
        height += velocity * VERTICAL_STEP_S
        if target == 0.0 and height <= 0.001:
            return {"duration_s": i * VERTICAL_STEP_S, "height_m": 0.0,
                    "ground_contact": True, "velocity_m_s": 0.0}
        if target > 0 and abs(height - target) <= 0.025 and abs(velocity) <= 0.03:
            dwell_steps += 1
            if dwell_steps == 20:
                return {"duration_s": i * VERTICAL_STEP_S, "height_m": height,
                        "ground_contact": False, "velocity_m_s": velocity}
        else:
            dwell_steps = 0
    raise RuntimeError("vertical stage failed to settle")


def execute(kind, seed, method, radius=9, depth=3, budget=800, *, sensor=None, plant=None,
            ledger_type=Ledger, defer_entry_routes=False):
    scenario = sensor.scenario if sensor is not None else create_layout(kind, seed)
    sensor = sensor or Sensor(scenario, radius)
    gain, visit = METHODS[method]
    cur = scenario.home
    ledger = ledger_type(depth)
    free, walls, entered = set(), set(), set()
    path = [cur]
    progress = []
    entry_at = None
    visited_edge_steps = 0
    edges = set()
    status = "budget_exhausted"

    def sense():
        f, w, openings = sensor.read(cur)
        free.update(f)
        walls.update(w)
        ledger.observe(openings)

    def sample(move, exploring=True):
        nonlocal cur, entry_at, visited_edge_steps
        if move not in scenario.cells or sum(abs(u-v) for u,v in zip(cur, move)) != 1:
            raise ValueError("executor received a blocked or nonadjacent command")
        if plant is not None:
            plant.move(cur, move, exploring)
        edge = tuple(sorted((cur, move)))
        if edge in edges:
            visited_edge_steps += 1
        edges.add(edge)
        ledger.advance(cur, move)
        cur = move
        path.append(cur)
        sense()
        hits = [i for i, room in enumerate(scenario.rooms) if cur in room]
        if exploring:
            entered.update(hits)
        if len(entered) == len(scenario.rooms) and entry_at is None:
            entry_at = len(path) - 1
        progress.append([len(path) - 1, len(free), len(entered)])

    sense()
    progress.append([0, len(free), 0])
    explore_steps = 0
    explore_observed = len(free)
    touchdown = None
    takeoff = vertical_phase(0.0, FLIGHT_HEIGHT_M) if plant is None else plant.takeoff()
    while len(path) - 1 < budget:
        prev, distances = search(cur, free)
        waypoint = frontiers(cur, free, walls, distances, gain)
        pending = ledger.pending_routes(cur, free, prev, distances) if visit else []
        outstanding = len(set(ledger.portals)-ledger.visited) if visit else 0
        sorted_pending = min(pending, key=lambda r: (len(r), tuple(r)), default=None)
        if sorted_pending and (waypoint is None or
                               (not defer_entry_routes and len(sorted_pending)-1 <= distances[waypoint] + 2)):
            planned = sorted_pending
        elif waypoint is not None:
            planned = route(waypoint, prev)
        else:
            explore_steps = len(path) - 1
            explore_observed = len(free)
            if outstanding:
                status = "unresolved_detected_aperture"
                break
            for step in route(scenario.home, prev)[1:]:
                sample(step, exploring=False)
            if cur != scenario.home:
                raise RuntimeError("return endpoint differs from start")
            touchdown = vertical_phase(takeoff["height_m"], 0.0) if plant is None else plant.land()
            status = "landed"
            break
        for step in planned[1:]:
            if len(path) - 1 >= budget:
                break
            sample(step)
    else:
        explore_steps = len(path) - 1
        explore_observed = len(free)
    landed = status == "landed"
    move_time = GRID_STEP_M / HORIZONTAL_SPEED_M_S
    return {"layout": kind, "seed": seed, "method": method, "radius": radius, "depth": depth,
            "status": status, "all_rooms": len(entered) == len(scenario.rooms),
            "success": landed and len(entered) == len(scenario.rooms),
            "entered_rooms": len(entered), "coverage_pct": explore_observed*100/len(scenario.cells),
            "takeoff": takeoff, "touchdown": touchdown, "home_dwell_s": HOME_DWELL_S if landed else 0.0,
            "first_all_rooms_s": None if entry_at is None else entry_at * move_time,
            "explore_s": explore_steps * move_time,
            "return_s": (len(path)-1-explore_steps)*move_time if landed else None,
            "cycle_s": (len(path)-1)*move_time + HOME_DWELL_S + touchdown["duration_s"] + takeoff["duration_s"] if landed else None,
            "path_m": (len(path)-1) * GRID_STEP_M, "duplicate_edges": visited_edge_steps,
            "path": path, "progress": progress, "room_reference_cells": len(scenario.cells),
            "portal_detections": len(ledger.portals), "portal_confirmations": len(ledger.visited),
            "trajectory_home": landed and cur == scenario.home}


def evaluate_case(batch):
    layout, seed, radius, depths = batch
    sensor = Sensor(create_layout(layout, seed), radius)
    return [execute(layout, seed, method, radius=radius, depth=depth, sensor=sensor)
            for depth, method in depths]


def residual_summary(results):
    aggregated = {}
    for label, group in itertools.groupby(sorted(results, key=lambda r: (r["layout"],r["method"])),
                                         key=lambda r: (r["layout"],r["method"])):
        rs = list(group)
        good = [r for r in rs if r["success"]]
        summary = {"n": len(rs),"landed": sum(r["status"] == "landed" for r in rs),
                   "success": len(good),"complete_room_count": sum(r["all_rooms"] for r in rs),
                   "coverage_mean_pct": mean(r["coverage_pct"] for r in rs),
                   "distance_mean_m": mean(r["path_m"] for r in rs)}
        for metric in ["first_all_rooms_s","explore_s","cycle_s"]:
            values = [r[metric] for r in good]
            summary[metric] = {"mean": mean(values), "sd": stdev(values) if len(values)>1 else None} if values else None
        aggregated["/".join(label)] = summary
    return aggregated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--seeds", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    nominal = [(k,seed,9,tuple((3,m) for m in METHODS)) for k in LAYOUTS for seed in range(args.seeds)]
    # Fixed nominal distance criterion. Sensitivity varies the sensor, not the outcome definition.
    sensitivity = [(k,seed,r,((3,"gain"),(3,"gain_entry"))) for k in LAYOUTS
                   for seed in range(args.seeds) for r in (6,12)]
    args.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        records = [r for group in pool.map(evaluate_case, nominal + sensitivity) for r in group]
    results = [r for r in records if r["radius"] == 9]
    stats = {"nominal":residual_summary(results),"sensitivity":
             {str(r):residual_summary([x for x in records if x["radius"]==r]) for r in (6,12)}}
    (args.out/"run_results.json").write_text(json.dumps(records, separators=(",",":")) + "\n")
    (args.out/"summary.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
