"""Three paired HouseExpo arms with ideal planar ranging and actual Bullet four-rotor execution."""
import argparse
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
import platform
from types import SimpleNamespace

import numpy as np
import pybullet as pb
import rigid_room as rigid


GRID = .25
# This standalone executable uses the existing plant's grid-to-metre adapter;
# the plant module in other processes retains its original 0.50 m grid.
rigid.GRID_STEP_M = GRID
RANGE = 4.5
TIME_BUDGET_S = 1800
EXTRA_EDGES = 64
ARMS = ("frontier_return", "uniform", "farthest")
NEIGHBORS = ((-1, 0), (0, -1), (0, 1), (1, 0))
NINE = tuple((x,y) for x in (-1,0,1) for y in (-1,0,1))
ANGLES = np.deg2rad(np.arange(360))
DIRECTIONS = np.column_stack((np.cos(ANGLES), np.sin(ANGLES)))
DIRECTIONS[np.abs(DIRECTIONS) < 1e-14] = 0.
COLUMN_NAMES = (
    "step", "t_s", "phase", "x", "y", "z", "qx", "qy", "qz", "qw",
    "vx", "vy", "vz", "wx", "wy", "wz", "rotor0_n", "rotor1_n", "rotor2_n",
    "rotor3_n", "disturbance_ax", "disturbance_ay", "path_xy_m", "path_3d_m",
    "phase_path_xy_m", "phase_path_3d_m", "floor_contact", "obstacle_contact", "disarmed",
)


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def grid_cell(position):
    return tuple(np.floor(np.asarray(position[:2]) / GRID + .5).astype(int))


def add(cell, offset):
    return cell[0] + offset[0], cell[1] + offset[1]


def ray_cells(xy, distances):
    """Enumerate the positive-length grid intervals before each physical ray endpoint."""
    limits = np.asarray(distances)
    start_grid = xy / GRID + .5
    first_line = np.floor(start_grid) + (DIRECTIONS > 0.)
    lines = first_line[:, :, None] + np.sign(DIRECTIONS[:, :, None]) * np.arange(19)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = (lines - start_grid[None,:,None]) * GRID / DIRECTIONS[:,:,None]
    ordered = steps.reshape(360, -1)
    ordered[(ordered <= 1e-9) | ~np.isfinite(ordered) | (ordered >= limits[:,None]-1e-9)] = np.inf
    ordered = np.column_stack((np.zeros(360), ordered, limits))
    ordered.sort(axis=1)
    left, right = ordered[:, :-1], ordered[:, 1:]
    nonempty = np.isfinite(right) & (right > left + 1e-9)
    angle, interval = np.nonzero(nonempty)
    mid = (left[angle,interval] + right[angle,interval]) / 2.
    coords = xy + DIRECTIONS[angle] * mid[:,None]
    return angle, np.floor(coords / GRID + .5).astype(np.int32)


ANGLE_INDEX, OFFSETS = ray_cells(np.zeros(2), np.full(360, RANGE))
POTENTIAL_RAYS = tuple(tuple(map(tuple, OFFSETS[ANGLE_INDEX == a])) for a in range(360))


class Laser:
    """Ideal horizontal range on the same occupied voxel faces as the Bullet walls.

    Geometry is private to this sensor model. Each beam releases only the
    positive-length free intervals up to its first occupied voxel.
    """
    def __init__(self, free):
        cells = np.asarray(sorted(free))
        # At most nineteen indexed cells away along an axis at the specified range.
        self.origin = cells.min(axis=0) - 20
        self.free = np.zeros(cells.max(axis=0)-(self.origin-20)+1, dtype=bool)
        self.free[tuple((cells-self.origin).T)] = True

    def scan(self, position):
        angles, blocks = ray_cells(position[:2], np.full(360, RANGE))
        index = np.arange(len(angles))
        free = self.free[tuple((blocks-self.origin).T)]
        end = np.full(360, len(index))
        np.minimum.at(end, angles[~free], index[~free])
        visible = blocks[index < end[angles]]
        wall = blocks[index == end[angles]]
        return (set(map(tuple, np.unique(visible, axis=0))),
                set(map(tuple, np.unique(wall, axis=0))))


class ViewedMap:
    """Occupancy and planner state, without geometry, room labels or Bullet handles."""
    def __init__(self):
        self.free_at_step = {}
        self.wall_at_step = {}
        self.safe = set()
        self.tried = {}
        self.scan_possible = {}
        self.signature_cache = {}

    def update(self, measured_free, measured_wall, step):
        free, walls = self.free_at_step, self.wall_at_step
        if measured_free.intersection(walls) or measured_wall.intersection(free):
            raise rigid.InvalidFlight("inconsistent_static_occupancy")
        delta_free, delta_wall = measured_free.difference(free), measured_wall.difference(walls)
        free.update(dict.fromkeys(delta_free, step))
        walls.update(dict.fromkeys(delta_wall, step))
        if delta_free or delta_wall:
            self.scan_possible.clear()
            self.signature_cache.clear()
        new_centers = {add(cell, dxdy) for cell in delta_free for dxdy in NINE}
        self.safe.update(cell for cell in new_centers
                         if all(add(cell, delta) in free for delta in NINE))
        return len(delta_free), len(delta_wall)

    def routes(self, current):
        if current not in self.safe:
            raise rigid.InvalidFlight("current_cell_not_observed_safe")
        parents, steps = {current: None}, {current: 0}
        queue = deque([current])
        while queue:
            cell = queue.popleft()
            for delta in NEIGHBORS:
                candidate = add(cell, delta)
                if candidate in self.safe and candidate not in parents:
                    parents[candidate] = cell
                    steps[candidate] = steps[cell] + 1
                    queue.append(candidate)
        return parents, steps

    def sees_unknown(self, cell):
        if cell not in self.scan_possible:
            # Known walls stop each candidate beam. Unknown space is never traversed.
            for ray in POTENTIAL_RAYS:
                for offset in ray:
                    probe = add(cell, offset)
                    if probe not in self.free_at_step:
                        if probe not in self.wall_at_step:
                            self.scan_possible[cell] = True
                            return True
                        break
            self.scan_possible[cell] = False
        return self.scan_possible[cell]

    def unknown_signature(self, cell):
        """First still-unknown cells seen by the nominal beams of this viewpoint."""
        if cell not in self.signature_cache:
            visible = set()
            for ray in POTENTIAL_RAYS:
                for offset in ray:
                    probe = add(cell, offset)
                    if probe not in self.free_at_step:
                        if probe not in self.wall_at_step:
                            visible.add(probe)
                        break
            self.signature_cache[cell] = frozenset(visible)
        return self.signature_cache[cell]

    def mark_frontier_without_gain(self, cell):
        self.tried[cell] = self.unknown_signature(cell)

    def frontier(self, steps, allowance):
        ordered = sorted((cost, cell) for cell, cost in steps.items() if 0 < cost <= allowance)
        for _, cell in ordered:
            if not self.sees_unknown(cell):
                continue
            if cell not in self.tried or self.unknown_signature(cell) != self.tried[cell]:
                return cell
        return None


def route_to(goal, parents):
    cells = [goal]
    while parents[cells[-1]] is not None:
        cells.append(parents[cells[-1]])
    return list(reversed(cells))


class AirborneHistory:
    """Exact distance to the observed continuous XY polyline, with geometric pruning."""
    def __init__(self):
        self.buckets = defaultdict(list)

    def append(self, before, after):
        midpoint = (np.asarray(before) + np.asarray(after)) * .5
        self.buckets[grid_cell(midpoint)].append((before[0], before[1], after[0], after[1]))

    def distance_scores(self, candidates):
        keys = sorted(self.buckets)
        centers = np.asarray(keys) * GRID
        segments = [np.asarray(self.buckets[k]) for k in keys]
        radius = np.array([np.linalg.norm(data.reshape(-1, 2) - center, axis=1).max()
                           for data, center in zip(segments, centers)])
        for cell in candidates:
            point = np.asarray(cell) * GRID
            distance = np.linalg.norm(centers - point, axis=1)
            maximum = (distance + radius).min()
            part = np.concatenate([segments[i] for i in np.flatnonzero(distance-radius <= maximum + 1e-12)])
            delta = part[:, 2:] - part[:, :2]
            m2 = (delta * delta).sum(axis=1)
            dot = ((point - part[:, :2]) * delta).sum(axis=1)
            frac = np.divide(dot, m2, out=np.zeros_like(dot), where=m2 > 0.)
            closest = part[:, :2] + np.clip(frac, 0., 1.)[:,None] * delta
            yield cell, float(np.linalg.norm(point - closest, axis=1).min())


class LoggedPlant(rigid.QuadrotorPlant):
    def __init__(self, cells, home, seed, trajectory, contacts, max_steps):
        self.trajectory, self.contacts, self.max_steps = trajectory, contacts, max_steps
        self.tag = ""
        self.travel_xy, self.travel_3d = 0., 0.
        self.phase_distances = defaultdict(lambda: [0., 0.])
        self.history = AirborneHistory()
        self.first_obstacle_contact_s = None
        self.first_landing_floor_contact_s = None
        empty = SimpleNamespace(crossing=())
        self.bounds = np.array(list(cells)).min(axis=0), np.array(list(cells)).max(axis=0)
        super().__init__(SimpleNamespace(cells=cells, home=home, portals=(empty,)*5),
                         seed, windy=True, constrained=False)
        self.log_state("setup", False)

    def box(self, xyz, size, track=True):
        if not track:
            low, high = self.bounds
            xyz = (*((low+high)*GRID/2.), -.05)
            size = (*((high-low)*GRID/2.+1.), .05)
        return super().box(xyz, size, track=track)

    def log_state(self, phase, disarmed):
        pos, vel, quat, omega = self.state()
        if self.i:
            inc = pos - self.prior
            xy = math.hypot(*inc[:2])
            dist = math.hypot(xy, inc[2])
            self.travel_xy += xy
            self.travel_3d += dist
            self.phase_distances[phase][0] += xy
            self.phase_distances[phase][1] += dist
            if phase in ("frontier", "additional"):
                self.history.append(self.prior[:2], pos[:2])
        self.prior = pos
        contacts = pb.getContactPoints(bodyA=self.vehicle, physicsClientId=self.client)
        floor = any(c[2] == self.floor for c in contacts)
        obstacle = any(c[2] in self.box_ids for c in contacts)
        if obstacle and self.first_obstacle_contact_s is None:
            self.first_obstacle_contact_s = self.t
        if phase == "landing" and floor and self.first_landing_floor_contact_s is None:
            self.first_landing_floor_contact_s = self.t
        if contacts:
            self.contacts.write(json.dumps({"step":self.i, "t_s":self.t,
                                            "phase":phase, "contacts":contacts}) + "\n")
        self.trajectory.writerow((self.i, self.t, phase, *pos, *quat, *vel, *omega, *self.rotors,
                                  *self.disturbance_a, self.travel_xy, self.travel_3d,
                                  *self.phase_distances[phase], int(floor), int(obstacle),
                                  int(disarmed)))

    def step(self, target, tv, ta, mode, *, disarmed=False, floor_ok=False):
        if self.i >= self.max_steps:
            raise rigid.InvalidFlight("mission_budget_reached")
        prior_step = self.i
        try:
            return super().step(target, tv, ta, mode, disarmed=disarmed, floor_ok=floor_ok)
        finally:
            if self.i > prior_step:
                self.log_state(self.tag if mode == "explore" else mode, disarmed)


def pack_cells(observation):
    return [[int(x), int(y), step, step*rigid.DT]
            for (x,y), step in sorted(observation.items())]


def pair_manifest(path):
    data = json.loads(Path(path).read_bytes())
    house = data["house_id"]
    if Path(house).name != house or not house:
        raise ValueError("invalid house ID")
    home = tuple(data["home_cell"])
    cells = set(map(tuple, data["free_cells"]))
    if data["grid_m"] != GRID or not all(add(home, offset) in cells for offset in NINE):
        raise ValueError(f"invalid grid or unsafe H: {house}")
    return house, int(data["seed"]), cells, home


def run(task):
    input_path, arm, output, max_steps = task
    house, seed, cells, home = pair_manifest(input_path)
    entry = Path(output) / f"{house}__{arm}"
    entry.mkdir(parents=True, exist_ok=False)
    current = home
    viewed, laser = ViewedMap(), Laser(cells)
    rng = np.random.default_rng(np.random.SeedSequence([seed, 1307707]))
    summary = {"house_id":house, "arm":arm, "seed":seed, "home_cell":home,
               "step_period_s":rigid.DT, "input_sha256":sha256_file(input_path),
               "decision_log":"decisions.jsonl", "trajectory":"trajectory.csv.gz",
               "contacts":"contacts.jsonl.gz", "first_observation":"observations.json",
               "takeoff":None, "frontier_end":None, "terminal":None, "landing":None,
               "additional_budget_edges":EXTRA_EDGES, "total_budget_s":max_steps*rigid.DT,
               "additional_edges_started":0, "additional_edges_completed":0}
    with (gzip.open(entry / "trajectory.csv.gz", "wt", compresslevel=3, newline="") as trace,
          gzip.open(entry / "contacts.jsonl.gz", "wt", compresslevel=3) as contacts,
          (entry / "decisions.jsonl").open("w") as decisions):
        csv_writer = csv.writer(trace)
        csv_writer.writerow(COLUMN_NAMES)
        plant = LoggedPlant(cells, home, seed, csv_writer, contacts, max_steps)

        def emit(event, **fields):
            decisions.write(json.dumps({"event":event,"t_s":plant.t,"step":plant.i,"cell":current,
                                        "path_3d_m":plant.travel_3d,"path_xy_m":plant.travel_xy,
                                        **fields}) + "\n")

        def observe(arrived):
            free, walls = laser.scan(plant.prior)
            counts = viewed.update(free, walls, plant.i)
            emit("scan", new_free=counts[0], new_wall=counts[1], at_actual_xy=plant.prior[:2].tolist())
            if not any(counts) and arrived:
                viewed.mark_frontier_without_gain(current)
            return any(counts)

        def navigate(goal, parents, phase, reason, *, score=None, pool=None):
            nonlocal current
            route = route_to(goal, parents)
            emit("target", goal=goal, route=route, phase=phase, reason=reason,
                 goal_trace_distance_m=score, eligible_uniform_or_farthest=pool)
            for origin, destination in zip(route, route[1:]):
                emit("edge_start", phase=phase, goal=goal, destination=destination)
                if phase == "additional":
                    summary["additional_edges_started"] += 1
                plant.tag = phase
                plant.move(origin, destination, phase != "return")
                if grid_cell(plant.prior) != destination:
                    raise rigid.InvalidFlight("settled_in_wrong_grid_cell")
                current = destination
                emit("edge_arrival", phase=phase, goal=goal)
                if phase == "additional":
                    summary["additional_edges_completed"] += 1
                changed = observe(current == goal and reason == "frontier")
                if changed and phase != "return":
                    emit("replan_after_new_observation", previous_goal=goal, phase=phase)
                    break

        try:
            summary["takeoff"] = plant.takeoff()
            emit("exploration_begin")
            observe(False)
            while True:
                parents, steps = viewed.routes(current)
                goal = viewed.frontier(steps, math.inf)
                if goal is None:
                    break
                navigate(goal, parents, "frontier", "frontier")
            summary["frontier_end"] = {"step":plant.i, "t_s":plant.t, "cell":current,
                                       "path_3d_m":plant.travel_3d, "path_xy_m":plant.travel_xy,
                                       "phase_path_3d_m":plant.phase_distances["frontier"][1],
                                       "phase_path_xy_m":plant.phase_distances["frontier"][0],
                                       "known_free":len(viewed.free_at_step),
                                       "known_wall":len(viewed.wall_at_step),
                                       "observations_sha256":hashlib.sha256(json.dumps([
                                           pack_cells(viewed.free_at_step),
                                           pack_cells(viewed.wall_at_step)
                                       ], separators=(",",":")).encode()).hexdigest()}
            emit("frontier_exhausted")
            while arm != "frontier_return" and summary["additional_edges_started"] < EXTRA_EDGES:
                allowance = EXTRA_EDGES - summary["additional_edges_started"]
                parents, steps = viewed.routes(current)
                goal = viewed.frontier(steps, allowance)
                if goal is not None:
                    navigate(goal, parents, "additional", "frontier")
                    continue
                candidates = sorted(cell for cell, step in steps.items() if 0 < step <= allowance)
                if not candidates:
                    break
                score = None
                if arm == "uniform":
                    goal = candidates[int(rng.integers(len(candidates)))]
                else:
                    if not plant.history.buckets:
                        # No horizontal motion yet. Distance from the actual takeoff
                        # endpoint, a zero-length XY polyline, is well defined.
                        plant.history.append(plant.prior[:2], plant.prior[:2])
                    goal, score = min(plant.history.distance_scores(candidates),
                                      key=lambda pair: (-pair[1], steps[pair[0]], pair[0]))
                navigate(goal, parents, "additional", arm, score=score, pool=len(candidates))
            emit("return_begin", additional_edges=summary["additional_edges_started"])
            summary["return_begin_s"] = plant.t
            parents, _ = viewed.routes(current)
            if home not in parents:
                raise rigid.InvalidFlight("home_route_unavailable")
            navigate(home, parents, "return", "home")
            summary["arrived_home_s"] = plant.t
            summary["landing"] = plant.land()
            if summary["landing"]["post_contact_motor_max_n"] > .01:
                raise rigid.InvalidFlight("motors_not_stopped")
            summary["terminal"] = "landed_motors_stopped"
        except rigid.InvalidFlight as error:
            summary["terminal"] = str(error)
        finally:
            emit("terminated", reason=summary["terminal"])
            summary.update(t_s=plant.t, step=plant.i, path_xy_m=plant.travel_xy,
                           path_3d_m=plant.travel_3d,
                           phase_distances_m_xy_xyz=dict(plant.phase_distances),
                           first_obstacle_contact_s=plant.first_obstacle_contact_s,
                           first_landing_floor_contact_s=plant.first_landing_floor_contact_s,
                           unexpected_contact=plant.collision, floor_body=plant.floor,
                           vehicle_body=plant.vehicle, wall_bodies=sorted(plant.box_ids),
                           wind_phase_rad=plant.phase)
            plant.close()
        observations = {"step_period_s":rigid.DT, "columns":["x","y","first_step","first_t_s"],
                        "free":pack_cells(viewed.free_at_step), "wall":pack_cells(viewed.wall_at_step)}
        (entry / "observations.json").write_text(json.dumps(observations, separators=(",",":"))+"\n")
    (entry / "summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    return {"house_id":house, "arm":arm, "terminal":summary["terminal"],
            "physical_s":summary["t_s"], "source":entry.name}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--fixture", action="store_true", help="allow noncampaign input count and a short timeout")
    parser.add_argument("--fixture-time-s", type=float, default=TIME_BUDGET_S)
    args = parser.parse_args()
    paths = sorted(args.inputs.glob("*.json"))
    if not args.fixture and (len(paths) != 12 or args.fixture_time_s != TIME_BUDGET_S):
        parser.error("the campaign requires 12 fixed geometries and its 1800 s budget")
    if not paths:
        parser.error("no input geometry")
    args.output.mkdir(parents=True, exist_ok=False)
    provenance = {
        "sources":{p.name:sha256_file(p) for p in (Path(__file__), Path(rigid.__file__),
                                                   Path(rigid.__file__).with_name("benchmark.py"))},
        "geometry":{p.name:sha256_file(p) for p in paths}, "fixtures":args.fixture,
        "python":platform.python_version(), "machine":platform.machine(), "platform":platform.platform(),
        "pybullet":version("pybullet"), "bullet_api":pb.getAPIVersion(), "numpy":np.__version__,
        "step_hz":round(1/rigid.DT), "arms":ARMS, "nominal_additional_edges":EXTRA_EDGES,
        "total_budget_s":args.fixture_time_s, "grid_m":GRID, "max_range_m":RANGE,
    }
    (args.output / "environment.json").write_text(json.dumps(provenance, indent=2)+"\n")
    cases = [(p, arm, args.output, round(args.fixture_time_s/rigid.DT)) for p in paths for arm in ARMS]
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for case in workers.map(run, cases):
            print(json.dumps(case), flush=True)


if __name__ == "__main__":
    main()
