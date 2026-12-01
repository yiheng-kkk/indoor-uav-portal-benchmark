"""Independently score sealed external missions from 120-Hz poses, contacts and scans."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion, label

from select_plans import GRID, ROOT, room_masks

ARMS = ("frontier_return", "uniform", "farthest")
DT = 1 / 120


def read_json(path):
    return json.loads(path.read_text())


def longest_true(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    lengths = np.flatnonzero(edges == -1) - np.flatnonzero(edges == 1)
    return int(max(lengths, default=0))


def first_time(mask, times):
    ids = np.flatnonzero(mask)
    return float(times[ids[0]]) if len(ids) else None


def support_cells(scene):
    points = np.asarray(scene["free_cells"], dtype=int)
    grid = np.zeros(points.max(axis=0) + 3, dtype=bool)
    grid[tuple(points.T)] = True
    components, _ = label(binary_erosion(grid, np.ones((3, 3))))
    component = components[tuple(scene["home_cell"])]
    if component == 0:
        raise ValueError("Unsupported start")
    return set(map(tuple, np.argwhere(components == component)))


def gap_report(events, start, end):
    values = np.unique([start, *(t for t in events if start < t < end), end])
    diffs = np.diff(values)
    intervals = [[float(a), float(b)] for a,b in zip(values,values[1:]) if b-a > 30.]
    return dict(max_s=float(max(diffs, default=0.)), over_30_s=intervals,
                over_60_s=[x for x in intervals if x[1]-x[0] > 60.])


def new_positions(centers, stamps):
    bins = defaultdict(list)
    result = []
    for xy, stamp in zip(centers, stamps):
        ix, iy = np.floor(xy / .30).astype(int)
        found = False
        for x in range(ix-1, ix+2):
            for y in range(iy-1, iy+2):
                if any(np.dot(p-xy,p-xy) < .30**2 for p in bins.get((x,y), ())):
                    found = True
                    break
            if found:
                break
        if not found:
            bins[ix,iy].append(xy)
            result.append(float(stamp))
    return result


class Mission:
    def __init__(self, path, scene, truth):
        self.path = path
        self.summary = read_json(path / "summary.json")
        self.arm = self.summary["arm"]
        self.house = self.summary["house_id"]
        self.scene, self.truth = scene, truth
        if self.house != scene["house_id"] or self.house != truth["house_id"]:
            raise ValueError("Mixed house identity")
        df = pd.read_csv(path / self.summary["trajectory"], float_precision="round_trip")
        self.events = [json.loads(l) for l in (path/self.summary["decision_log"]).read_text().splitlines()]
        self.t = df.t_s.to_numpy()
        if not np.array_equal(df.step, np.arange(len(df))) or not np.allclose(self.t, df.step*DT, atol=1e-8, rtol=0):
            raise ValueError("Missing physics steps")
        self.xyz = df[["x","y","z"]].to_numpy()
        self.distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(self.xyz, axis=0), axis=1))]
        if abs(self.distance[-1] - self.summary["path_3d_m"]) > 1e-6:
            raise ValueError("Path length does not match raw steps")
        self.boxes = [r["box_m"] for r in truth["evaluation_rooms"]]
        self.inside = room_masks(self.xyz[:,0], self.xyz[:,1], self.boxes)
        self.phase = df.phase.to_numpy()
        self.home = np.array(scene["home_cell"]) * GRID
        self.reference = support_cells(scene)
        scan = read_json(path / self.summary["first_observation"])
        self.free_times = np.sort([row[3] for row in scan["free"] if tuple(row[:2]) in self.reference])
        self.begin = self.event_step("exploration_begin")
        self.return_at = self.event_step("return_begin")
        self.cut = self.return_at if self.return_at is not None else len(self.t)-1
        self.frontier_end = self.event_step("frontier_exhausted")
        self.contact_steps = set()
        ground_steps = set()
        floor, walls = self.summary["floor_body"], set(self.summary["wall_bodies"])
        with gzip.open(path / self.summary["contacts"], "rt") as rows:
            for line in rows:
                rec = json.loads(line)
                if any(c[2] == floor for c in rec["contacts"]):
                    ground_steps.add(rec["step"])
                if any(c[2] in walls for c in rec["contacts"]):
                    self.contact_steps.add(rec["step"])
        if self.contact_steps != set(df.step[df.obstacle_contact.astype(bool)]):
            raise ValueError("Contact streams disagree")
        self.floor = df.floor_contact.to_numpy(dtype=bool)
        if ground_steps != set(df.step[self.floor]):
            raise ValueError("Floor-contact streams disagree")
        self.motors_off = df.disarmed.to_numpy(dtype=bool)
        self.measured_thrust = df[["rotor0_n","rotor1_n","rotor2_n","rotor3_n"]].max(axis=1).to_numpy()
        self.speed = np.linalg.norm(df[["vx","vy"]].to_numpy(),axis=1)
        # If the intervention was never reached, the common phase ran until termination.
        prefix_end = self.frontier_end if self.frontier_end is not None else len(df)-1
        fields = ["t_s","x","y","z","qx","qy","qz","qw","vx","vy","vz","wx","wy","wz",
                  "rotor0_n","rotor1_n","rotor2_n","rotor3_n","disturbance_ax","disturbance_ay"]
        self.prefix_hash = sha256(df.loc[:prefix_end,fields].to_numpy(dtype="<f8").tobytes()).hexdigest()
        scan_prefix = [[row for row in scan[k] if row[2] <= prefix_end] for k in ("free","wall")]
        self.scan_hash = sha256(json.dumps(scan_prefix,separators=(",",":")).encode()).hexdigest()
        if self.frontier_end is not None and self.scan_hash != self.summary["frontier_end"]["observations_sha256"]:
            raise ValueError("Frontier observation hash differs from the retained scans")
        self.sources = {key: sha256((path/name).read_bytes()).hexdigest() for key,name in
                        (("summary","summary.json"),("decisions",self.summary["decision_log"]),
                         ("poses",self.summary["trajectory"]),("scans",self.summary["first_observation"]),
                         ("contacts",self.summary["contacts"]))}

    def event_step(self, event):
        return next((int(e["step"]) for e in self.events if e["event"] == event), None)

    def score_to(self, cutoff):
        if self.begin is None:
            return dict(starting_rooms=[], rooms_seen=0, rooms_entered_from_outside=0, other_rooms_entered=0,
                        first_entries=[], reentered_start=False, free_observed=0, free_denominator=len(self.reference))
        a, b = self.begin, max(self.begin, cutoff)
        occupied = self.inside[:,a:b+1]
        starting = np.flatnonzero(occupied[:,0]).tolist()
        crossing = (~occupied[:, :-1]) & occupied[:, 1:]
        witness = []
        for i, rows in enumerate(occupied):
            witness.append({"region":i+1, "first_occupancy_s":first_time(rows,self.t[a:b+1]),
                            "first_outside_to_inside_s":first_time(crossing[i],self.t[a+1:b+1])})
        return dict(starting_rooms=[i+1 for i in starting], rooms_seen=int(occupied.any(axis=1).sum()),
                    rooms_entered_from_outside=int(crossing.any(axis=1).sum()),
                    other_rooms_entered=int(crossing[~occupied[:,0]].any(axis=1).sum()),
                    first_entries=witness, reentered_start=any(crossing[i].any() for i in starting),
                    free_observed=int(np.searchsorted(self.free_times,self.t[b],side="right")),
                    free_denominator=len(self.reference))

    def at_distance(self, distance, additional=False):
        start = self.frontier_end if additional else self.begin
        if start is None:
            return None
        # Last complete physical state at or before the common distance; allow
        # numerical round-off only. The sub-step remainder stays in the report.
        local = self.distance[start:self.cut+1] - self.distance[start]
        i = start + max(0, int(np.searchsorted(local,distance+1e-9,side="right")-1))
        return dict(step=i, t_s=float(self.t[i]), actual_m=float(self.distance[i]-self.distance[start]),
                    **self.score_to(i))

    def path_m(self, additional=False):
        start = self.frontier_end if additional else self.begin
        return None if start is None else float(self.distance[self.cut]-self.distance[start])

    def result(self):
        errors = np.linalg.norm(self.xyz[:,:2] - self.home,axis=1)
        dwell_ok = (errors <= .10) & (self.speed <= .20) & (self.xyz[:,2] >= .92) & (self.xyz[:,2] <= 1.32)
        good_interval = (self.phase[1:]=="home") & dwell_ok[:-1] & dwell_ok[1:]
        dwell = longest_true(good_interval)*DT
        transitions = np.diff(np.r_[False,good_interval,False].astype(int))
        segments = zip(np.flatnonzero(transitions==1),np.flatnonzero(transitions==-1))
        dwell_end = next((float(self.t[start+360]) for start,end in segments
                          if end-start>=360 and self.return_at is not None and start>=self.return_at),None)
        touchdown_s = first_time((self.phase=="landing") & self.floor, self.t)
        disabled = bool(self.motors_off[-1] and self.measured_thrust[-1] <= .01 and self.floor[-1])
        scored = self.score_to(self.cut)
        success = bool(scored["rooms_seen"]==5 and self.return_at is not None and
                       dwell_end is not None and touchdown_s is not None and dwell_end < touchdown_s <= self.t[-1]
                       and disabled and not self.contact_steps and
                       self.t[-1] <= 1800.)
        gaps = ret_gap = None
        if self.begin is not None:
            ids = np.arange(self.begin,self.cut+1,12)
            progress = new_positions(self.xyz[ids,:2],self.t[ids])
            maps = self.free_times[(self.free_times>self.t[self.begin]) & (self.free_times<=self.t[self.cut])]
            progress.extend(maps[2::3])
            goals = set()
            for event in self.events:
                key = tuple(event.get("goal",[]))
                step = event["step"]
                if (event["event"]=="edge_arrival" and self.begin <= step <= self.cut and key not in goals
                        and np.linalg.norm(self.xyz[step,:2] - GRID*np.array(key)) <= .10):
                    goals.add(key)
                    progress.append(float(self.t[step]))
            gaps = gap_report(progress, self.t[self.begin],self.t[self.cut])
        if self.return_at is not None:
            stop = self.event_step("return_begin")
            return_steps = np.flatnonzero(self.phase=="return")
            end = return_steps[-1] if len(return_steps) else stop
            lowest = errors[stop]
            advances = []
            for i in range(stop+1,end+1):
                if lowest-errors[i] >= .30:
                    lowest=errors[i]; advances.append(self.t[i])
            ret_gap = gap_report(advances,self.t[stop],self.t[end])
        return dict(house_id=self.house,arm=self.arm,terminal=self.summary["terminal"],full_mission=success,
            exploration_begin_s=None if self.begin is None else float(self.t[self.begin]),
            explore_end_s=float(self.t[self.cut]), controls_end_s=float(self.t[-1]), path_3d_m=float(self.distance[-1]),
            explore_path_m=self.path_m(),additional_path_m=self.path_m(True),
            frontier_end_s=None if self.frontier_end is None else float(self.t[self.frontier_end]),
            frontier_pose_prefix_sha256=self.prefix_hash,frontier_scan_prefix_sha256=self.scan_hash,
            dwell_s=float(dwell), dwell_completed_s=dwell_end, first_landing_floor_contact_s=touchdown_s,
            grounded_stopped_final_s=float(self.t[-1]) if disabled else None, final_h_error_m=float(errors[-1]),
            final_grounded_off=disabled, final_max_rotor_newtons=float(self.measured_thrust[-1]),obstacle_contact_steps=len(self.contact_steps),
            additional_rooms_first_seen_on_return=(self.score_to(len(self.t)-1)["rooms_seen"]-scored["rooms_seen"]
                                                   if self.return_at is not None else None),
            full_without_60s_stall=bool(success and not gaps["over_60_s"] and not ret_gap["over_60_s"]),
            exploration_progress=gaps,home_progress=ret_gap,sources=self.sources,**scored)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    by_house=defaultdict(dict)
    for path in sorted(args.runs.rglob("summary.json")):
        s=read_json(path)
        if "house_id" not in s or s.get("arm") not in ARMS:
            continue
        if s["arm"] in by_house[s["house_id"]]:
            raise ValueError("Duplicate first-flight condition")
        by_house[s["house_id"]][s["arm"]]=path.parent
    freeze=read_json(ROOT/"户型选择清单.json")["selected"]
    if {s["house_id"] for s in freeze} != set(by_house) or any(set(group)!=set(ARMS) for group in by_house.values()):
        raise ValueError("The frozen twelve complete triplets are required")
    output=[]; pairs=[]
    for item in freeze:
        name=item["house_id"]
        plan=ROOT/"户型"/(name+".json"); truth=ROOT/"离线房区"/(name+".json")
        if sha256(plan.read_bytes()).hexdigest()!=item["scene_sha256"] or sha256(truth.read_bytes()).hexdigest()!=item["labels_sha256"]:
            raise ValueError("Source geometry changed")
        triplet={arm:Mission(by_house[name][arm],read_json(plan),read_json(truth)) for arm in ARMS}
        cases=[triplet[arm].result() for arm in ARMS]
        output.extend(cases)
        path_lengths=[m.path_m() for m in triplet.values()]
        extra_lengths=[triplet[a].path_m(True) for a in ARMS[1:]]
        common=min(path_lengths) if all(v is not None for v in path_lengths) else None
        extra=min(extra_lengths) if all(v is not None for v in extra_lengths) else None
        pairs.append(dict(house_id=name,identical_prefix_poses=(all(c["frontier_pose_prefix_sha256"] for c in cases) and
            len({c["frontier_pose_prefix_sha256"] for c in cases})==1),identical_prefix_scans=
            (all(c["frontier_scan_prefix_sha256"] for c in cases) and len({c["frontier_scan_prefix_sha256"] for c in cases})==1),
            common_explore_m=common,common_explore=({a:m.at_distance(common) for a,m in triplet.items()} if common is not None else None),
            common_additional_m=extra,common_additional=({a:triplet[a].at_distance(extra,True) for a in ARMS[1:]} if extra is not None else None)))
    args.out.mkdir(parents=True,exist_ok=True)
    for name, values in (("逐架独立评分.json",output),("成对等航程.json",pairs)):
        (args.out/name).write_text(json.dumps(values,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    flat=[{k:v for k,v in c.items() if not isinstance(v,(dict,list))} for c in output]
    pd.DataFrame(flat).to_csv(args.out/"三十六架.csv",index=False)
    print([(a,sum(c["full_mission"] for c in output if c["arm"]==a)) for a in ARMS])


if __name__=="__main__":
    main()
