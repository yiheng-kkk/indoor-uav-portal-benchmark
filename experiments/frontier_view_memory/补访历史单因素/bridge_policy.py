"""Execute upstream FrontierSearch in-process and map its ranks to safe hover goals."""
import ctypes as ct
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"执行源"))
import view_signature as common

ORIGINAL_MAP = common.ViewedMap
MODES = ("upstream_bridge","permanent","view_signature")
LOW = -8
WIDTH = 97
SIDE = (LOW-.5)*common.GRID


class CRecord(ct.Structure):
    _fields_ = [("size",ct.c_int),("begin",ct.c_int),("count",ct.c_int),("cost",ct.c_double),
                *[(key,ct.c_double) for key in ("cx","cy","ix","iy","mx","my","min_distance")]]


class UpstreamSearch:
    def __init__(self, library=ROOT/"libhouseexpo_frontiers.so"):
        self.lib = ct.CDLL(str(library))
        self.query = self.lib.houseexpo_frontiers
        self.query.argtypes = [ct.POINTER(ct.c_uint8),ct.c_int,ct.c_int,*([ct.c_double]*5),
                               ct.POINTER(CRecord),ct.POINTER(ct.c_int),ct.c_int]
        self.query.restype = ct.c_int
        self.data = np.empty((WIDTH,WIDTH),dtype=np.uint8)
        self.out = (CRecord*(WIDTH**2))()
        self.points = (ct.c_int*(WIDTH**2))()

    def search(self, free, walls, cell):
        self.data.fill(255)
        for value,candidates in ((0,free),(254,walls)):
            if candidates:
                coords=np.array(list(candidates))-LOW
                if not np.all((coords>=0)&(coords<WIDTH)):
                    raise ValueError("Observation outside the frozen costmap chart")
                self.data[tuple(coords[:, ::-1].T)] = value
        x,y = [common.GRID*c for c in cell]
        n = self.query(self.data.ctypes.data_as(ct.POINTER(ct.c_uint8)),WIDTH,WIDTH,
                       common.GRID,SIDE,SIDE,x,y,self.out,self.points,WIDTH**2)
        if n<0:
            raise RuntimeError(f"Upstream C ABI returned {n}")
        rows=[]
        for i in range(n):
            r=self.out[i]
            members=[(j%WIDTH+LOW,j//WIDTH+LOW) for j in self.points[r.begin:r.begin+r.count]]
            rows.append({"size":r.size,"cost":r.cost,"centroid_m":[r.cx,r.cy],
                         "initial_m":[r.ix,r.iy],"middle_m":[r.mx,r.my],
                         "min_distance_m":r.min_distance,"members":members})
        return rows


def make_planner(mode, native, emit):
    assert mode in MODES

    class BridgePlanner(ORIGINAL_MAP):
        def __init__(self):
            super().__init__()
            self.failed_physical = set()
            self.last_scan_step = 0

        def update(self, measured_free, measured_wall, step):
            result=super().update(measured_free,measured_wall,step)
            self.last_scan_step=step
            return result

        def mark_frontier_without_gain(self, cell):
            self.failed_physical.add(cell)
            if mode=="view_signature":
                super().mark_frontier_without_gain(cell)
            emit({"event":"reached_without_gain","step":self.last_scan_step,"cell":cell})

        def blocks(self, site):
            if mode=="permanent":
                return site in self.failed_physical
            if mode=="view_signature":
                return site in self.tried and self.unknown_signature(site)==self.tried[site]
            return False

        def visible_and_ranked(self, frontier, steps):
            cluster=set(frontier["members"])
            xmin,ymin=np.min(tuple(cluster),axis=0)
            xmax,ymax=np.max(tuple(cluster),axis=0)
            radius=math.ceil(common.RANGE/common.GRID)
            cx,cy=frontier["centroid_m"]
            eligible=sorted(((x*common.GRID-cx)**2+(y*common.GRID-cy)**2,cost,x,y)
                            for (x,y),cost in steps.items()
                            if xmin-radius<=x<=xmax+radius and ymin-radius<=y<=ymax+radius)
            return ((x,y) for _,_,x,y in eligible if self.unknown_signature((x,y))&cluster)

        def frontier(self, steps, allowance):
            current = next(site for site,cost in steps.items() if cost==0)
            feasible={site:cost for site,cost in steps.items() if 0<cost<=allowance}
            frontiers=native.search(self.free_at_step,self.wall_at_step,current)
            raw_receipts=[]
            first=None
            selected=None
            used_rank=None
            blocked=[]
            for rank,group in enumerate(frontiers):
                xy=group["centroid_m"]
                raw_cell=common.grid_cell(xy)
                raw_receipts.append({"rank":rank,"size":group["size"],"cost":group["cost"],
                    "centroid_m":xy,"initial_m":group["initial_m"],"middle_m":group["middle_m"],
                    "min_distance_m":group["min_distance_m"],"members":group["members"],
                    "centroid_cell":raw_cell,"centroid_cell_known_free":raw_cell in self.free_at_step,
                    "centroid_cell_reachable_safe":raw_cell in steps,
                    "centroid_cell_is_current":raw_cell==current,
                    "current_position_can_see_cluster":bool(
                        self.unknown_signature(current)&set(group["members"])),
                    "centroid_exact_grid_center":all(abs(z-common.GRID*w)<1e-10 for z,w in zip(xy,raw_cell))})
                if selected is not None:
                    continue
                for site in self.visible_and_ranked(group,feasible):
                    if first is None:
                        first=site
                    if self.blocks(site):
                        blocked.append((rank,site))
                        continue
                    selected,used_rank=site,rank
                    break
            if selected is None:
                terminal = ("upstream_no_frontier" if not frontiers else
                            "no_projectable_known_viewpoint" if first is None else
                            "all_projected_viewpoints_blocked")
            else:
                terminal=None
            emit({"event":"select","step":self.last_scan_step,"current":current,"native_sorted":raw_receipts,
                  "baseline_first_eligible_in_same_history":first,
                  "baseline_first_previously_failed":first in self.failed_physical,
                  "selected":selected,"selected_cluster_rank":used_rank,
                  "selected_previously_failed":selected in self.failed_physical,
                  "blocked_cluster_sites":blocked,"none_reason":terminal})
            return selected
    return BridgePlanner
