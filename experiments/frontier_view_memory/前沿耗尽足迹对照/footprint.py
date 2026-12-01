"""Actual navigation samples and line-of-sight-limited coverage at frontier exhaustion."""
from bisect import bisect_left
from collections import defaultdict
from hashlib import sha256
import itertools
import json
import math

from bridge_policy import make_planner,common

MODES=("immediate_return","nearest","snake")
GRID=common.GRID
RADIUS=.75
STEP_PERIOD=12
ALTITUDE=(.92,1.32)


def bin_cell(x,y):
    return math.floor(x/GRID+.5),math.floor(y/GRID+.5)


def segment_intersects_closed_cell(a,b,cell):
    near,far=0.,1.
    for start,end,center in zip(a,b,(GRID*cell[0],GRID*cell[1])):
        lo,hi=center-GRID/2,center+GRID/2
        distance=end-start
        if distance==0.:
            if start<lo or start>hi:
                return False
            continue
        p,q=sorted(((lo-start)/distance,(hi-start)/distance))
        near,far=max(near,p),min(far,q)
        if near>far+1e-12:
            return False
    return True


def known_free_short_chord(sample,site,free):
    x,y=site
    target=x*GRID,y*GRID
    if (sample[0]-target[0])**2+(sample[1]-target[1])**2>RADIUS**2:
        return False
    low=[math.ceil(min(a,b)/GRID-.5) for a,b in zip(sample,target)]
    high=[math.floor(max(a,b)/GRID+.5) for a,b in zip(sample,target)]
    return all((i,j) in free or not segment_intersects_closed_cell(sample,target,(i,j))
               for i in range(low[0],high[0]+1) for j in range(low[1],high[1]+1))


def digest_positions(positions):
    return sha256(json.dumps(sorted((int(x),int(y)) for x,y in positions),
                             separators=(",",":")).encode()).hexdigest()


class Footprint:
    def __init__(self,emit):
        self.emit=emit
        self.buckets=defaultdict(lambda:([],[]))
        self.latest=None
        self.last_sample_step=-1
        self.checked={}
        self.covered={}
        self.revision=0
        self.sample_count=0

    def nav_state(self, step,xy,valid_height):
        self.latest=int(step),float(xy[0]),float(xy[1]),bool(valid_height)

    def sample_latest(self,source):
        if self.latest is None:
            return None
        step,x,y,valid=self.latest
        if not valid or step==self.last_sample_step:
            return None
        self.last_sample_step=step
        self.sample_count+=1
        times,locations=self.buckets[bin_cell(x,y)]
        times.append(step)
        locations.append((x,y))
        self.emit({"event":"visit_sample","step":step,"xy":[x,y],"source":source})
        return step

    def advance_map(self):
        self.revision+=1

    def witness(self,site,free):
        if site in self.covered:
            return self.covered[site]
        before=self.checked.get(site)
        lower=before[1]+1 if before is not None and before[0]==self.revision else 0
        self.checked[site]=self.revision,self.last_sample_step
        if lower>self.last_sample_step:
            return None
        x,y=site
        for key in itertools.product(range(x-4,x+5),range(y-4,y+5)):
            if key not in self.buckets:
                continue
            stamps,positions=self.buckets[key]
            first=bisect_left(stamps,lower)
            for i in range(len(stamps)-1,first-1,-1):
                if known_free_short_chord(positions[i],site,free):
                    self.covered[site]=stamps[i]
                    return stamps[i]
        return None

    def uncovered(self,steps,free):
        return {site for site in steps if self.witness(site,free) is None}


def endpoint(mode,uncovered,steps):
    targets=[site for site in uncovered if steps[site]>0]
    if not targets:
        return None
    if mode=="nearest":
        return min(targets,key=lambda site:(steps[site],site))
    if mode=="snake":
        return min(targets,key=lambda site:(site[1],site[0] if site[1]%2==0 else -site[0]))
    raise ValueError(mode)


def planner_class(mode, native, visit, native_emit, footprint_emit):
    last={}
    def inspect(row):
        if row["event"]=="select":
            last["reason"]=row["none_reason"]
        native_emit(row)
    parent=make_planner("upstream_bridge",native,inspect)
    assert mode in MODES

    class SupplementalMap(parent):
        def __init__(self):
            super().__init__()
            self.no_frontier_queries=0
            self.supplement_requested=False

        def update(self,free,wall,step):
            counts=super().update(free,wall,step)
            if any(counts):
                visit.advance_map()
            return counts

        def frontier(self,steps,allowance):
            visit.sample_latest("query")
            native_goal=super().frontier(steps,allowance)
            if native_goal is not None:
                if self.supplement_requested:
                    footprint_emit({"event":"resume_core","step":self.last_scan_step,"target":native_goal})
                    self.supplement_requested=False
                return native_goal
            if last["reason"]!="upstream_no_frontier":
                footprint_emit({"event":"native_adaptation_limited","step":self.last_scan_step,
                                "reason":last["reason"]})
                return None
            assert allowance==math.inf
            missing=visit.uncovered(steps,self.free_at_step)
            first=self.no_frontier_queries==0
            self.no_frontier_queries+=1
            goal=None if mode=="immediate_return" else endpoint(mode,missing,steps)
            if goal is None:
                status="all_known_reachable_covered" if not missing else (
                    "allowed_immediate_return" if mode=="immediate_return" else "uncovered_without_positive_route")
            else:
                status="supplement"
                self.supplement_requested=True
            row={"event":"footprint_query","step":self.last_scan_step,"first_upstream_exhaustion":first,
                 "current":next(a for a,b in steps.items() if b==0),"reachable_centers":len(steps),
                 "known_coverage_count":len(steps)-len(missing),"uncovered_count":len(missing),
                 "map_generation":visit.revision,"actual_sample_count":visit.sample_count,
                 "uncovered_sha256":digest_positions(missing),"reachable_sha256":digest_positions(steps),
                 "target":goal,"target_shortest_edges":steps[goal] if goal is not None else None,
                 "status":status}
            if first or goal is None:
                row["covered_center_witness_steps"]=[
                    [x,y,visit.covered[x,y]] for x,y in sorted(set(steps)-missing)]
                row["known_free_cells"]=sorted(self.free_at_step)
                row["known_wall_cells"]=sorted(self.wall_at_step)
                row["reachable_centers_and_shortest_edges"]=[
                    [x,y,steps[x,y]] for x,y in sorted(steps)]
                row["uncovered_cells"]=sorted(missing)
            footprint_emit(row)
            return goal
    return SupplementalMap


def plant_class(visit):
    class WithOwnNavigationSamples(common.LoggedPlant):
        def log_state(self,phase,disarmed):
            super().log_state(phase,disarmed)
            if phase=="frontier":
                # This is the position/height feedback used by the common
                # controller. The planner gets only two coordinates and a band bit.
                point=self.prior
                visit.nav_state(self.i,point[:2],ALTITUDE[0]<=point[2]<=ALTITUDE[1])
                if self.i%STEP_PERIOD==0:
                    visit.sample_latest("periodic")

        def takeoff(self):
            receipt=super().takeoff()
            point=self.prior
            visit.nav_state(self.i,point[:2],ALTITUDE[0]<=point[2]<=ALTITUDE[1])
            visit.sample_latest("exploration_begin")
            return receipt
    return WithOwnNavigationSamples
