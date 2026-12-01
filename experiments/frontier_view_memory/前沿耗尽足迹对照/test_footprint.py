"""No-flight positive and negative checks for the footprint rule and actual native core."""
import itertools
import json
import math

import numpy as np

from bridge_policy import UpstreamSearch,common
from footprint import Footprint,MODES,known_free_short_chord,planner_class,endpoint


def fixture_geometry():
    corridor={(x,y) for x,y in itertools.product(range(4,14),range(3,16))}
    room={(x,y) for x,y in itertools.product(range(14,25),range(5,14))}
    return corridor,room,(8,9)


def fixture_all_visible():
    corridor,room,home=fixture_geometry()
    observed=common.Laser(corridor|room).scan(np.array([home[0]*.25,home[1]*.25,1.12]))
    assert observed[0]>=(corridor|room)
    native=UpstreamSearch()
    assert not native.search(*observed,home)
    outputs={}
    for variant in MODES:
        trace=[]
        visit=Footprint(trace.append)
        visit.nav_state(11,(home[0]*.25,home[1]*.25),False)
        assert visit.sample_latest("fixture_invalid_height") is None
        visit.nav_state(12,(home[0]*.25,home[1]*.25),True)
        visit.sample_latest("fixture_outside_door")
        planner=planner_class(variant,native,visit,lambda _:None,trace.append)()
        planner.update(*observed,12)
        _,steps=planner.routes(home)
        goal=planner.frontier(steps,math.inf)
        first=trace[-1]
        assert first["uncovered_count"]>0
        assert first["first_upstream_exhaustion"]
        assert any(tuple(p) in room for p in first["uncovered_cells"])
        assert goal is None if variant=="immediate_return" else goal in steps
        if variant!="immediate_return":
            assert goal==endpoint(variant,{tuple(x) for x in first["uncovered_cells"]},steps)
        source=(home,)
        selected=goal
        current=home
        t=20
        decisions=0
        if variant!="immediate_return":
            while goal is not None:
                parents,steps=planner.routes(current)
                route=common.route_to(goal,parents)[1:]
                assert route
                for cell in route:
                    visit.nav_state(t,(cell[0]*.25,cell[1]*.25),True)
                    visit.sample_latest("fixture_navigation_feedback")
                    t+=1
                source+=tuple(route)
                current=goal
                decisions+=1
                planner.last_scan_step=t
                goal=planner.frontier(planner.routes(current)[1],math.inf)
                assert decisions<=len(steps)
            assert trace[-1]["status"]=="all_known_reachable_covered"
            assert any(cell in room for cell in source)
        # A populated actual-sample stream has no supplementary goal.
        for t,cell in enumerate(sorted(steps),start=t+1):
            visit.nav_state(t,(cell[0]*.25,cell[1]*.25),True)
            visit.sample_latest("fixture_already_visited")
        planner.last_scan_step=t
        close=planner.frontier(planner.routes(current)[1],math.inf)
        assert close is None and trace[-1]["status"]=="all_known_reachable_covered"
        outputs[variant]={"first_target":selected,"first_snapshot_uncovered":first["uncovered_count"],
                          "known_safe_centers":first["reachable_centers"],"complete_after_already_visited":True,
                          "grid_feedback_decisions":decisions,
                          "grid_feedback_path_enters_room":any(cell in room for cell in source)}
    return {"actual_ideal_scan_pose_outside_labeled_region":home,
            "room_truth_fixture_only_bounds_m":[3.375,1.125,6.125,3.375],
            "known_free_room_cells":len(room),"sample_inside_room":False,
            "native_clusters":0,"policy":outputs}


def wall_no_credit():
    # In this pure geometry fixture a thin known wall lies between two points
    # within radius. Require line of sight before assigning visit credit.
    a=(.75,0.)
    g=(0,0)
    known={(x,y) for x,y in itertools.product(range(-1,5),range(-2,3))}
    assert math.dist(a,(0.,0.))==.75
    assert known_free_short_chord(a,g,known)
    known.remove((2,0))
    assert not known_free_short_chord(a,g,known)
    # Same separating wall creates two known-safe components.
    left={(x,y) for x,y in itertools.product(range(-5,1),range(-5,5))}
    right={(x,y) for x,y in itertools.product(range(2,7),range(-5,5))}
    visit=Footprint(lambda _:None)
    planner=planner_class("nearest",UpstreamSearch(),visit,lambda _:None,lambda _:None)()
    planner.update(left|right,{(1,y) for y in range(-6,6)},1)
    assert (3,0) in planner.safe
    _,vis=planner.routes((-2,0))
    assert (3,0) not in vis
    # A ray that touches exactly one closed corner must also be rejected.
    touched={(i,j) for i,j in itertools.product(range(-1,4),range(-1,4))}
    touched.remove((1,0))
    assert not known_free_short_chord((.5,.5),(0,0),touched)
    return {"inside_radius_wall_crossing_credit":False,"corner_only_touch_credit":False,
            "opposite_safe_center_reachable":False}


def main():
    print(json.dumps({"zero_new_physical_flights":True,"visible_from_outside":fixture_all_visible(),
                      "wall_and_unreachable":wall_no_credit()},ensure_ascii=False,indent=2,
                     default=lambda x:x.item() if isinstance(x,np.generic) else str(x)))


if __name__=="__main__":
    main()
