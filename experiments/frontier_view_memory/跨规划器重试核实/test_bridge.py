"""No-flight fixtures for the compiled ROS frontier kernel and the physical endpoint adapter."""
from hashlib import sha256
import itertools
import json
import math
from pathlib import Path

import numpy as np

from bridge_policy import MODES,UpstreamSearch,make_planner,common,ROOT


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def sorting_fixture(search):
    free={(x,y) for x,y in itertools.product(range(-4,5),range(-2,3))}
    left={(-5,0),(-5,1)}
    right={(5,-1),(5,0),(5,1),(5,2)}
    wall={(x,y) for x,y in itertools.product(range(-8,10),range(-5,6))}-free-left-right
    rows=search.search(free,wall,(0,0))
    assert [r["size"] for r in rows]==[4,2]
    assert set(rows[0]["members"])==right and set(rows[1]["members"])==left
    assert rows[0]["cost"]<rows[1]["cost"]
    return rows


def success_fixture(search):
    physical={(x,y) for x,y in itertools.product(range(4,50),range(4,17))}
    home=(8,10)
    lidar=common.Laser(physical)
    free,wall=lidar.scan(np.array([*([q*common.GRID for q in home]),1.12]))
    tracks={mode:[] for mode in MODES}
    planners={mode:make_planner(mode,search,tracks[mode].append)() for mode in MODES}
    for m in planners.values():
        m.update(free,wall,1)
    first={mode:m.frontier(m.routes(home)[1],math.inf) for mode,m in planners.items()}
    assert len(set(first.values()))==1
    site=first[MODES[0]]
    assert site is not None and site!=home
    for m in planners.values():
        assert site in m.safe
        assert any(add_event["native_sorted"] for add_event in tracks[MODES[0]])
        # A controlled no-novelty receipt isolates the memory gate.
        m.mark_frontier_without_gain(site)
    retried={mode:m.frontier(m.routes(home)[1],math.inf) for mode,m in planners.items()}
    assert retried[MODES[0]]==site
    assert retried["permanent"]!=site and retried["view_signature"]!=site
    observed=lidar.scan(np.array([*([q*common.GRID for q in site]),1.12]))
    new=(len(observed[0]-free),len(observed[1]-wall))
    assert new[0]>0
    return {"common_start":home,"original_target":site,"same_input_after_controlled_no_gain":retried,
            "next_actual_ideal_scan_at_projected_position_new_free_wall":new,
            "first_native_rank":tracks[MODES[0]][0]["selected_cluster_rank"],
            "raw_cluster_count":len(tracks[MODES[0]][0]["native_sorted"]),
            "first_projected":tracks[MODES[0]][0]}


def wall_fixture(search):
    left={(x,y) for x,y in itertools.product(range(-5,3),range(-4,5))}
    right={(x,y) for x,y in itertools.product(range(5,14),range(-4,5))}
    wall={(x,y) for x,y in itertools.product(range(-8,17),range(-7,8))}-left-right
    assert not search.search(left,wall,(0,0))
    outputs={}
    for mode in MODES:
        trace=[]
        planner=make_planner(mode,search,trace.append)()
        planner.update(left,wall,1)
        chosen=planner.frontier(planner.routes((0,0))[1],math.inf)
        assert chosen is None and trace[-1]["none_reason"]=="upstream_no_frontier"
        outputs[mode]=trace[-1]["none_reason"]
    return {"cells_hidden_by_observed_walls":len(right),"returned_frontiers":0,"modes_output":outputs}


def main():
    lib=ROOT/"libhouseexpo_frontiers.so"
    kernel=UpstreamSearch(lib)
    print(json.dumps({"execution_architecture":"compiled upstream, in-process",
                      "kernel_shared_object_sha256":digest(lib),
                      "native_sorting":sorting_fixture(kernel),"successful_projection":success_fixture(kernel),
                      "verified_occlusion":wall_fixture(kernel),"physical_flights_started":0},indent=2,
                      default=lambda a:a.item() if isinstance(a,np.generic) else str(a)))


if __name__=="__main__":
    main()
