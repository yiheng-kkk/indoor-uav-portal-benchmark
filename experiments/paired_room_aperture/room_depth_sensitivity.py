"""Re-score the same rigid-body flights at four physical entry depths."""

from collections import defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

from benchmark import GRID_STEP_M, create_layout


DATA = Path(__file__).resolve().parents[1] / "数据"
RADIUS = math.hypot(.165, .045)


def fits(x, y, cells):
    i, j = (round(v / GRID_STEP_M) for v in (x, y))
    if (i, j) not in cells:
        return False
    for col in range(i-1, i+2):
        for row in range(j-1, j+2):
            if (col, row) not in cells:
                dx = max(abs(col*GRID_STEP_M-x) - GRID_STEP_M/2, 0.)
                dy = max(abs(row*GRID_STEP_M-y) - GRID_STEP_M/2, 0.)
                if math.hypot(dx, dy) <= RADIUS:
                    return False
    return True


def regions(scene, depth):
    for gate, deep in zip(scene.portals, scene.rooms):
        direction, _ = gate.normal
        outer = gate.crossing[0][0][0]
        low_y, high_y = min(y for _,y in deep), max(y for _,y in deep)
        extent = max((x-outer)*direction for x,_ in deep)
        area = {(x,y) for x,y in scene.cells
                if depth <= (x-outer)*direction <= extent and low_y <= y <= high_y}
        if depth == 3:
            assert area == deep
        yield area


def score(run, depth, room_cells):
    seen = {}
    for t, x, y, z, vx, vy, vz, phase in run["trace"]:
        if phase != "explore":
            continue
        for room, cells in enumerate(room_cells, 1):
            if room not in seen and fits(x, y, cells):
                seen[room] = t
    complete = bool(len(seen) == 5 and run["home_landing_verified"] and not run["physical_obstacle_contact"])
    if depth == 3:
        assert complete == run["full_closure_verified"]
        assert seen == {int(k):v for k,v in run["first_room_full_s"].items()}
    return seen, complete


def main():
    src = DATA / "mission-result/在线入口刚体位姿.json.gz"
    archive = json.load(gzip.open(src, "rt", encoding="utf-8"))
    rows, cells = [], {}
    for run in archive:
        layout, seed = run["layout"], run["seed"]
        scene = create_layout(layout, seed)
        for depth in (1, 2, 3, 4):
            key = (layout, seed, depth)
            if key not in cells:
                cells[key] = tuple(regions(scene, depth))
            first, completed = score(run, depth, cells[key])
            rows.append({"layout":layout,"seed":seed,"sensor":run["sensor"],"arm":run["arm"],
                         "depth_cells":depth,"entered":len(first),"completed":completed,
                         "first_five_s":max(first.values()) if len(first)==5 else ""})
    out = DATA / "入室深度敏感性逐轮.csv"
    with out.open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    counts=defaultdict(lambda:[0,0])
    for r in rows:
        val=counts[r["depth_cells"],r["arm"]]
        val[0]+=r["completed"]
        val[1]+=1
    result=[{"depth_cells":depth,"arm":arm,"closed":wins,"n":n}
            for (depth,arm),(wins,n) in sorted(counts.items())]
    (DATA / "入室深度敏感性汇总.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
