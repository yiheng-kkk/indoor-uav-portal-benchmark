"""Count arrival vs replan and (non)exposure without altering the scorer."""
from collections import Counter
import gzip
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent


def count_case(path):
    result=Counter()
    goal=None
    witness=None
    rows=[json.loads(l) for l in (path/"decisions.jsonl").read_text().splitlines()]
    trace_path=path/"native_plans.jsonl.gz"
    with gzip.open(trace_path,"rt") as stream:
        decisions={r["step"]:r for r in map(json.loads,stream) if r["event"]=="select"}
    for line,row in enumerate(rows,1):
        if row["event"]=="return_begin":
            break
        if row["event"]=="target":
            assert goal is None
            goal=tuple(row["goal"])
            result["dispatched_frontier_targets"]+=1
            decision=decisions[row["step"]]
            ranked=decision["native_sorted"]
            actual_rank=decision["selected_cluster_rank"]
            result["used_top_upstream_cluster"]+=int(actual_rank==0)
            result["adapted_endpoint_differs_from_selected_upstream_centroid"]+=int(
                [q*.25 for q in goal] != ranked[actual_rank]["centroid_m"])
            if witness is None and not ranked[actual_rank]["centroid_cell_reachable_safe"]:
                witness={"line":line,"target_row":row,
                         "selected_upstream_cluster":ranked[actual_rank]}
        elif row["event"]=="scan" and tuple(row["cell"])==goal:
            result["actual_frontier_arrivals"]+=1
            n=row["new_free"]+row["new_wall"]
            result["actual_arrivals_with_novel_observations" if n else "actual_arrivals_zero_gain"]+=1
            goal=None
        elif row["event"]=="replan_after_new_observation" and goal is not None:
            assert goal==tuple(row["previous_goal"])
            result["preempted_before_actual_arrival_by_new_scan"]+=1
            goal=None
    if goal is not None:
        result["target_unreached_at_terminal"]+=1
    assert result["dispatched_frontier_targets"]==sum(result[k] for k in
        ("actual_frontier_arrivals","preempted_before_actual_arrival_by_new_scan","target_unreached_at_terminal"))
    return {"counts":dict(result),"first_inadmissible_centroid_published_with_safe_projection":witness}


def main():
    m=json.loads((ROOT/"户型选择清单.json").read_bytes())
    rooms=[]; totals=Counter()
    for item in m["selected"]:
        p=ROOT/"逐架/upstream_bridge"/f"{item['house_id']}__frontier_return"
        if (p/"infrastructure_failure.json").exists():
            rooms.append({"rank":item["rank"],"house_id":item["house_id"],"missing":True})
            continue
        info=count_case(p)
        totals.update(info["counts"])
        rooms.append({"rank":item["rank"],"house_id":item["house_id"],**info})
    (ROOT/"上游暴露分母核对.json").write_text(json.dumps({"aggregate_upstream":dict(totals),
        "houses":rooms},ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main()
