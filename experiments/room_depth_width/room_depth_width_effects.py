"""Summarize the frozen room experiment with each seed as one paired block."""

import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


METRICS = ("first_row_closed", "third_row_closed", "physical_sim_time_s", "raw_path_length_m",
           "physical_obstacle_contact", "online_exact_doors_seen")
CELLS = tuple(product(("shallow", "deep"), ("narrow", "wide")))
FIRST_METRIC = METRICS[0]


def csv_output(path, data):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def simple_summary(differences, resampling):
    values = np.asarray(differences, dtype=float)
    constant = bool(np.ptp(values) == 0)
    interval = None if constant else np.quantile(values[resampling].mean(axis=1), [.025, .975]).tolist()
    return {"n_seed_blocks": len(values), "mean": float(values.mean()), "median": median(differences),
            "min": float(values.min()), "max": float(values.max()),
            "positive": int(np.sum(values > 0)), "negative": int(np.sum(values < 0)),
            "zero": int(np.sum(values == 0)), "constant_observed": constant,
            "exploratory_bootstrap_95pct": interval}


def read_rows(out, plan, execution):
    for rel, expected in execution["raw_sha256"].items():
        path = out / "原始架次" / rel
        assert sha256(path.read_bytes()).hexdigest() == expected
        with gzip.open(path, "rt") as stream:
            row = json.load(stream)
        touchdown = row.get("touchdown") or {}
        yield {"seed": row["seed"], "geometry_depth": row["geometry_depth"], "door_width": row["door_width"],
               "rule": row["arm"], **{metric: row[metric] for metric in METRICS},
               "first_entry_count": row["first_entry_count"], "third_entry_count": row["third_entry_count"],
               "home_landing_verified": row["home_landing_verified"], "physical_status": row["physical_status"],
               "phase_at_exit": row["phase_at_exit"], "original_trace_samples": len(row["trace"]),
               "native_pose_samples": len(row["native_pose"]), "body_joint_count": row["body_joint_count"],
               "online_sensor_reads": row["online_sensor_read_count"],
               "online_missing_true_door_geometries": row["online_truth_doors_missed"],
               "online_extra_segment_geometries": row["online_extra_segment_geometries"],
               "home_dwell_s": touchdown.get("home_dwell_s"), "ground_contact": touchdown.get("ground_contact"),
               "landing_error_m": touchdown.get("land_error_m"), "max_home_dwell_error_m": touchdown.get("home_dwell_max_error_m"),
               "post_contact_motor_max_n": touchdown.get("post_contact_motor_max_n")}


def summarize(out):
    plan = json.loads((out / "冻结.json").read_text())
    receipt = json.loads((out / "执行收据.json").read_text())
    prior_count = len(json.loads((out / "真值隔离核验.json").read_text()))
    seeds = plan["seed_blocks"]
    rows = list(read_rows(out, plan, receipt))
    index = {(r["seed"], r["geometry_depth"], r["door_width"], r["rule"]): r for r in rows}
    expected = set(product(seeds, ("shallow", "deep"), ("narrow", "wide"), ("crossing", "depth")))
    assert len(index) == len(rows) == prior_count == plan["n"] and set(index) == expected
    csv_output(out / "逐架.csv", rows)
    contrasts = []
    for seed, (depth, width) in product(seeds, CELLS):
        crossing = index[seed, depth, width, "crossing"]
        entry = index[seed, depth, width, "depth"]
        contrasts.append({"seed": seed, "geometry_depth": depth, "door_width": width,
                          **{f"{metric}_{label}": r[metric]
                             for metric in METRICS for label, r in (("crossing", crossing), ("depth", entry))},
                          **{f"diff_{m}": float(entry[m])-float(crossing[m]) for m in METRICS}})
    assert len(contrasts) == 48
    csv_output(out / "配对逐种子.csv", contrasts)
    interaction_names = ("average_rule_effect", "depth_by_rule_deep_minus_shallow",
                         "door_width_by_rule_wide_minus_narrow", "depth_by_width_by_rule")
    interaction = []
    for seed in seeds:
        cell_index = {(c["geometry_depth"], c["door_width"]): c for c in contrasts if c["seed"] == seed}
        values = {"seed": seed}
        for m in METRICS:
            sn, sw, dn, dw = [cell_index[cell][f"diff_{m}"] for cell in CELLS]
            inner = (mean((sn,sw,dn,dw)), mean((dn,dw))-mean((sn,sw)),
                     mean((sw,dw))-mean((sn,dn)), (dw-dn)-(sw-sn))
            values.update({f"{tag}_{m}": x for tag, x in zip(interaction_names, inner)})
        interaction.append(values)
    csv_output(out / "交互逐种子.csv", interaction)
    cfg = plan["uncertainty"]
    bootstrap = np.random.default_rng(cfg["seed"]).integers(
        0, len(seeds), size=(cfg["seed_block_bootstrap_reps"], len(seeds)))
    groups = []
    for (depth, width), rule in product(CELLS, ("crossing", "depth")):
        g = [index[s,depth,width,rule] for s in seeds]
        groups.append({"depth": depth, "width": width, "rule": rule, "n": len(g),
                       "first_row_closed": sum(r[FIRST_METRIC] for r in g),
                       "third_row_closed": sum(r["third_row_closed"] for r in g),
                       "landed": sum(r["home_landing_verified"] for r in g),
                       "contact": sum(r["physical_obstacle_contact"] for r in g),
                       "physical_status": dict(Counter(r["physical_status"] for r in g)),
                       "mission_termination_time_mean_s": mean(r["physical_sim_time_s"] for r in g),
                       "trace_length_mean_m": mean(r["raw_path_length_m"] for r in g),
                       "online_truth_doors_exact": sum(r["online_exact_doors_seen"] for r in g),
                       "online_truth_door_opportunities": 5*len(g),
                       "online_extra_geometry_reports": sum(r["online_extra_segment_geometries"] for r in g)})
    summary = {"n_seed_blocks": len(seeds), "geometry_conditions_per_seed": 4, "arms_per_geometry": 2,
               "planned": plan["n"], "records": len(rows), "matched_geometry_pairs": len(contrasts),
               "kinematic_label_redaction_checks": prior_count,
               "processing": "Finite-sample paired contrasts; exploratory seed-block percentile intervals.",
               "group_counts": groups, "paired_by_cell": [],
               "interactions": {name: {m: simple_summary([r[f"{name}_{m}"] for r in interaction], bootstrap)
                                        for m in METRICS} for name in interaction_names}}
    for depth, width in CELLS:
        cell = [c for c in contrasts if (c["geometry_depth"], c["door_width"]) == (depth,width)]
        summary["paired_by_cell"].append({"depth": depth, "width": width,
            **{m: simple_summary([c[f"diff_{m}"] for c in cell], bootstrap) for m in METRICS}})
    (out / "汇总.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    summarize(parser.parse_args().out)


if __name__ == "__main__":
    main()
