"""Relate exposure at frontier exhaustion, independent physical visits and paired return outcomes."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from scipy.stats import binomtest


ARMS = ("immediate_return", "nearest", "snake")


def conditional_interval(wins, losses):
    n = wins + losses
    if not n:
        return None
    outcome = binomtest(wins, n)
    ci = outcome.proportion_ci(confidence_level=0.95, method="exact")
    return {"discordant_plans": n, "wins": wins, "estimate": wins / n,
            "exact_95_ci": [ci.low, ci.high], "two_sided_p": outcome.pvalue}


def assess_arm(records):
    counts = Counter()
    for row in records:
        if not row.get("evaluable") or row["exploration_begin_s"] is None:
            continue
        counts["started"] += 1
        if len(row["starting_rooms"]) == 1:
            counts["unique_start"] += 1
            counts["entered_other_four"] += row["other_rooms_entered"] == 4
            counts["reentered_start"] += row["reentered_start"]
        counts["occupied_five"] += row["rooms_seen"] == 5
        counts["full_observed"] += row["free_observed"] == row["free_denominator"]
        counts["full_observed_missed_region"] += (
            row["free_observed"] == row["free_denominator"] and row["rooms_seen"] < 5)
        footprint = row["footprint"]
        if footprint["first_exhausted"]:
            counts["reached_exhaustion"] += 1
        completed = footprint["complete"]
        if completed:
            counts["declared_no_missing_centers"] += 1
            full_at_query = sum(q["first_occupancy_s"] is not None and
                                q["first_occupancy_s"] <= completed["sim_s"] + 1.e-7
                                for q in row["first_entries"]) == 5
            counts["no_missing_centers_and_five_occupied_by_query"] += full_at_query
            counts["no_missing_centers_but_missed_at_query"] += not full_at_query
        witnesses = footprint["cutoff"]["room_certificate"]
        counts["proved_five_at_cutoff"] += witnesses["proved_regions"] == 5
        counts["geometry_supports_five_at_cutoff"] += witnesses["regions_with_geometric_support"] == 5
        counts["region_records_certified"] += witnesses["proved_regions"]
        counts["region_records_physically_occupied"] += row["rooms_seen"]
        for region, actual in zip(witnesses["regions"], row["first_entries"]):
            assert region["region"] == actual["region"]
            when = region["witness"]
            if when:
                assert actual["first_occupancy_s"] is not None
                assert actual["first_occupancy_s"] <= when["witness_s"] + 1.e-7
    return dict(counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    args = parser.parse_args()
    source = args.experiment / "逐架离线评分.json"
    raw = source.read_bytes()
    study = json.loads(raw)
    cases = study["cases"]
    assert len(cases) == 24 and [case["rank"] for case in cases] == list(range(61, 85))
    effects = {}
    for control, key in (("immediate_return", "primary_nearest_vs_immediate"),
                         ("snake", "secondary_nearest_vs_snake")):
        pairs = [(case["rank"], case["scores"][control], case["scores"]["nearest"]) for case in cases]
        gains = [rank for rank, left, right in pairs if right["full_mission"] and not left["full_mission"]]
        losses = [rank for rank, left, right in pairs if left["full_mission"] and not right["full_mission"]]
        observed = study[key]
        assert (len(gains), len(losses)) == (observed["gain"], observed["loss"])
        direction = conditional_interval(len(gains), len(losses))
        assert direction is None or abs(direction["two_sided_p"] - observed["exact_p_two_sided"]) < 1.e-12
        effects[key] = {"gains": gains, "losses": losses, "conditional_gain": direction,
                        "gains_with_additional_regions": [
                            rank for rank, left, right in pairs if rank in gains and
                            right.get("rooms_seen", 0) > left.get("rooms_seen", 0)],
                        "losses_despite_five_in_both": [
                            rank for rank, left, right in pairs if rank in losses and right.get("rooms_seen") == 5]}
    arms = {arm: assess_arm([case["scores"][arm] for case in cases]) for arm in ARMS}
    result = {"source_sha256":sha256(raw).hexdigest(),
              "inference_unit":"One of 24 held-out plans; exact conditional binomial interval among discordant plans.",
              "exposure_and_geometry":"Descriptive post-run checks on all assigned records. Summaries of complete footprint queries count each mission once.",
              "comparisons":effects, "arm_counts":arms}
    output = args.experiment / "入室证据与配对不确定性.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

