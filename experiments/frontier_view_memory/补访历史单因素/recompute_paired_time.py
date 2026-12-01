"""Recompute the registered twelve-pair time comparison from the public flight table."""
from collections import defaultdict
import csv
from fractions import Fraction
from hashlib import sha256
import json
from math import comb
from pathlib import Path
from statistics import median


def summarize(table):
    pairs = defaultdict(dict)
    with table.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            rank = int(row["rank"])
            mode = row["mode"]
            if mode not in ("retain", "reset") or mode in pairs[rank]:
                raise ValueError(f"Unexpected or duplicate assignment for {rank}")
            success = row["full_mission"] == "True"
            cost = float(row["penalty_s"])
            duration = float(row["controls_end_s"]) if success else 1800
            steps = round(cost * 120)
            if steps != round(duration * 120):
                raise ValueError(f"Flight time disagrees with the registered cost on {rank}")
            pairs[rank][mode] = (row["house_id"], success, steps)
    if sorted(pairs) != list(range(85, 97)):
        raise ValueError("Expected all twelve registered plans")
    differences = []
    complete = {"retain": [], "reset": []}
    for rank, arms in sorted(pairs.items()):
        if set(arms) != set(complete) or arms["retain"][0] != arms["reset"][0]:
            raise ValueError(f"Unmatched pair on {rank}")
        for mode, (_, success, _) in arms.items():
            if success:
                complete[mode].append(rank)
        differences.append(arms["retain"][2] - arms["reset"][2])
    shorter = sum(d < 0 for d in differences)
    longer = sum(d > 0 for d in differences)
    non_ties = shorter + longer
    tail = sum(comb(non_ties, i) for i in range(min(shorter, longer) + 1))
    p = min(Fraction(1), Fraction(2 * tail, 2 ** non_ties))
    return {
        "plans": len(pairs),
        "complete_plan_ranks": complete,
        "shorter_tied_longer": [shorter, differences.count(0), longer],
        "median_retain_minus_reset_s": median(differences) / 120,
        "two_sided_exact_p": float(p),
    }


if __name__ == "__main__":
    table = Path(__file__).with_name("二十四架.csv")
    if sha256(table.read_bytes()).hexdigest() != "04c11383020b9d48fa75f4a8d13115cc501d07619c6968569b02e403563ce25e":
        raise ValueError("Flight table differs from the archived score table")
    print(json.dumps(summarize(table), indent=2))
