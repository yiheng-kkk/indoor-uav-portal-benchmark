"""Compare every reported binary decision with the registered reference output."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def flag(text):
    return {"True": True, "False": False}[text]


def fingerprint(values):
    payload = json.dumps(sorted(values), ensure_ascii=True, separators=(",", ":")).encode()
    return sha256(payload).hexdigest()


def compute(room_csv, aperture_csv):
    room = records(room_csv)
    openings = records(aperture_csv)
    visit_fields = ("first_row_closure", "three_row_closure", "home_landing_verified", "physical_obstacle_contact")
    aperture_fields = ("ray_nominal", "sweep_nominal", "ray_expanded", "sweep_expanded", "contact", "contact_at_2mm")
    visit_labels = [(r["layout"], int(r["seed"]), r["sensor"], r["arm"],
                     *(flag(r[k]) for k in visit_fields)) for r in room]
    opening_labels = [(int(r["case"]), r["kind"], flag(r["perturbed"]),
                       *(flag(r[k]) for k in aperture_fields)) for r in openings]
    if len({r[:4] for r in visit_labels}) != 72 or len(room) != 72:
        raise ValueError("Expected one record for each layout/seed/sensor/visit-policy condition")
    if len({(r[0], r[2]) for r in opening_labels}) != 480 or len(openings) != 480:
        raise ValueError("Expected two reference motions for each of 240 aperture geometries")

    result = {"visit_decision_sha256": fingerprint(visit_labels), "aperture_decision_sha256": fingerprint(opening_labels)}
    result["mission_endpoints"] = {}
    for arm in ("crossing", "depth"):
        cohort = [r for r in room if r["arm"] == arm]
        result["mission_endpoints"][arm] = {"flights": len(cohort), **{
            k: sum(flag(r[k]) for r in cohort) for k in visit_fields}}
    result["aperture_motion_references"] = len(openings)
    result["equal_envelope_disagreements"] = {
        arm: sum(r["ray_" + arm] != r["sweep_" + arm] for r in openings) for arm in ("nominal", "expanded")}
    result["perturbed"] = {}
    cohort = [r for r in openings if flag(r["perturbed"])]
    for arm in ("nominal", "expanded"):
        decisions = [(flag(r["sweep_" + arm]), flag(r["contact"])) for r in cohort]
        result["perturbed"][arm] = {
            "admitted_with_contact": sum(admitted and contact for admitted, contact in decisions),
            "admitted": sum(admitted for admitted, _ in decisions),
            "rejected_without_contact": sum(not admitted and not contact for admitted, contact in decisions),
            "no_contact": sum(not contact for _, contact in decisions)}
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("room_csv", type=Path)
    cli.add_argument("aperture_csv", type=Path)
    cli.add_argument("--reference", type=Path, default=Path(__file__).with_name("primary_reference.json"))
    args = cli.parse_args()
    result = compute(args.room_csv, args.aperture_csv)
    print(json.dumps(result, indent=2, sort_keys=True))
    if result != json.loads(args.reference.read_text()):
        raise SystemExit("Primary decisions differ from the archived fixed-input reference")
