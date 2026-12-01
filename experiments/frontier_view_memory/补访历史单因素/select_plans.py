"""Select the fixed external five-room plans without consulting any mission output."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tarfile

import numpy as np
from scipy.ndimage import binary_erosion, label
from shapely import contains_xy
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parent
ARCHIVE_SHA = "dad4a7d230937bdfe1d57c91330e697b625ec681eefd9cda3159082a939b4f2f"
TEST_SHA = "00dacaf98adc33477afe601e2f3032a4ff329ef617f6ea7a3a43a21a0ccc4df5"
REVISION = "45e2b2505f6ea1fe49c0203f14efb7ce20b94e7c"
EXCLUDED = {"Balcony","Aeration","Outdoor","Garage","Terrace","Patio","Porch","Garden"}
GRID = .25
RADIUS = float(np.hypot(.165, .045))


def pin(path):
    return sha256(path.read_bytes()).hexdigest()


def dump(path, value):
    payload = (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if path.exists() and path.read_bytes() != payload:
        raise RuntimeError("Would change a frozen source: " + str(path))
    path.write_bytes(payload)
    return sha256(payload).hexdigest()


def room_masks(x, y, boxes):
    """Entire conservative body projection lies in only one annotation."""
    inside, overlaps = [], []
    for x0, y0, x1, y1 in boxes:
        inside.append((x >= x0 + RADIUS) & (y >= y0 + RADIUS) &
                      (x <= x1 - RADIUS) & (y <= y1 - RADIUS))
        dx = np.maximum(np.maximum(x0 - x, x - x1), 0.)
        dy = np.maximum(np.maximum(y0 - y, y - y1), 0.)
        overlaps.append(dx * dx + dy * dy <= RADIUS * RADIUS)
    intersections = np.sum(overlaps, axis=0)
    return np.array([mask & (intersections == 1) for mask in inside])


def select(record, source_digest):
    annotations = record["room_category"]
    if set(annotations) & EXCLUDED:
        return "outdoor_or_service_label"
    labels = defaultdict(list)
    for category, room_list in annotations.items():
        for box in room_list:
            labels[tuple(box)].append(category)
    if len(labels) != 5:
        return "not_five_unique_boxes"
    verts = np.asarray(record["verts"], dtype=float)
    lo, hi = np.min(verts, axis=0), np.max(verts, axis=0)
    if np.any(hi - lo < 4.) or np.any(hi - lo > 18.):
        return "span_outside_range"
    shift = 1. - lo
    polygon = Polygon(verts + shift)
    if not polygon.is_valid or polygon.is_empty or polygon.area <= 0:
        return "invalid_source_polygon"
    nx, ny = np.ceil((hi + shift) / GRID).astype(int) + 3
    x, y = np.mgrid[:nx, :ny] * GRID
    grid = contains_xy(polygon, x, y)
    centers = binary_erosion(grid, np.ones((3,3), dtype=bool))
    components, count = label(centers)
    if count == 0:
        return "no_supported_center"
    largest = 1 + int(np.argmax(np.bincount(components.ravel())[1:]))
    connected = components == largest
    cells = np.argwhere(connected)
    distances = np.sum((cells * GRID - 2.)**2, axis=1)
    home = cells[np.argmin(distances)].tolist()
    annotation = []
    for source_box in sorted(labels):
        box = (np.asarray(source_box) + np.tile(shift, 2)).tolist()
        annotation.append({"box_m": box, "labels": sorted(labels[source_box])})
    supports = room_masks(x, y, [room["box_m"] for room in annotation])
    n_room = (supports & connected).sum(axis=(1, 2)).tolist()
    if min(n_room) == 0:
        return "unreachable_exclusive_room_interior"
    name = record["id"]
    seed = int.from_bytes(sha256(("external-wind/" + name).encode()).digest()[:4], "big")
    scene = dict(house_id=name, seed=seed, grid_m=GRID, free_cells=np.argwhere(grid).tolist(), home_cell=home)
    truth = dict(house_id=name, evaluation_rooms=annotation, original_to_world_translation_m=shift.tolist(),
                 source_json_sha256=source_digest, circumscribed_radius_m=RADIUS,
                 connected_center_cells=int(connected.sum()), center_cells_by_exclusive_room=n_room)
    return scene, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("test_ids", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    if pin(args.archive) != ARCHIVE_SHA or pin(args.test_ids) != TEST_SHA:
        raise ValueError("Use the pinned HouseExpo archive and published test split.")
    ids = set(args.test_ids.read_text().split())
    five = {}
    with tarfile.open(args.archive) as archive:
        for member in archive:
            name = Path(member.name).stem
            if not member.isfile() or name not in ids:
                continue
            payload = archive.extractfile(member).read()
            record = json.loads(payload)
            if record["id"] != name:
                raise ValueError("House ID mismatch")
            if record["room_num"] == 5:
                five[name] = (record, sha256(payload).hexdigest())
    rank = lambda name: sha256(("five-room-external-v1/" + name).encode()).hexdigest()
    selected, exclusions = [], []
    for child in ("户型", "离线房区"):
        (args.out / child).mkdir(parents=True, exist_ok=True)
    for name in sorted(five, key=rank):
        outcome = select(*five[name])
        if isinstance(outcome, str):
            exclusions.append(dict(house_id=name, reason=outcome))
            continue
        scene, labels = outcome
        scene_sha = dump(args.out / "户型" / (name + ".json"), scene)
        labels_sha = dump(args.out / "离线房区" / (name + ".json"), labels)
        selected.append(dict(house_id=name, rank_hash=rank(name), scene_sha256=scene_sha,
                             labels_sha256=labels_sha, source_json_sha256=labels["source_json_sha256"]))
        if len(selected) == 12:
            break
    if len(selected) != 12:
        raise RuntimeError("External sample incomplete")
    receipt = dict(git_revision=REVISION, archive_sha256=ARCHIVE_SHA, split_sha256=TEST_SHA,
                   test_ids=len(ids), raw_five_room_ids=len(five), earlier_exclusions=exclusions, selected=selected)
    digest = dump(args.out / "户型选择清单.json", receipt)
    registration = args.out / "冻结收据.json"
    if not registration.exists():
        dump(registration, dict(selected_utc=datetime.now(timezone.utc).isoformat(), manifest_sha256=digest,
             protocol_sha256=pin(ROOT/"试验协议.md"), selector_sha256=pin(Path(__file__))))
    print(f"{len(ids)} test IDs; {len(five)} with five rooms; {len(selected)} selected; {len(exclusions)} earlier exclusions; {digest}")


if __name__ == "__main__":
    main()
