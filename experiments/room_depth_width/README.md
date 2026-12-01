# Room depth, door width, and entry confirmation

Run from the repository root to analyze the compact per-seed reference with
Python 3.10 and its standard library.

```sh
python3 experiments/room_depth_width/reproduce.py
```

The reference covers 144 PyBullet attempts across two disjoint sets of 12
seeds. A seed is the unit of pairing. In the 96-attempt factorial, each seed
crosses shallow and deep rooms, narrow and wide doors, and both confirmation
rules. In the 48-attempt transfer, each seed uses a fixed mixture of door
widths, randomized door centres, and one of two balanced launch locations, then
crosses room depth and confirmation rule. The transfer describes the joint
change in geometry and launch location.

## Frozen model and scoring

Each map has the same five-room corridor, rectangular rooms without partitions,
and full-height doors on a 0.5 m grid. Shallow room depths are five to seven
cells. The matched deep layout adds four cells to each room. Door widths are
three or five cells. The nominal range sensor accumulates 2D occupancy rays
sampled at stops. Its opening detector uses measured free and occupied cells
and the known corridor axis. The original entrance labels are absent from the
online sensor view. Removing the labels and room-scoring regions left the plan,
termination decision, and reported openings unchanged in the corresponding
discrete replay for all configured conditions.

Both policies use a three-cell target, the same 800-edge exploration budget,
and the same rigid-body dynamics and landing check. The intervention changes
when the policy confirms an observed entrance. First-row mission closure
requires whole-body entry into all five rooms, a three-second dwell at launch
and touchdown, with no obstacle contact. Third-row closure uses the same
trajectory and starts the room scoring region two cells farther inside.

## Reference results

In the factorial, both rules closed all 48 first-row missions. Third-row
closure went from 0/12 to 12/12 in shallow rooms at each door width. Both rules
closed all 12 deep-room missions at each width. Shallow crossing-only flights
missed the third row of room 1 with narrow doors and room 3 with wide doors.
Each shallow treatment cell produced one distinct full-precision trajectory
sequence across its 12 independent geometry settings.

In the transfer, both rules closed all 24 first-row missions. Shallow
third-row closure went from 4/12 to 12/12, with four improvements at each
launch location. Deep third-row closure was 12/12 for each rule. Each of the
four treatment cells had 12 distinct sampled trajectory sequences and 12
distinct executed grid routes. There were 41 distinct sequences of each kind
across all 48 attempts.

All 144 attempts landed, observed all reference free cells, and detected
every true door geometry. There were no obstacle contacts. The results concern
the specified procedural layouts, nominal rays, routing and simulator
dynamics. The two door widths lie within the detector's three-to-six-cell
support.

`reference.csv` has one compact row per attempt and can be paired by cohort,
seed, depth and width. Times are simulation seconds from start to the physical
exit. The 3D path length is the sampled position polyline in metres. Missed-room
fields list procedural room indices. Sequence classes are anonymous identifiers
for identical sampled sequences within a cohort. Executed grid-route classes
were recorded for the transfer. `protocol.json` records seeds, model settings,
reference and source checksums, and the fingerprints of the original complete
geometry tables.

## Regenerate geometry or replay one pair

Use the pinned Python 3.10, NumPy and PyBullet environment for the
[paired room-entry experiments](../paired_room_aperture/). The code generates
all layouts directly from their seeds. The commands below verify the 48
factorial maps and 24 transfer maps against the frozen geometry fingerprints,
and run both rules on the first shallow/narrow factorial seed.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/room_depth_width/reproduce.py geometry
python3 experiments/room_depth_width/reproduce.py replay
```

The replay checks first-row closure, third-row closure, landing, contact, and
door count. It reports observed time and path-length differences. Pass
`--out replay-output` to retain the generated 10 Hz poses locally. To replay a
transfer pair use `replay --cohort transfer`. Both cohorts also support
`--seed`, `--depth`, and `--width` within the frozen design. To reproduce the
exploratory 20,000-draw whole-seed bootstrap intervals, run
`python3 experiments/room_depth_width/reproduce.py analyze --bootstrap`;
constant observed contrasts have no interval.

This release uses the repository's [MIT License](../../LICENSE). The
reference rows and procedural geometry belong to the synthetic Bullet study.
