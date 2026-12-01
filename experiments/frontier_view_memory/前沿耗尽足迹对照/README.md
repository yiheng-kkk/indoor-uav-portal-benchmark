# Physical visits after frontier exhaustion

An aircraft can observe an entire room from its doorway. This experiment compares three actions at the first empty list from the published C++ frontier search. The reference returns home. Two continuations visit reachable known-free centers that lack recorded vehicle positions within 0.75 m and a clear connecting segment. One chooses the nearest center in the safe grid; the other traverses the remaining centers in alternating row order. No policy receives room labels. The evaluator reads whole-body positions and terminal controls independently.

The fixed cohort contains HouseExpo eligibility ranks 61–84, with one 120 Hz flight per assignment, a common 1,800 s mission budget, and three assignments per floor plan. The primary comparison is nearest continuation against immediate return. The original trajectories, scan observations, planner decisions, contacts, footprint queries and timing are in the local research archive. The per-flight table, source hashes, score details and registered example are included here. The scorer distinguishes whole-body occupancy, entry from another region and re-entry into the starting region.

## Reproduce the registered inputs and code

Use the data archive and test list pinned in the parent experiment README. Keep the first four cohort manifests in this checkout. The executable requires GNU C++, NumPy and PyBullet. Scoring also uses pandas, SciPy and Shapely. Run the following from this experiment directory.

```bash
python3 select_footprint_houses.py "$dataset_dir/HouseExpo/json.tar.gz" "$dataset_dir/experiments/map_id_test.txt"
(cd ../跨规划器重试核实 && python3 fetch_upstream.py && bash build_bridge.sh)
cp ../跨规划器重试核实/libhouseexpo_frontiers.so .
python3 test_footprint.py
python3 run_footprint.py
python3 run_footprint.py --run --out fresh_runs
python3 score_footprint.py --runs fresh_runs
```

The passive preflight verifies the registered library and time budget. A different OS or compiler can change a binary hash. The large companion archive includes the measured ARM64 Linux shared library and the recorded scans and poses. The tested build used Ubuntu 22.04, Python 3.10.12 and PyBullet 3.2.7. The score command regenerates the score files in this directory. Use a working copy when preserving a received archive.

The original upstream frontier search and Costmap2D are fetched by immutable Git object and checked against the recorded byte digests. Their respective project licenses apply.
