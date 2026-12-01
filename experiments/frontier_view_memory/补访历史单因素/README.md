# Does retaining earlier positions change a completed mission?

This paired experiment uses 12 previously unused HouseExpo floor plans, eligibility ranks 85–96. Both arms use the same frontier search, nearest-center continuation, 120 Hz rigid-body simulation and 1,800 s budget. At the first empty frontier list, one arm retains earlier measured vehicle positions. The other clears the earlier positions and derived cache once, retaining the current valid sample.

## Recompute the primary result

Run `python3 recompute_paired_time.py` from this directory. It checks the archived 24-row score table, matches both flights on each floor plan, applies the registered failure cost, and evaluates the exact two-sided sign test after removing tied differences. Python's standard library is sufficient. The two arms completed the same nine missions. Retention was shorter on seven plans and longer on two, with three ties. The median paired duration difference was −85.800 s (p = 0.1796875).

## Original experiment

The registration and its SHA-256 lock, layout identifiers, assignment approval, actual flight score table, per-plan scores, and 192 raw-file hashes accompany the source. Install NumPy, SciPy and Shapely 2 for plan regeneration. For a full rerun from the public checkout, run `python3 prepare_inputs.py /path/to/json.tar.gz /path/to/map_id_test.txt` with the two pinned HouseExpo inputs. This invokes the original selectors in their registered directory layout and verifies all twelve geometry and twelve offline label files. Build the published frontier adapter using the preceding experiment's source and compiler environment or use the archived ARM64 Linux library. The original lock checks the library bytes. The full research archive supplies all 24 recorded missions and the exact binary.

Run `python3 test_history_gate.py` for the frozen gate and fixture checks. Run `python3 run_history.py` for the passive environment check. In a clean directory dedicated to this batch, `python3 run_history.py --run` writes the default raw-run directory and `python3 score_history.py` scores it. Use a separate extracted copy to rescore the recorded trajectories with their original seals. Building and running the physics simulation additionally requires the software versions in the parent project. This experiment used a rigid-body simulator and an adapter to the published m-explore frontier core. The separate native Gazebo/PX4 flights used their own execution chain.
