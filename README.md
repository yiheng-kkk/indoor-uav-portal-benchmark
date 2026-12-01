# Indoor UAV Portal Benchmark

A deterministic, paired indoor exploration simulator for testing whether an
agent physically enters rooms that can be observed from the hallway.

## Reproduce the experiments

Python 3.10 or later. The benchmark and tests use only the standard library.

```bash
python3 -m unittest discover -s tests -v
python3 benchmark.py --seeds 20 --workers 4 --out results
```

`run_results.json` contains 480 runs, including the full horizontal trace, the
independent room-visit counter, explored-cell counts and vertical contact
receipts. `summary.json` reports 240 nominal paired runs and 240 range-sensitivity
runs. Seeds 0–19 select geometry and starting cells within each of three scene
families. The nominal condition uses a sensor radius of nine 0.5 m cells.
Sensitivity runs reuse the same scenes at six and twelve cells.

The policies use simulated occupancy observations plus idealized aperture
observations. They receive no room identities or room boundary geometry. An
entry event requires an executed transition through a locally detected aperture
and a subsequent position sufficiently far inside. A separate evaluator uses
the actual room geometry to count visits before return. A task pass requires
five visits, return to the same starting cell, and contact under the bounded
vertical model. Coverage is computed independently from the room-visit score.

The implementation is a planar exploration benchmark with a simplified
vertical model. ROS, Gazebo and PX4 flight bags and external planners are
outside this release. Results should be compared between matched benchmark
policies, rather than presented as results of FUEL, FALCON, or a hardware test.

The batch's reproducible aggregate and execution hashes are included under
`reference/`. Rounding follows the emitted JSON.

## Three-dimensional rigid-body extension

Install the pinned PyBullet client and NumPy into a dedicated Python environment:

```bash
python3 -m pip install -r requirements-3d.txt
OPENBLAS_NUM_THREADS=1 python3 rigid_room.py --preflight --workers 4 --out probe
OPENBLAS_NUM_THREADS=1 python3 rigid_room.py --seeds 8 --workers 8 --out results-3d
```

The physical runner connects the existing exploration policy to the Bullet
rigid-body simulation. Its six-degree-of-freedom plant includes four thrust
inputs, rotor lag and geometry contact. Motion edges are committed only
after the tracking controller reaches the target. At the start cell, an
independent contact check verifies the 3-second dwell and touchdown. Plane
occupancy sensing uses the benchmark's planar ray model. Height selection
uses geometry rays in the Bullet scene. The runner records true simulated
poses, collision, contact, termination reason and observer settings.

The complete suite contains 96 combinations of two policies, two disturbance
conditions and 24 paired maps; 24 fixed-height ablations; and 48
disturbance-observer-off ablations. The disturbance observer estimates
uncommanded horizontal acceleration from velocity observations, not from the
wind driver. The independent Gazebo/PX4 archives are a separate dataset.

### Paired ablation of vertical clearance enforcement

```bash
OPENBLAS_NUM_THREADS=1 python3 window_clearance_ablation.py --seeds 8 --workers 8 --out results-vertical
```

Each of the 24 pairs uses the same map, start, entry policy and horizontal
height-selection logic. In the control, a blocked vertical scan is recorded
but does not stop the requested height change. In the intervention, the
planner enforces that result. The output saves both decision sequences and
the Bullet contact bodies. The flight prefixes match until the first blocked
height change. On all maps the control contacted a window lintel, and the
intervention completed the five-room mission and touchdown.

### Window profiles and startup compensation

```bash
OPENBLAS_NUM_THREADS=1 python3 window_robustness.py --first-seed 8 --seeds 6 --workers 8 --out results-window
OPENBLAS_NUM_THREADS=1 python3 takeoff_start_ablation.py --workers 8 --out results-takeoff
OPENBLAS_NUM_THREADS=1 python3 verify_joint_window_profile.py --workers 8 --out results-joint
```

The 360-run factorial varies sill and lintel geometry, lateral force, and
enforcement of the vertical clearance decision. The baseline engine
estimates disturbance during takeoff but uses feedback compensation
after takeoff. The 108-run check only enables the same feedback during
takeoff. Seeds 8–13 repeat the diagnostic cases and seeds 14–25 are held
out. The last 90 runs exercise the full mission with both checks enabled.
Closed-aperture cases are scored as controlled refusals. A refusal has no
touchdown claim. The native Gazebo/PX4 flight archive is separate.

## Room-entry and aperture ablations

See [the paired room-entry and aperture experiments](experiments/paired_room_aperture/) for the 72 matched rigid-body flights, 240 window geometries, and per-decision reference checks.

The [room-depth and door-width experiments](experiments/room_depth_width/)
provide compact reference rows and reproducible geometry for the 96-attempt
factorial and 48-attempt transfer study.
