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
