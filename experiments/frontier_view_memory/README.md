# Frontier-view memory on HouseExpo floor plans

This experiment asks when repeated frontier visits add observations and when they consume the remaining flight time. The vehicle is the repository's six-degree-of-freedom PyBullet quadrotor with ideal horizontal ranging. Physics advances at 120 Hz, including return to the launch point, a three-second hover, landing and motor stop. The simulator receives an occupancy footprint. Planning receives only observations and the aircraft's own trajectory. Held-out annotation boxes enter the offline scorer.

The first cohort comprises the first 12 eligible HouseExpo test plans in a fixed hash order. Three arms share the same frontier search and differ in what they do once it finishes. The second cohort takes the next 12 eligible plans. Its two arms return directly after frontier search. Only the rule for retrying a viewpoint that produced no new cells changes. Both studies retain takeoff failures, timeouts and contacts in their original denominators.

## Inputs and environment

Use Python 3.10 or later, PyBullet 3.2.7, NumPy, SciPy, pandas and Shapely 2. Obtain the upstream floor-plan archive and published test list at the pinned revision. The selectors verify both SHA-256 digests and reproduce the selected IDs from those sources. [HouseExpo dataset](https://github.com/TeaganLi/HouseExpo/tree/45e2b2505f6ea1fe49c0203f14efb7ce20b94e7c) · [HouseExpo paper](https://doi.org/10.1109/IROS45743.2020.9341284)

From the root of this benchmark repository in a Bash shell, run the following in a fresh checkout. Replace the example dataset path with your local copy of HouseExpo.

```bash
repo_dir="$PWD"
dataset_dir="/path/to/HouseExpo"
cd experiments/frontier_view_memory
export PYTHONPATH="$repo_dir/experiments/paired_room_aperture"
export OPENBLAS_NUM_THREADS=1
python3 select_plans.py "$dataset_dir/HouseExpo/json.tar.gz" "$dataset_dir/experiments/map_id_test.txt"
python3 二次留出/select_next.py "$dataset_dir/HouseExpo/json.tar.gz" "$dataset_dir/experiments/map_id_test.txt"
```

The original three-arm experiment writes a measured trajectory, contact stream, decision log, first-observation steps and terminal record for every mission. Use a fresh output directory for each independent reproduction.

```bash
python3 运行器/run_houseexpo.py --inputs 户型 --output first_runs --workers 4
python3 score_external.py first_runs --out first_scores
```

The paired runner checks the original plant and planner digests, applies the included patch to a private copy, and checks the resulting program before launching either arm. The preflight uses the same checks and returns before starting physics.

```bash
python3 前沿调度复核/run_retry_pair.py --original 运行器/run_houseexpo.py --inputs 二次留出/户型 --selection-manifest 二次留出/户型选择清单.json --output second_runs --check
python3 前沿调度复核/run_retry_pair.py --original 运行器/run_houseexpo.py --inputs 二次留出/户型 --selection-manifest 二次留出/户型选择清单.json --output second_runs --workers 4
python3 二次留出/score_pairs.py second_runs --out second_scores
```

The scorer verifies consecutive physics steps and independently integrates the measured three-dimensional trajectory. It checks first floor contact after the H dwell and a grounded, stopped final step, and compares the recorded contact pairs against the per-step flags. It reports occupancy of the launch region separately from entry into the remaining regions and re-entry into the starting region. The paired tables include the actual distance and clock at each comparison. These experiments use one wind phase per selected floor plan and an idealized planar range sensor. The Gazebo/PX4 flights in the paper form a separate study.
