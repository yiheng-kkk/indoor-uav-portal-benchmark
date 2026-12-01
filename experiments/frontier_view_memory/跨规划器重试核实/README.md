# Frontier selection and zero-gain arrivals

This experiment plugs the published explore_lite 2.1.4 C++ cluster search and Costmap2D transforms into the same map, robot, ranging model and executor for three policies. Upstream clustering and costs determine the order. The adapter projects a cluster centroid to a reachable safe grid center that can see the cluster. The 36 measured runs use 12 HouseExpo plans, selection ranks 49–60. The original ROS navigation action server, TF consumption and timeout blacklist are outside this experiment.

In the frozen unrestricted arm, new observations interrupted 767 of 784 dispatched targets. All 17 actual arrivals yielded new cells. The other two policies therefore never received an opportunity to intervene. The three recorded state and observation histories matched in every home. Per arm, 10/12 vehicles took off, observed all reachable reference cells, returned home and stopped. Two of the twelve also occupied all five scored regions.

## Reproduction

Use the HouseExpo archive and test split described in the parent README. From this directory, generate the 12 matched input plans, obtain the exact upstream source blobs and compile the shared library. The upstream repositories supply the terms for their code. The Python wrapper, compatibility headers, selection, scoring and per-flight results are included here.

```bash
python3 select_bridge_houses.py "$dataset_dir/HouseExpo/json.tar.gz" "$dataset_dir/experiments/map_id_test.txt"
python3 fetch_upstream.py
bash build_bridge.sh
python3 test_bridge.py
python3 run_bridge.py
python3 run_bridge.py --run --out fresh_runs
```

Set `dataset_dir` to a local copy of the pinned upstream dataset. The selector checks the first 48 published assignments before generating ranks 49–60. The passive no-flight command and the registered run entry check every source and the compiled library against the frozen receipt. The recorded software used CPython 3.10.12 on ARM64 Ubuntu, NumPy 1.21.5 and PyBullet 3.2.7. A different compiler or architecture can yield another binary digest. Its fixtures can still be evaluated with `test_bridge.py`. The full research archive includes the measured ARM64 library, all raw traces and the original decision log. The figures and counts refer to the frozen binary `0af5666845c434d11842c981fc1b82e327dbd3dba14e387ebd66dcac45125d6d`.
