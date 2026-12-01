# Retry policies on 24 held-out floor plans

The experiment changes one decision after the aircraft reaches a frontier viewpoint whose scan gains no new cells. A global map update can clear its failure record, that record can persist through the flight, a new observation within 4.5 m can release it, or its nominal first-unknown ray set can be recomputed. Physics, sensing, target costs and the 1,800 s budget are shared. Ranks 25–48 each receive four flights. The registered primary comparison is view-dependent retry against permanent exclusion, paired by floor plan. Both use the same scorer for five regions, return, dwell, touchdown and motor stop.

Follow the parent README to install dependencies and regenerate the first two selection manifests from the pinned HouseExpo archive. Run the following commands in the parent `frontier_view_memory` directory, using a fresh checkout for each reproduction. `dataset_dir` is the HouseExpo dataset root set during setup.

```bash
python3 重试规则对照/select_extension.py "$dataset_dir/HouseExpo/json.tar.gz" "$dataset_dir/experiments/map_id_test.txt"
python3 重试规则对照/run_rules.py --check
python3 重试规则对照/run_rules.py
python3 重试规则对照/score_rules.py
python3 重试规则对照/verify_archive.py
python3 重试规则对照/plot_retry_controls.py
```

The preflight verifies the execution source and 24 generated input hashes. The flight command requires an unused output directory and runs up to four processes. Results and raw trajectories go under `逐架`. `独立评分` contains the termination, entry, progress and matched-budget records. The archive verifier recomputes the exact paired primary test using SciPy. The figure script writes vector PDF and editable SVG, with the 24 score digests beside the plots. English figures use Times New Roman or DejaVu Serif. Chinese figures use Songti SC when installed. The execution freeze, fixture receipt and source versions are included here. Simulation time, process CPU time and wall time are recorded separately.

## Flight outcomes

The four arms closed 7 (global reset), 15 (range), 19 (view) and 20 (permanent exclusion) of 24 missions. The registered comparison of view against permanent exclusion gave 19 both closed, four both open, and one closed by exclusion alone. Every arm kept both takeoff-settling failures in its denominator. The 96 flight scores and 24 matched records are under `独立评分`. Rebuild the outcome figure without rerunning physics with `python3 重试规则对照/plot_retry_controls.py` from the parent directory.

The adjacent `重试判据等价复算` directory provides the measured replay of all view-policy decisions in plans 13–48. To regenerate it after running those flights, execute `python3 copy_inputs.py` from that directory and follow its replay instructions. The CPU timing applies only to the two recorded prefixes described by the timing receipt.
