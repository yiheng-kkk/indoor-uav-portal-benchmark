# Paired room-entry and aperture experiments

The first experiment changes when an observed room entrance is recorded as visited. Both flight policies use the same openings, three-cell target depth, rigid-body dynamics, and sensor realization. Eighteen building configurations and two sensing conditions give 36 pairs. The primary outcome requires first-row whole-body entry into all five rooms followed by return to launch and touchdown in that flight. Entry at the third row is scored from the same flight logs.

The second experiment compares discrete rays with continuous collision sweeps. It uses two body envelopes on 240 window geometries and initial states, with a nominal and a disturbed reference motion for each. A separate Bullet query classifies contact. The CSV retains admission decisions, contact stage and object, and both reference sampling resolutions.

## Reproduce both experiments

Run from this directory using Python 3.10 on Linux. On x86-64, install the pinned wheels in a virtual environment.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r ../../requirements-3d.txt
```

On Ubuntu 22.04 ARM64, build PyBullet 3.2.7 from the source distribution. NumPy 1.21.5 has an ARM64 wheel.

```sh
sudo apt-get update
sudo apt-get install -y --no-install-recommends build-essential python3.10-dev python3-venv python3-wheel
python3.10 -m venv --system-site-packages .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: numpy==1.21.5
python -m pip install --no-build-isolation --no-deps --no-binary=pybullet pybullet==3.2.7
```

Run both experiments and compare the decisions from the resulting CSV files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python entry_confirmation_ablation.py --workers 4 --out results/room
python equal_envelope_holdout.py --workers 4 --out results/aperture
python verify_primary.py results/room/刚体确认消融逐轮.csv results/aperture/等包络留出逐条.csv
```

The final command checks the decision vector of every flight and every aperture reference against the archived SHA-256 fingerprints in `primary_reference.json`. The room fingerprints cover first- and third-row mission closure, touchdown at home, and obstacle contact. The aperture fingerprints cover all four checker–envelope decisions and contact at 1 and 2 mm sampling. Elapsed computation time and floating-point trajectory coordinates are reported by the simulators and are excluded from the binary-decision fingerprints.

A fresh four-vCPU Ubuntu 22.04.5 ARM64 guest reproduced both fingerprints using a source build of PyBullet and four worker processes. Against the archived CSVs, the maximum difference in flight path length was 0.000479 m. The maximum difference in sampled penetration depth was 0.00000121 m. This execution repeats the original fixed inputs.

The 36 pairs share six seed blocks across layouts and sensing conditions. Both policies achieved 36/36 primary closures. Third-row closure changed from 30/36 to 36/36. With prescribed disturbance, expanding the checking envelope changed contact among admitted requests from 26/141 to 0/109 and rejection among contact-free requests from 1/116 to 7/116.
