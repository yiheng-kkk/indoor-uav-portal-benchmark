"""Rebuild the frozen twelve plan inputs from a clean public checkout."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def copy_to(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("test_split", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    args = parser.parse_args()
    inputs = [str(args.archive.resolve()), str(args.test_split.resolve())]
    frozen = (ROOT / "户型选择清单.json").read_bytes()
    plans = json.loads(frozen)["selected"]
    expected = {Path(folder) / (row["house_id"] + ".json"): row[pin]
                for row in plans for folder, pin in (("户型", "scene_sha256"),
                                                    ("离线房区", "labels_sha256"))}
    expected[Path("户型选择清单.json")] = sha256(frozen).hexdigest()
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        history = scratch / "五房闭环论文返修_20261201/数据/公开户型同执行器对照"
        for name in ("试验协议.md", "二次留出/协议.md"):
            copy_to(ROOT.parent / name, history / name)
        for name in ("select_plans.py", "二次留出/select_next.py"):
            copy_to(ROOT.parent / name, history / name)
            subprocess.run([sys.executable, str(history / name), *inputs], check=True)
        for folder in ("重试规则对照", "跨规划器重试核实", "前沿耗尽足迹对照"):
            name = Path(folder) / "户型选择清单.json"
            copy_to(ROOT.parent / name, history / name)
        selected = scratch / ROOT.name
        for name in ("select_history_houses.py", "select_plans.py"):
            copy_to(ROOT / name, selected / name)
        subprocess.run([sys.executable, str(selected / "select_history_houses.py"), *inputs], check=True)
        for name, digest in expected.items():
            if sha256((selected / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Frozen input differs: {name}")
            target = args.out / name
            if target.exists() and sha256(target.read_bytes()).hexdigest() != digest:
                raise ValueError(f"Existing file differs: {target}")
        for name in expected:
            target = args.out / name
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
                staged = Path(handle.name)
                try:
                    handle.write((selected / name).read_bytes())
                    handle.close()
                    os.replace(staged, target)
                finally:
                    staged.unlink(missing_ok=True)
    print("Verified twelve geometries, twelve independent region labels, and the registered selection.")


if __name__ == "__main__":
    main()
