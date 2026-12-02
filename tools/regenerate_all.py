#!/usr/bin/env python3
"""Rebuild EVERYTHING derived from arm_params.yaml, in order:

  1. URDFs                       tools/generate_urdf.py
  2. analyses + figures          analysis/*.py  -> docs/figures, docs/results.json
  3. demo GIFs + camera image    windows/standalone_demo.py (headless)
  4. README / RESULTS numbers    tools/build_docs.py
  5. tests                       pytest (unless --no-tests)

Usage:  python3 tools/regenerate_all.py [--no-tests] [--no-media]
Run it after you change any dimension, mass, limit or the scene.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(cmd, cwd=ROOT):
    t0 = time.time()
    print(f"\n$ {' '.join(str(c) for c in cmd)}")
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)
    print(f"  ({time.time() - t0:.0f}s)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--no-media", action="store_true")
    a = ap.parse_args()
    run([PY, "tools/generate_urdf.py"])
    for s in ("arm_design.py", "workspace.py", "ik_benchmark.py", "torque_sizing.py", "task_eval.py"):
        run([PY, s], cwd=ROOT / "analysis")
    if not a.no_media:
        media = ROOT / "docs" / "media"
        media.mkdir(parents=True, exist_ok=True)
        run([PY, "windows/standalone_demo.py", "--task", "pick", "--headless", "--record", media / "pick_place.gif"])
        run([PY, "windows/standalone_demo.py", "--input", "synthetic", "--headless", "--seconds", "24",
             "--record", media / "gesture_teleop.gif"])
    run([PY, "tools/build_docs.py"])
    if not a.no_tests:
        run([PY, "-m", "pytest", "-q", "test"], cwd=ROOT / "ros2_ws" / "src" / "arm6_control")
    print("\nAll artefacts regenerated.")


if __name__ == "__main__":
    main()
