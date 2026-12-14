import csv
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "build/benchmark-results/sse2_optimization"
BUILD = ROOT / "build/simd-baseline"
NEW = BUILD / "src/AcousticsSerialBench.exe"
OLD = BUILD / "sse2-control/AcousticsSerialBench.exe"
ENV = dict(os.environ, PATH=r"C:\msys64\ucrt64\bin;" + os.environ["PATH"])
SIZES = (50000, 100000, 250000, 500000, 1000000)


def run(study, case, rays, variant, exe, flags=(), repeats=5, audio=False):
    folder = OUT / study
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"{case}.csv"
    if target.exists():
        raise RuntimeError(f"Result already exists: {target}")
    cmd = [str(exe), "--variant", variant, "--rays", str(rays), "--warmup", "1",
           "--repeats", str(repeats), "--csv", str(target), *flags]
    if not audio:
        cmd.append("--no-audio")
    (folder / f"{case}.json").write_text(json.dumps(cmd, indent=2) + "\n", encoding="utf-8")
    print(study, case, flush=True)
    with (folder / f"{case}.log").open("wb") as log:
        subprocess.run(cmd, env=ENV, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)


def baseline():
    for rays in SIZES:
        run("final", f"{rays}-serial", rays, "serial", OLD)
        run("final", f"{rays}-original", rays, "sse2", OLD)


def experiments():
    for mode in ("original", "acoustic", "geometry", "optimized", "packet"):
        run("ablation", f"{mode}-room", 100000, "sse2", NEW, ["--sse2-mode", mode])
    for mode in ("original", "acoustic", "geometry", "optimized"):
        run("ablation", f"{mode}-medium", 50000, "sse2", NEW,
            ["--sse2-mode", mode, "--subdivide", "3"])
    for mode in ("original", "optimized", "packet"):
        run("ablation", f"{mode}-partial", 1003, "sse2", NEW, ["--sse2-mode", mode])


def final():
    for index, mode in enumerate(("original", "optimized", "optimized", "original")):
        exe = OLD if mode == "original" else NEW
        flags = () if mode == "original" else ("--sse2-mode", "packet")
        run("paired", f"{mode}-{index}", 100000, "sse2", exe, flags)
    for rays in SIZES:
        run("final", f"{rays}-optimized", rays, "sse2", NEW, ["--sse2-mode", "packet"])
    for mode in ("original", "packet"):
        run("paired", f"medium-{mode}", 50000, "sse2", NEW,
            ["--sse2-mode", mode, "--subdivide", "3"])


if __name__ == "__main__":
    {"baseline": baseline, "experiments": experiments, "final": final}[sys.argv[1]]()
