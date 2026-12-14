"""Run the v3 experiments, keeping raw samples and commands in separate folders."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
from shutil import copyfile

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "build/benchmark-results/simd_optimization_v3"
BUILD = ROOT / "build/simd-baseline"
NEW = BUILD / "src/AcousticsSerialBench.exe"
PREV = BUILD / "v3-control/AcousticsSerialBench.exe"
NEON = ROOT / "assets/models/gltf/dragon_gate_inn_with_neon/scene.gltf"
ENV = dict(os.environ, PATH=r"C:\msys64\ucrt64\bin;" + os.environ["PATH"])


def run(folder, label, rays, variant="avx2", extras=(), *, exe=NEW, repeats=5, audio=False):
    out = HERE / folder
    out.mkdir(parents=True, exist_ok=True)
    csv = out / f"{label}.csv"
    if csv.exists():
        raise RuntimeError(f"{csv} already exists")
    command = [str(exe), "--rays", str(rays), "--variant", variant,
               "--warmup", "1", "--repeats", str(repeats), "--csv", str(csv), *extras]
    if not audio:
        command.append("--no-audio")
    (out / f"{label}.json").write_text(json.dumps(command, indent=2) + "\n", encoding="utf-8")
    print(f"{folder}/{label}", flush=True)
    with (out / f"{label}.log").open("wb") as log:
        subprocess.run(command, cwd=ROOT, env=ENV, stdout=log, stderr=subprocess.STDOUT, check=True)


def geometry():
    alternatives = {
        "bvh4": ["--original-bvh4"],
        "lean": ["--lean-bvh4"],
        "packet": ["--bvh4", "--packet-bvh"],
        "hybrid": ["--bvh4", "--packet-bvh", "--min-lanes", "3"],
    }
    for depth in range(8):
        triangles = 12 << depth
        common = ["--bisect", str(depth)] if depth else []
        for label, extra in {**alternatives, "direct": ["--direct-limit", str(triangles)]}.items():
            if label == "direct" and triangles > 192:
                continue
            run("geometry", f"{triangles}-{label}", 30000, extras=common + extra, repeats=5)
    for label, extra in alternatives.items():
        run("geometry", f"neon-{label}", 50000, extras=["--neon", str(NEON), *extra])


def geometry_followup():
    for count in (384, 768, 1536):
        depth = (count // 12).bit_length() - 1
        run("geometry", f"{count}-direct", 30000,
            extras=["--bisect", str(depth), "--direct-limit", str(count)])
    for panels in (6, 18):
        count = 12 + 2 * panels
        for variant, options in (("bvh4", ["--original-bvh4"]), ("lean", ["--lean-bvh4"]),
                                 ("direct", ["--direct-limit", str(count)])):
            run("geometry", f"panels{count}-{variant}", 50000,
                extras=["--panels", str(panels), *options])


    for scene, extra in (("96", ["--bisect", "3"]), ("768", ["--bisect", "6"]),
                         ("neon", ["--neon", str(NEON)])):
        for label, options in (("fast-packet", []), ("fast-hybrid", ["--min-lanes", "3"])):
            run("geometry", f"{scene}-{label}", 30000 if scene != "neon" else 50000,
                extras=[*extra, "--bvh4", "--packet-bvh", "--fast-slabs", *options])


def confirmation():
    for scene, parameters in (("medium", ["--subdivide", "3"]), ("neon", ["--neon", str(NEON)])):
        for index, label in enumerate(("bvh4", "lean", "lean", "bvh4")):
            option = "--lean-bvh4" if label == "lean" else "--original-bvh4"
            run("confirmation", f"{scene}-{label}-{index}", 50000, extras=[*parameters, option])


def recovery_inline():
    for index, mode in enumerate(("prior", "final", "final", "prior")):
        run("recovery_inline", f"{mode}-{index}", 50000, exe=PREV if mode == "prior" else NEW,
            repeats=7)


def use_frozen_measurement(case):
    source = HERE / "regression"
    recorded = source / f"{case}.json"
    stats = source / f"{case}.csv"
    if not recorded.exists() or not stats.exists() or stats.stat().st_size == 0:
        return False
    command = json.loads(recorded.read_text())
    if Path(command[0]).resolve() != PREV.resolve():
        return False
    with stats.open(newline="") as stream:
        if not any(row["phase"] == "trace" and row["repeats"] == "5" for row in csv.DictReader(stream)):
            return False
    dest = HERE / "simd"
    dest.mkdir(parents=True, exist_ok=True)
    for extension in (".json", ".log", ".csv", ".csv.samples.csv"):
        name = case + extension
        if (dest / name).exists():
            raise RuntimeError(f"{dest / name} already exists")
        copyfile(source / name, dest / name)
    print(f"simd/{case} (recorded frozen control)", flush=True)
    return True


def recovery():
    for index, mode in enumerate(("prior", "final", "final", "prior")):
        run("recovery", f"{mode}-{index}", 50000, exe=PREV if mode == "prior" else NEW,
            repeats=7)


def simd():
    variants = {
        "serial": ("serial", PREV, []), "sse2": ("sse2", PREV, []),
        "original": ("avx2", PREV, ["--bvh4"]), "prior": ("avx2", PREV, []),
        "final": ("avx2", NEW, []),
    }
    for index, rays in enumerate((50000, 100000, 250000, 500000, 1000000)):
        cases = list(variants.items())
        shift = index % len(cases)
        for label, (variant, exe, extras) in cases[shift:] + cases[:shift]:
            case = f"{rays}-{label}"
            if exe != PREV or not use_frozen_measurement(case):
                run("simd", case, rays, variant, extras, exe=exe)
    for scene, parameters in (("medium", ["--subdivide", "3"]), ("neon", ["--neon", str(NEON)])):
        for label, (variant, exe, extras) in variants.items():
            run("simd", f"{scene}-{label}", 50000, variant, parameters + extras, exe=exe, audio=True)
    geometry_ab()


def geometry_ab():
    for scene, params in (("medium", ["--bisect", "6", "--min-lanes", "3"]),
                          ("neon", ["--neon", str(NEON)])):
        for label, switches in (("robust", []), ("finite", ["--fast-slabs"])):
            run("slabs", f"{scene}-{label}", 30000, extras=["--bvh4", "--packet-bvh", *params, *switches])


def rng():
    for rays, seeds in ((100000, (11, 29, 42, 73, 127, 251)), (500000, (11, 42, 127)), (1000000, (42,))):
        for seed in seeds:
            common = ["--seed", str(seed)]
            for label, variant, extras in (
                ("serial", "serial", []), ("matched", "serial", ["--matched-rng"]),
                ("sse2", "sse2", []), ("avx2", "avx2", []),
            ):
                run("rng", f"{rays}-{seed}-{label}", rays, variant, common + extras, repeats=1)
            if seed == 42:
                for label, extra in (("emission", ["--matched-emission"]),
                                     ("both", ["--matched-emission", "--matched-rng"])):
                    run("rng", f"{rays}-{seed}-{label}", rays, "serial", common + extra, repeats=1)
    for label, variant, options in (("serial", "serial", []),
                                    ("emission", "serial", ["--matched-emission"]),
                                    ("sse2", "sse2", []), ("avx2", "avx2", [])):
        run("rng", f"direct-{label}", 1000000, variant, ["--direct-only", *options], repeats=1)


def openmp():
    for schedule in ("static", "dynamic", "guided"):
        for threads in (1, 2, 4, 8):
            for variant in ("serial", "avx2"):
                run("openmp", f"{variant}-{schedule}-{threads}", 50000, variant,
                    ["--openmp", "--threads", str(threads), "--schedule", schedule])
    run("openmp", "panels24-native", 50000, extras=["--panels", "6"])
    run("openmp", "panels24-static4", 50000, extras=["--panels", "6", "--openmp",
                                                          "--threads", "4", "--schedule", "static"])
    for variant in ("serial", "avx2"):
        run("openmp", f"native-{variant}", 250000, variant, audio=True)
        run("openmp", f"guided8-{variant}", 250000, variant,
            ["--openmp", "--threads", "8", "--schedule", "guided"], audio=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("geometry", "geometry_followup", "confirmation", "recovery", "recovery_inline", "simd", "rng", "openmp"))
    globals()[parser.parse_args().stage]()
