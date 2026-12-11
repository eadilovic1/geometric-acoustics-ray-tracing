"""Build and run GNU gprof or software-counter variants against a Release build."""

import argparse
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--counters", action="store_true")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[3]
    output = root / "build/benchmark-results/simd_optimization_v2"
    output.mkdir(parents=True, exist_ok=True)
    base = args.build.resolve()
    snapshot = args.snapshot.resolve() if args.snapshot else base / "snapshot"
    includes = snapshot / "include" if snapshot.exists() else root / "src/include"
    sources = snapshot / "source" if snapshot.exists() else root / "src/opengl/acoustics"
    working = base / "src"
    flags = ["-DACOUSTICS_SIMD_PROFILE=1"] if args.counters else ["-pg"]
    bench = "CMakeFiles/AcousticsSerialBench.dir"
    renderer = "CMakeFiles/RendererLib.dir"
    objects = []
    for name in ("AcousticSimulation", "AcousticSimulationAVX2", "BVH"):
        obj = f"{name}.profile.o"
        isa = ["-mavx2", "-mfma"] if name.endswith("AVX2") else []
        subprocess.run(["g++", *flags, "-O3", "-g", "-DNDEBUG", "-fopenmp",
                        "-DACOUSTICS_HAS_OPENMP=1", "-DSPDLOG_COMPILED_LIB",
                        f"-I{includes}", f"@{renderer}/includes_CXX.rsp", *isa,
                        "-c", str(sources / f"{name}.cpp"), "-o", obj],
                       cwd=working, check=True)
        objects.append(obj)
    executable = working / "AcousticsProfile.exe"
    subprocess.run(["g++", *flags, "-fopenmp", f"@{bench}/objects1.rsp",
                    *objects, f"@{bench}/linkLibs.rsp", "-o", executable.name],
                   cwd=working, check=True)
    for backend in ("sse2", "avx2"):
        count, repeat = ("50000", "1") if args.counters else ("500000", "3")
        kind = "counters" if args.counters else "gprof-run"
        with (output / f"{backend}-{kind}.log").open("wb") as log:
            subprocess.run([str(executable), "--rays", count, "--variant", backend,
                            "--profile", "--repeats", repeat],
                           cwd=working, check=True, stdout=log, stderr=subprocess.STDOUT)
        if not args.counters:
            with (output / f"{backend}-gprof.txt").open("wb") as profile:
                subprocess.run(["gprof", "-b", executable.name, "gmon.out"],
                               cwd=working, check=True, stdout=profile)


if __name__ == "__main__":
    main()
