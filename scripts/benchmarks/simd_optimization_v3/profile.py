"""Instrument the same v3 tracing sources in separate objects."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "build/benchmark-results/simd_optimization_v3"
BUILD = ROOT / "build/simd-baseline/src"
RSP = "CMakeFiles/AcousticsSerialBench.dir"
ENV = dict(os.environ, PATH=r"C:\msys64\ucrt64\bin;" + os.environ["PATH"])


def main():
    out = HERE / "profile"
    out.mkdir(parents=True, exist_ok=True)
    objects = []
    for name in ("AcousticSimulation", "AcousticSimulationAVX2", "BVH"):
        obj = f"{name}.v3-profile.o"
        isa = ["-mavx2", "-mfma"] if name.endswith("AVX2") else []
        subprocess.run(["g++", "-DACOUSTICS_SIMD_PROFILE=1", "-DACOUSTICS_HAS_OPENMP=1",
                        "-DSPDLOG_COMPILED_LIB", "-O3", "-DNDEBUG", "-fopenmp",
                        "@CMakeFiles/RendererLib.dir/includes_CXX.rsp", *isa, "-c",
                        str(ROOT / "src/opengl/acoustics" / f"{name}.cpp"), "-o", obj],
                       cwd=BUILD, env=ENV, check=True)
        objects.append(obj)
    exe = BUILD / "AcousticsV3Profile.exe"
    subprocess.run(["g++", "-fopenmp", f"@{RSP}/objects1.rsp", *objects,
                    f"@{RSP}/linkLibs.rsp", "-o", exe.name], cwd=BUILD, env=ENV, check=True)
    neon = str(ROOT / "assets/models/gltf/dragon_gate_inn_with_neon/scene.gltf")
    for scene, args in (("medium", ["--bisect", "6"]), ("neon", ["--neon", neon])):
        for name, extra in (("bvh4", ["--original-bvh4"]),
                            ("packet", ["--bvh4", "--packet-bvh"]),
                            ("hybrid", ["--bvh4", "--packet-bvh", "--min-lanes", "3"]),
                            ("fast", ["--bvh4", "--packet-bvh", "--fast-slabs"])):
            with (out / f"{scene}-{name}.log").open("wb") as file:
                subprocess.run([str(exe), "--rays", "30000", "--variant", "avx2",
                                "--profile", "--repeats", "1", *args, *extra],
                               stdout=file, stderr=subprocess.STDOUT, cwd=ROOT, env=ENV, check=True)


if __name__ == "__main__":
    main()
