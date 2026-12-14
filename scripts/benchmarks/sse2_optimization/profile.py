"""Build the counters in separate artifacts without modifying the Release executable."""
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "build/benchmark-results/sse2_optimization"
BUILD = ROOT / "build/simd-baseline/src"
RSP = "CMakeFiles/AcousticsSerialBench.dir"
ENV = dict(os.environ, PATH=r"C:\msys64\ucrt64\bin;" + os.environ["PATH"])


def main():
    out = HERE / "profiles"
    out.mkdir(parents=True, exist_ok=True)
    objects = []
    for name in ("AcousticSimulation", "AcousticSimulationAVX2", "BVH"):
        obj = f"{name}.sse2-study.o"
        isa = ["-mavx2", "-mfma"] if name.endswith("AVX2") else [
            "-march=x86-64", "-mno-sse3", "-mno-avx", "-mno-fma"]
        subprocess.run(["g++", "-DACOUSTICS_SIMD_PROFILE=1", "-DACOUSTICS_HAS_OPENMP=1",
                        "-DSPDLOG_COMPILED_LIB", "-O3", "-DNDEBUG", "-fopenmp",
                        "@CMakeFiles/RendererLib.dir/includes_CXX.rsp", *isa, "-c",
                        str(ROOT / "src/opengl/acoustics" / f"{name}.cpp"), "-o", obj],
                       cwd=BUILD, env=ENV, check=True)
        objects.append(obj)
    exe = BUILD / "AcousticsSse2Profile.exe"
    subprocess.run(["g++", "-fopenmp", f"@{RSP}/objects1.rsp", *objects,
                    f"@{RSP}/linkLibs.rsp", "-o", exe.name], cwd=BUILD, env=ENV, check=True)
    for mode in ("original", "acoustic", "geometry", "optimized", "packet"):
        with (out / f"{mode}.log").open("wb") as file:
            subprocess.run([str(exe), "--rays", "50000", "--variant", "sse2", "--sse2-mode", mode,
                            "--profile", "--repeats", "1"], stdout=file, stderr=subprocess.STDOUT,
                           cwd=ROOT, env=ENV, check=True)


if __name__ == "__main__":
    main()
