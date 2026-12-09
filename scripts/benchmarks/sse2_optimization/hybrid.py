"""Measure the final SSE2 OpenMP matrix and a same-series final comparison."""
from measure import NEW, OLD, run


def main():
    for mode in ("serial", "sse2"):
        run("openmp50", f"native-{mode}", 50000, mode, NEW)
    for schedule in ("static", "dynamic", "guided"):
        for threads in (1, 2, 4, 8):
            run("openmp50", f"sse2-{schedule}-{threads}", 50000, "sse2", NEW,
                ["--openmp", "--threads", str(threads), "--schedule", schedule])
    for label, variant, executable, options in (
        ("serial", "serial", NEW, []),
        ("sse2-original", "sse2", OLD, []),
        ("sse2", "sse2", NEW, []),
        ("avx2-original", "avx2", OLD, ["--bvh4"]),
        ("avx2-v2", "avx2", OLD.parent.parent / "v3-control/AcousticsSerialBench.exe", []),
        ("avx2", "avx2", NEW, []),
        ("sse2-guided8", "sse2", NEW, ["--openmp", "--threads", "8", "--schedule", "guided"]),
        ("serial-guided8", "serial", NEW, ["--openmp", "--threads", "8", "--schedule", "guided"]),
        ("avx2-guided8", "avx2", NEW, ["--openmp", "--threads", "8", "--schedule", "guided"]),
    ):
        run("matched250", label, 250000, variant, executable, options, audio=True)


if __name__ == "__main__":
    main()
