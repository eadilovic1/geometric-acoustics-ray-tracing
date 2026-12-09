"""Compute OpenMP scaling at 50,000 rays and verify native AVX2 fingerprints."""

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    summary = read(OUT / "summary.csv")
    traces = {(row["case"].removesuffix(".csv.samples.csv"), row["variant"], int(row["rays"])):
              float(row["median_ms"]) for row in summary if row["phase"] == "trace"}
    serial = traces["baseline", "serial", 50_000]
    controls = {"serial": ("baseline", "serial"), "avx2-original": ("baseline", "avx2"),
                "avx2-packet": ("final-small", "avx2")}
    with (OUT / "openmp-speedup.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["mode", "schedule", "threads", "trace_ms", "speedup_vs_one_omp_thread",
                         "parallel_efficiency", "speedup_vs_same_native_backend", "speedup_vs_serial"])
        for mode, (native_case, variant) in controls.items():
            native = traces[native_case, variant, 50_000]
            for schedule in ("static", "dynamic", "guided"):
                reference = traces[f"omp-{mode}-{schedule}-1", variant, 50_000]
                for threads in (1, 2, 4, 8):
                    time = traces[f"omp-{mode}-{schedule}-{threads}", variant, 50_000]
                    speed = reference / time
                    writer.writerow([mode, schedule, threads, time, speed, speed / threads,
                                     native / time, serial / time])

    before = {(row["rays"], row["phase"]): row for row in read(OUT / "baseline.csv")
              if row["variant"] == "avx2"}
    fields = ("emitted", "segments", "surface_hits", "ear_hits", "checksum")
    with (OUT / "native-avx2-parity.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["rays", "phase", "field", "original", "packet", "identical"])
        for row in read(OUT / "final-small.csv"):
            original = before[row["rays"], row["phase"]]
            for field in fields if row["phase"] == "trace" else ("checksum",):
                writer.writerow([row["rays"], row["phase"], field, original[field],
                                 row[field], original[field] == row[field]])


if __name__ == "__main__":
    main()
