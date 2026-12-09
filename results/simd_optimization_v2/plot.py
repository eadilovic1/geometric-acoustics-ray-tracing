"""Generate publication figures from the measured summaries."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    with args.summary.open(encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained")
    for axis, phase, title in zip(axes, ("trace", "total"), ("Trasiranje", "Zbir računskih faza")):
        for case, variant, label in (("baseline", "serial", "Serial"), ("baseline", "sse2", "SSE2"),
                                     ("baseline", "avx2", "AVX2 BVH4"),
                                     ("final-small", "avx2", "AVX2 paketi")):
            series = sorted((row for row in rows if row["case"] == f"{case}.csv.samples.csv"
                             and row["variant"] == variant and row["phase"] == phase),
                            key=lambda row: int(row["rays"]))
            if series:
                axis.plot([int(row["rays"]) for row in series],
                          [float(row["median_ms"]) / 1000 for row in series], "o-", label=label)
        axis.set(title=title, xlabel="Broj zraka", ylabel="Medijana vremena (s)")
        axis.xaxis.set_major_formatter(FuncFormatter(lambda number, _: f"{number / 1000:g}k"))
        axis.grid(alpha=0.2)
        axis.legend(frameon=False)
    fig.savefig(args.summary.with_name("baseline.png"), dpi=180)
    plt.close(fig)

    matrix = [row for row in rows if row["case"].startswith("omp-") and row["phase"] == "trace"]
    if matrix:
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
        for axis, schedule in zip(axes, ("static", "dynamic", "guided")):
            for mode, label in (("serial", "Scalar + OpenMP"), ("avx2-original", "AVX2 + OpenMP"),
                                ("avx2-packet", "AVX2 paketi + OpenMP")):
                series = sorted((row for row in matrix if row["case"].startswith(f"omp-{mode}-{schedule}-")), key=lambda row: int(row["threads"]))
                if series:
                    axis.plot([int(row["threads"]) for row in series],
                              [float(row["median_ms"]) for row in series], "o-", label=label)
            axis.set(title=schedule, xlabel="Broj niti", xticks=[1, 2, 4, 8])
            axis.grid(alpha=0.2)
        axes[0].set_ylabel("Medijana trasiranja (ms)")
        axes[-1].legend(frameon=False)
        fig.savefig(args.summary.with_name("openmp.png"), dpi=180)


if __name__ == "__main__":
    main()
