"""Generate SSE2 comparison tables and figures from measured trace samples."""
from collections import defaultdict
import csv
import math
from pathlib import Path
import re
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAYS = (50000, 100000, 250000, 500000, 1000000)
MODES = ("serial", "original", "optimized")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def fmt(value, digits=2):
    return f"{value:.{digits}f}".replace(".", "{,}")


def tab(file, caption, columns, rows):
    file.write("\\begin{longtable}{@{}l" + "r" * (len(columns) - 1) + "@{}}\n")
    file.write(f"\\caption{{{caption}}}\\\\\n\\toprule\n")
    file.write(" & ".join(columns) + r" \\" + "\n\\midrule\n\\endfirsthead\n")
    file.write("\\toprule\n" + " & ".join(columns) + r" \\" + "\n\\midrule\n\\endhead\n")
    for row in rows:
        file.write(" & ".join(map(str, row)) + r" \\" + "\n")
    file.write("\\bottomrule\n\\end{longtable}\n")


def main():
    cases = {}
    with (ROOT / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["study", "case", "rays", "threads", "n", "mean_ms", "median_ms",
                         "sample_stdev_ms", "min_ms", "max_ms", "rays_per_sec_median"])
        for p in sorted(ROOT.glob("*/*.csv.samples.csv")):
            rows = [r for r in read(p) if r["phase"] == "trace"]
            if not rows:
                continue
            assert all(r["threads"] == "1" for r in rows)
            values = [float(r["ms"]) for r in rows]
            case = p.name.removesuffix(".csv.samples.csv")
            cases[p.parent.name, case] = values
            stats = (mean(values), median(values), stdev(values), min(values), max(values))
            writer.writerow([p.parent.name, case, rows[0]["rays"], 1, len(values), *stats,
                             1000 * int(rows[0]["rays"]) / stats[1]])

    final = {n: {mode: median(cases["final", f"{n}-{mode}"]) for mode in MODES} for n in RAYS}
    with (ROOT / "comparisons.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rays", "backend", "trace_median_ms", "rays_per_sec", "speed_vs_serial",
                         "speed_vs_original_sse2", "reduction_vs_original_percent"])
        table = []
        for n, modes in final.items():
            for mode, time in modes.items():
                name = {"serial": "Serial", "original": "SSE2 original", "optimized": "SSE2 optimizovan"}[mode]
                values = (time, n * 1000 / time, modes["serial"] / time,
                          modes["original"] / time, 100 * (1 - time / modes["original"]))
                writer.writerow([n, mode, *values])
                table.append([f"{n} {name}", fmt(values[0]), fmt(values[1], 0),
                              *(fmt(v) for v in values[2:])])

    peaks = {}
    with (ROOT / "profile-counters.csv").open("w", encoding="utf-8", newline="") as file:
        for p in sorted((ROOT / "profiles").glob("*.log")):
            text = p.read_text(encoding="utf-8")
            last = [line for line in text.splitlines() if "SIMD_PROFILE " in line][-1]
            peaks[p.stem] = {key: int(val) for key, val in re.findall(r"(\w+)=(\d+)", last)}
        writer = csv.DictWriter(file, fieldnames=["mode", *next(iter(peaks.values()))])
        writer.writeheader()
        for mode, counters in peaks.items():
            writer.writerow({"mode": mode, **counters})

    fields = ("emitted", "segments", "surface_hits", "ear_hits", "checksum")
    with (ROOT / "parity.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rays", "field", "original", "optimized", "equal"])
        for n in RAYS:
            before, after = [next(r for r in read(ROOT / "final" / f"{n}-{m}.csv")
                                  if r["phase"] == "trace") for m in ("original", "optimized")]
            for field in fields:
                writer.writerow([n, field, before[field], after[field], before[field] == after[field]])
            assert all(before[field] == after[field] for field in fields if field != "checksum"), n
            assert math.isclose(float(before["checksum"]), float(after["checksum"]),
                                rel_tol=1e-7, abs_tol=1e-12), n

    with (ROOT / "tabele.tex").open("w", encoding="utf-8") as file:
        tab(file, "Medijane trasiranja bez OpenMP-a i relativna poređenja",
            ["Zrake i backend", "ms", "zraka/s", "$S_S$", "$S_{SSE2}$", r"$\Delta t$ (\%)"], table)
        table_stats = []
        for n in RAYS:
            for mode in MODES:
                v = cases["final", f"{n}-{mode}"]
                table_stats.append([f"{n} {mode}", *(fmt(x) for x in (mean(v), stdev(v), min(v), max(v)))])
        tab(file, "Rasipanje pet ponavljanja, vremena u ms",
            ["Zrake i backend", "Prosjek", "St. dev.", "Minimum", "Maksimum"], table_stats)
        tab(file, "Ablacije i uparena kontrola, medijane u ms",
            ["Varijanta", "Medijana"],
            [[key.replace("-", " "), fmt(median(vals))] for (stage, key), vals in cases.items()
             if stage in ("ablation", "paired")])
        tab(file, "Softverski brojači, 50.000 zraka",
            ["Mod", "BVH4 čvorovi", "Paketi troug.", "Parovi 4 zr.", "Pozivi slabljenja"], [
                [mode, counters["node_visits"], counters["triangle_packets4"],
                 counters["triangle_tests4_rays"], counters["attenuation_calls"]]
                for mode, counters in peaks.items()])

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4), layout="constrained")
    for mode, label in zip(MODES, ("Serial", "SSE2 original", "SSE2 optimizovan")):
        axes[0].plot(RAYS, [final[n][mode] / 1e3 for n in RAYS], "o-", label=label)
        axes[1].plot(RAYS, [final[n]["serial"] / final[n][mode] for n in RAYS], "o-", label=label)
    for ax, name in zip(axes, ("Medijana trasiranja (s)", "Ubrzanje prema Serialu")):
        ax.set(xlabel="Broj zraka (hiljade)", ylabel=name, xscale="log", xticks=RAYS,
               xticklabels=[str(n // 1000) for n in RAYS])
        ax.grid(alpha=.25)
    axes[0].legend(frameon=False)
    fig.savefig(ROOT / "sse2.png", dpi=190)


if __name__ == "__main__":
    main()
