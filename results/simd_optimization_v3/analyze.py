"""Summarize raw samples and regenerate the two disjoint LaTeX data sets."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
RAYS = (50000, 100000, 250000, 500000, 1000000)
MODES = {"serial": "Serial", "sse2": "SSE2", "original": "AVX2 BVH4",
         "prior": "AVX2 v2", "final": "AVX2 v3"}
SCHEDULES = ("static", "dynamic", "guided")
THREADS = (1, 2, 4, 8)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_summary():
    all_samples = {}
    with (ROOT / "summary.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["study", "case", "variant", "threads", "rays", "phase", "repeats",
                         "mean_ms", "median_ms", "sample_stdev_ms", "min_ms", "max_ms", "rays_per_sec"])
        for path in sorted(ROOT.glob("*/*.samples.csv")):
            case = path.name.removesuffix(".csv.samples.csv")
            samples = defaultdict(dict)
            for row in read(path):
                samples[row["phase"]][int(row["repeat"])] = float(row["ms"])
            if "trace" not in samples:
                continue
            trace = samples["trace"]
            if len(samples) == 5 and all(set(v) == set(trace) for v in samples.values()):
                samples["total"] = {i: sum(v[i] for v in samples.values()) for i in trace}
            meta = next(row for row in read(path) if row["phase"] == "trace")
            rays = int(meta["rays"])
            for phase, values in samples.items():
                vals = list(values.values())
                all_samples[path.parent.name, case, phase] = median(vals)
                writer.writerow([path.parent.name, case, meta["variant"], meta["threads"], rays,
                                 phase, len(vals), mean(vals), median(vals), stdev(vals) if len(vals) > 1 else "",
                                 min(vals), max(vals), rays * 1000 / mean(vals) if phase in ("trace", "total") else ""])
    return all_samples


def fmt(val, digits=2):
    return f"{val:.{digits}f}".replace(".", "{,}")


def table(out, caption, columns, rows):
    out.write("\\begin{longtable}{@{}l" + "r" * (len(columns) - 1) + "@{}}\n")
    out.write(f"\\caption{{{caption}}}\\\\\n\\toprule\n")
    out.write(" & ".join(columns) + r" \\" + "\n\\midrule\n\\endfirsthead\n")
    out.write("\\toprule\n" + " & ".join(columns) + r" \\" + "\n\\midrule\n\\endhead\n")
    for row in rows:
        out.write(" & ".join(map(str, row)) + r" \\" + "\n")
    out.write("\\bottomrule\n\\end{longtable}\n")


def simd_results(data, dest):
    get = lambda case, phase="trace": data["simd", case, phase]
    outpath = ROOT / "simd-comparisons.csv"
    rows = []
    with outpath.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["rays", "backend", "trace_median_ms", "rays_per_sec_median",
                         "speed_vs_serial", "reduction_percent", "speed_vs_bvh4", "speed_vs_v2"])
        for rays in RAYS:
            base = get(f"{rays}-serial")
            for mode, label in MODES.items():
                time = get(f"{rays}-{mode}")
                metrics = (base / time, 100 * (1 - time / base),
                           get(f"{rays}-original") / time, get(f"{rays}-prior") / time)
                writer.writerow([rays, mode, time, rays * 1000 / time, *metrics])
                rows.append([f"{rays} {label}", fmt(time), fmt(rays * 1000 / time, 0),
                             *(fmt(x) for x in metrics)])
    with (dest / "tables.tex").open("w", encoding="utf-8") as tex:
        table(tex, "Jednonitno trasiranje po broju zraka i backendu",
              ["Zrake i backend", "ms", "zraka/s", "$S_S$", r"$\Delta t$ (\%)", "$S_{BVH4}$", "$S_{v2}$"], rows)
        stats = {(row["case"], row["phase"]): row for row in read(ROOT / "summary.csv")
                 if row["study"] == "simd"}
        rows = []
        for rays in RAYS:
            for mode, label in MODES.items():
                row = stats[f"{rays}-{mode}", "trace"]
                rows.append([f"{rays} {label}", row["repeats"], fmt(float(row["mean_ms"])),
                             fmt(float(row["sample_stdev_ms"])), fmt(float(row["min_ms"])),
                             fmt(float(row["max_ms"]))])
        table(tex, "Rasipanje mjerenja jednonitnog trasiranja, vremena u ms",
              ["Zrake i backend", "$n$", "Prosjek", "St. dev.", "Minimum", "Maksimum"], rows)
        rows = []
        for scene, label in (("medium", "768 trouglova"), ("neon", "Neon City")):
            for mode, mode_label in MODES.items():
                trace, total = get(f"{scene}-{mode}"), get(f"{scene}-{mode}", "total")
                rows.append([f"{label}, {mode_label}", fmt(trace), fmt(total), fmt(get(f"{scene}-serial") / trace)])
        table(tex, "Scene sa 50.000 zraka, ukljuÄŤujuÄ‡i raÄŤunanje zvuka",
              ["Scena i backend", "trace ms", "zbir ms", "$S_{S,trace}$"], rows)
        geometry = {case: value for (study, case, phase), value in data.items()
                    if study == "geometry" and phase == "trace"}
        modes = ("bvh4", "lean", "direct", "packet", "hybrid", "fast-packet", "fast-hybrid")
        cases = [str(12 << i) for i in range(8)] + ["panels24", "panels48", "neon"]
        rows = [[case, *(fmt(geometry[f"{case}-{m}"]) if f"{case}-{m}" in geometry else "--" for m in modes)]
                for case in cases]
        table(tex, "Geometrijske alternative, medijana u ms",
              ["Scena", "BVH4", "Lean", "Direktni", "Paket", "Hibrid", "Brzi P.", "Brzi H."], rows)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    for mode, label in MODES.items():
        values = [get(f"{rays}-{mode}") for rays in RAYS]
        axes[0].plot(RAYS, [t / 1000 for t in values], "o-", label=label)
        axes[1].plot(RAYS, [get(f"{n}-serial") / t for n, t in zip(RAYS, values)], "o-", label=label)
    for ax, name in zip(axes, ("Medijana trasiranja (s)", "Ubrzanje prema Serialu")):
        ax.set(xlabel="Broj zraka (hiljade)", ylabel=name, xscale="log", xticks=RAYS,
               xticklabels=[str(n // 1000) for n in RAYS])
        ax.grid(alpha=.24)
    axes[0].legend(frameon=False)
    fig.savefig(dest / "simd.png", dpi=190)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.3), layout="constrained")
    for mode, label in MODES.items():
        values = [get(f"{rays}-{mode}") for rays in RAYS]
        axes[0].plot(RAYS, [n / t for n, t in zip(RAYS, values)], "o-", label=label)
        axes[1].plot(RAYS, [100 * (1 - t / get(f"{n}-serial")) for n, t in zip(RAYS, values)],
                     "o-", label=label)
    for ax, name in zip(axes, ("Propusnost (hiljada zraka/s)", "Smanjenje vremena (%)")):
        ax.set(xlabel="Broj zraka (hiljade)", ylabel=name, xscale="log", xticks=RAYS,
               xticklabels=[str(n // 1000) for n in RAYS])
        ax.grid(alpha=.24)
    axes[1].legend(frameon=False)
    fig.savefig(dest / "throughput.png", dpi=190)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.8, 4.4), layout="constrained")
    counts = [12 << i for i in range(8)]
    for mode, label in zip(modes[:5], ("BVH4", "Manji izlaz BVH4", "Direktni", "Paketni BVH", "Hibrid")):
        ax.plot(counts, [geometry.get(f"{n}-{mode}", float("nan")) for n in counts], "o-", label=label)
    ax.set(xlabel="Broj trouglova", ylabel="Medijana trasiranja (ms)", xscale="log", yscale="log",
           xticks=counts, xticklabels=[str(x) for x in counts])
    ax.grid(alpha=.24)
    ax.legend(frameon=False)
    fig.savefig(dest / "geometry.png", dpi=190)
    plt.close(fig)


def rng_results(dest):
    rows = []
    source = ROOT / "rng"
    for file in sorted(source.glob("*.csv")):
        if file.name.endswith(".samples.csv"):
            continue
        trace = next(row for row in read(file) if row["phase"] == "trace")
        rows.append([file.stem, trace["rays"], trace["seed"], trace["segments"], trace["ear_hits"],
                     float(trace["checksum"])])
    groups = defaultdict(dict)
    for case, rays, seed, segments, hits, energy in rows:
        if not case.startswith("direct-"):
            mode = case.rsplit("-", 1)[1]
            groups[int(rays), int(seed)][mode] = energy
    with (ROOT / "rng-comparisons.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "rays", "seed", "segments", "ear_hits", "energy"])
        writer.writerows(rows)
    with (dest / "rng.tex").open("w", encoding="utf-8") as file:
        table(file, "Energija po seedu i veliÄŤini. Crtica oznaÄŤava kombinaciju van protokola.",
              ["Zrake i seed", "Serial", "RNG", "Emisija", "Oboje", "SSE2", "AVX2"],
              [[f"{rays}, {seed}", *(fmt(group[mode], 7) if mode in group else "--"
                                  for mode in ("serial", "matched", "emission", "both", "sse2", "avx2"))]
               for (rays, seed), group in sorted(groups.items())])
        table(file, "Dijagnostika bez refleksija, 1.000.000 zraka",
              ["Varijanta", "Segmenti", "Pogoci uha", "Energija"],
              [[label.removeprefix("direct-"), segments, hits, fmt(energy, 7)]
               for label, _, _, segments, hits, energy in rows if label.startswith("direct-")])
    fig, ax = plt.subplots(figsize=(7, 4.1), layout="constrained")
    seeds = sorted(seed for rays, seed in groups if rays == 100000)
    for mode, label in (("avx2", "AVX2"), ("sse2", "SSE2"), ("matched", "Serial s RNG-om SIMD-a")):
        ax.plot(seeds, [100 * (groups[100000, seed][mode] / groups[100000, seed]["serial"] - 1)
                        for seed in seeds], "o-", label=label)
    ax.axhline(5, color="grey", ls=":")
    ax.axhline(-5, color="grey", ls=":")
    ax.set(xlabel="Seed", ylabel="Razlika energije prema Serialu (%)", xticks=seeds)
    ax.grid(alpha=.2)
    ax.legend(frameon=False)
    fig.savefig(dest / "rng.png", dpi=190)
    plt.close(fig)


def omp_results(data, dest):
    get = lambda case, phase="trace": data["openmp", case, phase]
    with (ROOT / "openmp-comparisons.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["backend", "schedule", "threads", "trace_median_ms", "speed_vs_omp_1", "efficiency",
                         "speed_vs_native_same_backend", "speed_vs_native_serial"])
        rows = []
        for schedule in SCHEDULES:
            for n in THREADS:
                for mode, label in (("serial", "Scalar"), ("avx2", "AVX2 v3")):
                    time = get(f"{mode}-{schedule}-{n}")
                    omp = get(f"{mode}-{schedule}-1") / time
                    relative = data["simd", f"50000-{'serial' if mode == 'serial' else 'final'}", "trace"] / time
                    mixed = data["simd", "50000-serial", "trace"] / time
                    writer.writerow([mode, schedule, n, time, omp, omp / n, relative, mixed])
                    rows.append([f"{schedule}, {n}, {label}", fmt(time), fmt(omp),
                                 fmt(100 * omp / n), fmt(relative), fmt(mixed)])
    with (dest / "tables.tex").open("w", encoding="utf-8") as file:
        table(file, "OpenMP matrica za 50.000 zraka, samo trasiranje",
              ["Raspored, niti, backend", "ms", "$S_1$", "$E$ (\\%)", "$S_{native}$", "$S_S$"], rows)
        rows = []
        for phase in ("trace", "total"):
            serial, vector = get("native-serial", phase), get("native-avx2", phase)
            for label, case in (("Serial", "native-serial"), ("AVX2", "native-avx2"),
                                ("Scalar guided 8", "guided8-serial"), ("AVX2 guided 8", "guided8-avx2")):
                time = get(case, phase)
                rows.append([f"{label}, {phase}", fmt(time), fmt(serial / time),
                             fmt((vector if "avx2" in case else serial) / time)])
        table(file, "250.000 zraka, odvojeno trasiranje i zbir raÄŤunskih faza",
              ["Varijanta i faza", "ms", "$S_S$", "$S_{native}$"], rows)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 4), sharey=True, layout="constrained")
    for ax, schedule in zip(axes, SCHEDULES):
        for mode, name in (("serial", "Scalar + OpenMP"), ("avx2", "AVX2 v3 + OpenMP")):
            ax.plot(THREADS, [get(f"{mode}-{schedule}-{n}") for n in THREADS], "o-", label=name)
        ax.set(title=schedule, xlabel="Broj niti", xticks=THREADS)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Medijana trasiranja (ms)")
    axes[2].legend(frameon=False)
    fig.savefig(dest / "scaling.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    data = write_summary()
    simd, omp = ROOT / "simd_report", ROOT / "openmp_report"
    simd.mkdir(exist_ok=True)
    omp.mkdir(exist_ok=True)
    simd_results(data, simd)
    rng_results(simd)
    omp_results(data, omp)
