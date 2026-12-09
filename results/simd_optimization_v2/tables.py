"""Generate comparison tables from summaries and per-phase benchmark CSVs."""

import csv
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def fmt(value, places=2):
    return f"{float(value):.{places}f}".replace(".", "{,}")


def latex_table(file, name, headers, rows):
    file.write("\\begin{table}[htbp]\n\\centering\\small\n")
    file.write(f"\\caption{{{name}}}\n")
    file.write("\\begin{tabular}{l" + "r" * (len(headers) - 1) + "}\n\\toprule\n")
    file.write(" & ".join(headers) + r" \\" + "\n\\midrule\n")
    for row in rows:
        file.write(" & ".join(map(str, row)) + r" \\" + "\n")
    file.write("\\bottomrule\n\\end{tabular}\n\\end{table}\n")


def main():
    with (HERE / "summary.csv").open(encoding="utf-8", newline="") as stream:
        data = {(row["case"].removesuffix(".csv.samples.csv"), row["variant"], int(row["rays"]),
                 row["phase"]): float(row["median_ms"]) for row in csv.DictReader(stream)}

    def get(case, variant, rays, phase="trace"):
        return data[case, variant, rays, phase]

    with (HERE / "tabele.tex").open("w", encoding="utf-8") as tex:
        ray_counts = (50_000, 100_000, 250_000, 500_000, 1_000_000)
        for phase, name in (("trace", "trasiranje"), ("total", "zbir računskih faza")):
            rows = []
            for rays in ray_counts:
                serial, sse2, avx2 = [get("baseline", mode, rays, phase)
                                      for mode in ("serial", "sse2", "avx2")]
                packet = get("final-small", "avx2", rays, phase)
                rows.append([str(rays), fmt(serial), fmt(sse2), fmt(avx2), fmt(packet), fmt(serial / packet)])
            latex_table(tex, f"Prostorija sa 12 trouglova, {name} (medijane u ms)",
                        ["Zrake", "Serial", "SSE2", "AVX2", "AVX2 paketi", "$S_{\\rm Serial}$"], rows)

        rows = []
        ref = get("reference", "avx2", 100_000)
        for case, title in (("reference", "AVX2 BVH4"), ("packet", "Direktni paketi"),
                            ("shared", "Zajednički materijal"), ("planes", "Ravnine kutije"),
                            ("planes-shared", "Ravnine i zajednički materijal")):
            trace = get(case, "avx2", 100_000)
            rows.append([title, fmt(trace), fmt(ref / trace)])
        latex_table(tex, "Izolovani eksperimenti od 100.000 zraka", ["Varijanta", "ms", "$S_{\\rm BVH4}$"], rows)

        rows = []
        for case, title in (("baseline", "Shoebox"), ("medium", "Podijeljeni zidovi"), ("neon", "Neon City")):
            for phase in ("trace", "total"):
                s, v2, v8 = [get(case, mode, 50_000, phase) for mode in ("serial", "sse2", "avx2")]
                rows.append([f"{title}, " + ("trace" if phase == "trace" else "zbir"),
                             fmt(s), fmt(v2), fmt(v8), fmt(s / v8)])
        latex_table(tex, "Uticaj kompleksnosti na istih 50.000 zraka", ["Scena i faza", "Serial (ms)",
                    "SSE2 (ms)", "AVX2 (ms)", "$S_{\\rm Serial}$"], rows)

        rows = []
        for schedule in ("static", "dynamic", "guided"):
            serial = get(f"omp-serial-{schedule}-1", "serial", 50_000)
            original = get(f"omp-avx2-original-{schedule}-1", "avx2", 50_000)
            packet = get(f"omp-avx2-packet-{schedule}-1", "avx2", 50_000)
            for threads in (1, 2, 4, 8):
                t1 = get(f"omp-serial-{schedule}-{threads}", "serial", 50_000)
                t2 = get(f"omp-avx2-original-{schedule}-{threads}", "avx2", 50_000)
                t3 = get(f"omp-avx2-packet-{schedule}-{threads}", "avx2", 50_000)
                rows.append([f"{schedule}, {threads}", fmt(t1), fmt(t2), fmt(t3),
                             fmt(serial / t1), fmt(original / t2), fmt(packet / t3),
                             fmt(100 * packet / t3 / threads, 1)])
        latex_table(tex, "OpenMP, 50.000 zraka. Ubrzanja koriste odgovarajuću OpenMP varijantu s jednom niti.",
                    ["Raspored, niti", "Scalar ms", "BVH4 ms", "Paketi ms",
                     "$S_{\\rm scalar}$", "$S_{\\rm BVH4}$", "$S_{\\rm paketi}$", "$E_{\\rm paketi}$ (\\%)"], rows)

        rows = []
        for phase in ("trace", "total"):
            serial = get("paired-final", "serial", 250_000, phase)
            controls = (("Serial", "paired-final", "serial"), ("SSE2", "paired-final", "sse2"),
                        ("AVX2 BVH4", "paired-original", "avx2"), ("AVX2 paketi", "paired-final", "avx2"),
                        ("Scalar + OpenMP", "paired-serial-guided-8", "serial"),
                        ("AVX2 BVH4 + OpenMP", "paired-avx2-original-guided-8", "avx2"),
                        ("AVX2 paketi + OpenMP", "paired-avx2-packet-guided-8", "avx2"),
                        ("AVX2 paketi + static 4", "paired-avx2-packet-static-4", "avx2"))
            for title, case, variant in controls:
                value = get(case, variant, 250_000, phase)
                rows.append([f"{title}, {phase}", fmt(value), fmt(serial / value)])
        latex_table(tex, "Završno poređenje na 250.000 zraka, 9 ponavljanja. OpenMP koristi guided i 8 niti osim reda static 4.",
                    ["Varijanta i faza", "Medijana (ms)", "$S_{\\rm Serial}$"], rows)

        rows = []
        for filename, suffix, time_column in (("exp_microbench.csv", "", "ns_per_element"),
                  ("exp_microbench_sse2.csv", " (SSE2 build)", "ns_per_element"),
                  ("geometry_microbench.csv", "", "ns_per_test")):
            with (HERE / filename).open(encoding="utf-8", newline="") as stream:
                kernel_samples = {}
                for row in csv.DictReader(stream):
                    kernel_samples.setdefault(row["kernel"].replace("_", r"\_"), []).append(float(row[time_column]))
            rows.extend((label + suffix, fmt(median(samples), 3)) for label, samples in kernel_samples.items())
        latex_table(tex, "Izolovani kerneli, medijana sedam ponavljanja", ["Kernel", "ns po korisnom elementu"], rows)


if __name__ == "__main__":
    main()
