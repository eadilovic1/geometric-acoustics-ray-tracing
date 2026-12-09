"""Generate same-series SSE2/OpenMP tables and the final Overleaf packages."""
from collections import defaultdict
import csv
import io
from pathlib import Path
import re
from shutil import copyfile
from statistics import mean, median, stdev
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze import fmt, read, tab

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / "simd_optimization_v3"
SIMD = V3 / "simd_report"
OMP = V3 / "openmp_report"
MODES = ("serial", "sse2-original", "sse2", "avx2-original", "avx2-v2", "avx2",
         "serial-guided8", "sse2-guided8", "avx2-guided8")
NAMES = {
    "serial": "Serial", "sse2-original": "SSE2 original", "sse2": "SSE2 konačni",
    "avx2-original": "AVX2 BVH4", "avx2-v2": "AVX2 v2", "avx2": "AVX2 v3",
    "serial-guided8": "Scalar + OpenMP", "sse2-guided8": "SSE2 + OpenMP",
    "avx2-guided8": "AVX2 + OpenMP",
}
SIZES = (50000, 100000, 250000, 500000, 1000000)
SCHEDULES = ("static", "dynamic", "guided")
THREADS = (1, 2, 4, 8)


def sample_stats():
    result = {}
    with (ROOT / "hybrid-summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("study", "case", "phase", "rays", "threads", "samples", "mean_ms",
                         "median_ms", "sample_stddev_ms", "min_ms", "max_ms", "rays_per_sec_median"))
        for study in ("matched250", "openmp50"):
            for path in sorted((ROOT / study).glob("*.csv.samples.csv")):
                name = path.name.removesuffix(".csv.samples.csv")
                timings = defaultdict(dict)
                rows = read(path)
                for row in rows:
                    timings[row["phase"]][int(row["repeat"])] = float(row["ms"])
                if len(timings) == 5:
                    repeats = timings["trace"].keys()
                    assert all(group.keys() == repeats for group in timings.values())
                    timings["total"] = {i: sum(group[i] for group in timings.values()) for i in repeats}
                for phase, group in timings.items():
                    values = list(group.values())
                    result[study, name, phase] = median(values)
                    writer.writerow((study, name, phase, rows[0]["rays"], rows[0]["threads"], len(values),
                                     mean(values), median(values), stdev(values), min(values), max(values),
                                     1000 * int(rows[0]["rays"]) / median(values)))
    return result


def add_table(caption, label, headings, rows):
    buffer = io.StringIO()
    tab(buffer, caption, headings, rows)
    return re.sub(r"(\\caption\{[^}]+\})", lambda m: m[1] + rf"\label{{{label}}}", buffer.getvalue(), count=1)


def build_comparisons(data):
    sse = {int(r["rays"]): float(r["trace_median_ms"]) for r in read(ROOT / "comparisons.csv")
           if r["backend"] == "optimized"}
    old_sse = {int(r["rays"]): float(r["trace_median_ms"]) for r in read(ROOT / "comparisons.csv")
               if r["backend"] == "original"}
    avx = {(int(r["rays"]), r["backend"]): float(r["trace_median_ms"])
           for r in read(V3 / "simd-comparisons.csv")}
    sse_serial = {int(r["rays"]): float(r["trace_median_ms"]) for r in read(ROOT / "comparisons.csv")
                  if r["backend"] == "serial"}

    phase_names = ("geometry", "bvh_build", "trace", "rir", "convolve", "total")
    phase_rows = [[NAMES[key], *(fmt(data["matched250", key, p], 3) for p in phase_names)]
                  for key in MODES[:6]]
    (SIMD / "comparison-final.tex").write_text(
        add_table("Medijane u ms po lokalnoj seriji. Svaki Serial je kontrola za svoju seriju.",
                  "tab:cohorts", ["Zrake", "Serial S.", "SSE2 orig.", "SSE2 kraj",
                                  "Serial A.", "BVH4 A.", "AVX2 v2", "AVX2 v3"],
                  [[n, *(fmt(t) for t in (sse_serial[n], old_sse[n], sse[n], avx[n, "serial"],
                                         avx[n, "original"], avx[n, "prior"], avx[n, "final"]))]
                   for n in SIZES]) + "\n" +
        add_table("Zajednička završna serija na 250.000 zraka, samo jednonitni backendovi.",
                  "tab:simd-matched", ["Varijanta", "Trace (ms)", "Zbir (ms)", "$S_{trace}$", "$S_{zbir}$"],
                  [[NAMES[key], fmt(data["matched250", key, "trace"]),
                    fmt(data["matched250", key, "total"]),
                    fmt(data["matched250", "serial", "trace"] / data["matched250", key, "trace"]),
                    fmt(data["matched250", "serial", "total"] / data["matched250", key, "total"])]
                   for key in MODES[:6]]) + "\n" +
        add_table("Medijane pojedinačnih faza u zajedničkoj seriji, u ms.",
                  "tab:simd-phases", ["Varijanta", "Geom.", "BVH", "Trace", "RIR", "Konv.", "Zbir"], phase_rows),
        encoding="utf-8")
    sse_appendix = (ROOT / "tabele.tex").read_text(encoding="utf-8")
    labels = iter(("tab:sse-rates", "tab:sse-stats", "tab:sse-ablation", "tab:sse-profile"))
    sse_appendix = re.sub(r"(\\caption\{[^}]+\})", lambda m: m[1] + rf"\label{{{next(labels)}}}", sse_appendix)
    (SIMD / "sse2-tabele.tex").write_text(sse_appendix, encoding="utf-8")

    profile = {row["mode"]: row for row in read(ROOT / "profile-counters.csv")}
    modes = ("original", "packet")
    fig, ax = plt.subplots(figsize=(7.3, 3.8), layout="constrained")
    bottoms = [0., 0.]
    for key, label, color in (("geometry_ns", "Geometrija", "#246b8e"),
                              ("attenuation_ns", "Slabljenje / energija", "#c68536"),
                              ("receiver_ns", "Prijemnik", "#568962"),
                              ("rest", "Ostalo i mjerenje", "#bfc8ce")):
        if key == "rest":
            values = [int(profile[mode]["total_ns"]) / 1e6 - bottom
                      for mode, bottom in zip(modes, bottoms)]
        else:
            values = [int(profile[mode][key]) / 1e6 for mode in modes]
        ax.bar(("SSE2 original", "SSE2 paket"), values, bottom=bottoms, color=color, label=label)
        bottoms = [a + b for a, b in zip(bottoms, values)]
    ax.set_ylabel("Instrumentirano vrijeme (ms)")
    ax.legend(frameon=False)
    fig.savefig(SIMD / "sse2-profil.png", dpi=185)
    plt.close(fig)


def build_hybrid(data):
    matrix = []
    for schedule in SCHEDULES:
        for threads in THREADS:
            t = data["openmp50", f"sse2-{schedule}-{threads}", "trace"]
            one = data["openmp50", f"sse2-{schedule}-1", "trace"]
            sse = data["openmp50", "native-sse2", "trace"]
            serial = data["openmp50", "native-serial", "trace"]
            matrix.append((schedule, threads, t, one / t, 100 * one / (threads * t), sse / t, serial / t))
    with (ROOT / "sse2-openmp-comparisons.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("schedule", "threads", "median_ms", "speed_vs_openmp_1",
                         "efficiency_percent", "speed_vs_native_sse2", "speed_vs_serial"))
        writer.writerows(matrix)

    matched = []
    with (ROOT / "final-comparison-250000.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("series", "case", "threads", "schedule", "trace_ms", "total_ms",
                         "trace_vs_serial", "total_vs_serial"))
        for key in MODES:
            trace, total = (data["matched250", key, phase] for phase in ("trace", "total"))
            config = "guided, 8" if key.endswith("guided8") else "Jedna nit"
            s_trace = data["matched250", "serial", "trace"] / trace
            s_total = data["matched250", "serial", "total"] / total
            writer.writerow(("matched250", key, 8 if key.endswith("guided8") else 1,
                             "guided" if key.endswith("guided8") else "off", trace, total, s_trace, s_total))
            matched.append([NAMES[key], config, fmt(trace), fmt(total), fmt(s_trace), fmt(s_total)])

    (OMP / "sse2-tabele.tex").write_text(
        add_table("SSE2 + OpenMP na 50.000 zraka, medijane trasiranja",
                  "tab:omp-sse2", ["Raspored i niti", "ms", "$S_1$", "$E$ (\\%)", "$S_{native}$", "$S_S$"],
                  [[f"{schedule}, {n}", *(fmt(x) for x in rest)] for schedule, n, *rest in matrix]) + "\n" +
        add_table("Zajednička završna serija na 250.000 zraka",
                  "tab:omp-matched", ["Varijanta", "Konfiguracija", "Trace ms", "Zbir ms", "$S_{trace}$", "$S_{zbir}$"],
                  matched) + "\n" +
        add_table("Medijane pojedinačnih faza u zajedničkoj seriji, u ms.",
                  "tab:omp-phases", ["Varijanta", "Geom.", "BVH", "Trace", "RIR", "Konv.", "Zbir"],
                  [[NAMES[key], *(fmt(data["matched250", key, phase], 3)
                                  for phase in ("geometry", "bvh_build", "trace", "rir", "convolve", "total"))]
                   for key in MODES]),
        encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(9.7, 4), layout="constrained")
    for schedule in SCHEDULES:
        entries = [row for row in matrix if row[0] == schedule]
        axes[0].plot(THREADS, [row[2] for row in entries], "o-", label=schedule)
        axes[1].plot(THREADS, [row[4] for row in entries], "o-", label=schedule)
    for ax, name in zip(axes, ("Medijana trasiranja (ms)", "Paralelna efikasnost (%)")):
        ax.set(xticks=THREADS, xlabel="Broj niti", ylabel=name)
        ax.grid(alpha=.22)
    axes[0].legend(frameon=False)
    fig.savefig(OMP / "sse2-scaling.png", dpi=185)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 5.5), layout="constrained")
    ax.barh([NAMES[key] for key in MODES], [data["matched250", key, "total"] / 1000 for key in MODES],
            color="#b9cddc", label="Zbir faza")
    ax.barh([NAMES[key] for key in MODES], [data["matched250", key, "trace"] / 1000 for key in MODES],
            color="#26617e", label="Trasiranje")
    ax.invert_yaxis()
    ax.set(xlabel="Medijana vremena (s)")
    ax.legend(frameon=False)
    fig.savefig(OMP / "matched250.png", dpi=185)
    plt.close(fig)

    best = min(matrix, key=lambda row: row[2])
    serial, sse, parallel = [data["matched250", m, "trace"] for m in ("serial", "sse2", "sse2-guided8")]
    ts, tv, tp = [data["matched250", m, "total"] for m in ("serial", "sse2", "sse2-guided8")]
    scalar_p = data["matched250", "serial-guided8", "trace"]
    avx = data["matched250", "avx2", "trace"]
    avx_p = data["matched250", "avx2-guided8", "trace"]
    scalar_total = data["matched250", "serial-guided8", "total"]
    avx_total = data["matched250", "avx2-guided8", "total"]
    (OMP / "sse2-nalazi.tex").write_text(rf"""Na slici~\ref{{fig:sse2-scaling}} i u tabeli~\ref{{tab:omp-sse2}}
prikazana je potpuna matrica SSE2-a za 50.000 zraka. Najkraća medijana je
{fmt(best[2])} ms, uz {best[1]} niti i raspored {best[0]}. Efikasnost prema
jednoj OpenMP niti istog rasporeda iznosi {fmt(best[4])}\%.
Za paket od četiri zrake dodatna cijena raspoređivanja i djelimičnih
paketa može premašiti korist od više logičkih niti na manjem ulazu.

U zajedničkoj seriji (tabela~\ref{{tab:omp-matched}}, slika~\ref{{fig:omp-matched}}),
na 250.000 zraka Serial daje {fmt(serial)} ms, konačni jednonitni SSE2
{fmt(sse)} ms, a isti SSE2 s osam guided niti {fmt(parallel)} ms.
Samo SSE2 vektorizacija daje ${fmt(serial/sse)}\times$,
OpenMP nakon vektorizacije ${fmt(sse/parallel)}\times$,
a kombinacija ${fmt(serial/parallel)}\times$ prema Serialu.
Za zbir faza odgovarajući omjeri iznose
${fmt(ts/tv)}\times$, ${fmt(tv/tp)}\times$ i ${fmt(ts/tp)}\times$.
Isti kontrolni Serial daje omjer ${fmt(serial/scalar_p)}\times$
za Scalar + OpenMP. Kod AVX2 omjeri trasiranja su
${fmt(serial/avx)}\times$ samo SIMD, ${fmt(avx/avx_p)}\times$
dodatno OpenMP i ${fmt(serial/avx_p)}\times$ kombinovano.
Zbir faza Scalar + OpenMP ubrzan je ${fmt(ts/scalar_total)}\times$,
a AVX2 + OpenMP ${fmt(ts/avx_total)}\times$ prema Serialu.
Prethodna AVX2 serija od 250.000 zraka dala je 13,87 puta; to je
zasebno mjerenje istog algoritma s drugim vremenima kontrola.
Tabela~\ref{{tab:omp-phases}} daje medijane pojedinačnih faza.
Opterećenje RIR-a, konvolucije i pripreme geometrije ograničava ubrzanje
zbira faza. Poređenje backendova u ovoj tabeli koristi istu seriju.

Razlike zadnjih bitova zbog redoslijeda redukcije evidentirane su u
pojedinačnim logovima. Brojači su provjereni prema izvornom SSE2
pri svakom rasporedu. Akustički i geometrijski testovi prolaze uz
postojeće tolerancije.
""".replace(r"\$", "$"), encoding="utf-8")



def defense(data):
    def med(case, phase="trace"):
        return data["matched250", case, phase]

    s, sse, avx = [med(key) for key in ("serial", "sse2", "avx2")]
    spe, avp = [med(key) for key in ("sse2-guided8", "avx2-guided8")]
    original = next(row for row in read(ROOT / "comparisons.csv")
                    if row["rays"] == "1000000" and row["backend"] == "original")
    updated = next(row for row in read(ROOT / "comparisons.csv")
                   if row["rays"] == "1000000" and row["backend"] == "optimized")
    d = lambda value: f"{value:.2f}".replace(".", ",")
    text = f"""# Priprema za odbranu

## Kako ukratko objasniti projekat

Traser prati zrake od izvora do površina i prijemnika. Pri refleksijama se
mijenjaju smjer i energija po sedam frekvencijskih opsega. Raniji SIMD je
ubrzavao pojedine račune, ali je svaka zraka i dalje zasebno obilazila BVH4.
Odabir čvora, upravljanje stekom, prijemnik i velik dio akustike zato su
ostajali skalarni.

**SSE2.** U malim scenama po četiri zrake računaju presjek s jednim trouglom.
Koeficijenti materijala pripremaju se unaprijed, a slabljenje i refleksija
uzastopno množe energiju u SIMD registrima. Prijemnik i refleksije još se
dijelom računaju po zraci. Pri milion zraka medijana je smanjena s
{d(float(original["trace_median_ms"]) / 1000)} s na {d(float(updated["trace_median_ms"]) / 1000)} s.

**AVX2.** Direktni kernel koristi osam zraka prema jednom trouglu. Prag je 24
trougla jer je ta granica potkrijepljena mjerenjem podijeljenih zidova i
pregrada. SSE2 koristi potvrđenu izvedbu do 12 trouglova. U velikim scenama
BVH4 preskače većinu trouglova. Paketni obilazak tamo je gubio trake kada
su se zrake razilazile nakon refleksija.

**Ubrzanje.** Na 250.000 zraka u zajedničkoj završnoj seriji SSE2 daje
{d(s/sse)}×, a AVX2 {d(s/avx)}× samo vektorizacijom. Osam OpenMP niti uz guided
daje dodatnih {d(sse/spe)}× za SSE2 i {d(avx/avp)}× za AVX2. Kombinovani
omjeri prema Serialu su {d(s/spe)}× i {d(s/avp)}× za trasiranje, a
{d(med("serial", "total")/med("sse2-guided8", "total"))}× i
{d(med("serial", "total")/med("avx2-guided8", "total"))}× za zbir faza.
U ranijoj jednako konfiguriranoj AVX2 seriji izmjereno je 13,87× kombinovano.
Serije imaju vlastite kontrolne medijane.

## Moguća pitanja profesora

- **Zašto četiri i osam?** Broj počiva na širini registara. SSE2 koristi 128
  bita za četiri 32-bitne vrijednosti, AVX2 koristi 256 bita za osam.
- **Zašto je stari SSE2 slabo ubrzavao?** Četiri trake su često bile četiri
  trougla jedne zrake. Odabir čvora, horizontalna redukcija, materijali i
  prijemnik i dalje su trošili znatan dio vremena. Na lokalnom Intelu stari
  SSE2 je pri milion zraka dao oko 1,16×, dok raniji Ryzen rezultat pripada
  drugom računaru i konfiguraciji.
- **Zašto direktno testirati malu scenu?** Na 12 trouglova zajednički SIMD
  proračun je jeftiniji od zasebnih obilazaka. Na desetinama hiljada trouglova
  direktni proračun raste s brojem trouglova, dok BVH4 odbacuje velike dijelove.
- **Zašto smo odbacili neke ideje?** Paketni BVH za osam zraka usporio je na
  Neon City zbog razilaženja maski i dodatnog rada. Samostalno SSE2
  keširanje nije bilo dosljedno brže; kombinacija u direktnom paketu jeste.
- **Kako je provjerena ispravnost?** Upoređeni su brojači i energija na svih
  pet veličina, binovi echograma i nepotpuni paketi. Oba testna programa
  prolaze. Audit SSE2 projektnih objekata nije našao AVX, AVX2 ni FMA.
- **Kako ostaje ispravan rad više niti?** Svaka nit drži svoj paket, RNG
  vezan za indeks zrake i vlastiti echogram. Nakon rada sabiraju se brojači
  i lokalni rezultati. Nova SSE2 matrica provjerena je u svim rasporedima.
- **Zašto 10–15× nije rezultat samo SIMD-a?** Geometrija i akustika ne
  koriste sve trake jednako. Širina registra ne određuje ukupni rad:
  redoslijed čvorova, prijemnik i pojedinačne odluke ostaju djelimično skalarni.
  Po Amdahlovom zakonu dio koji ostaje skalaran ograničava ukupnu dobit.
- **Zašto zvuk nije 19 puta brže gotov?** Trasiranje je samo jedna faza.
  Priprema geometrije, RIR i konvolucija ostaju u ukupnom vremenu.
"""
    (V3 / "odbrana.md").write_text(text, encoding="utf-8", newline="\n")


def check_openmp():
    def trace(folder, case):
        return next(row for row in read(ROOT / folder / (case + ".csv")) if row["phase"] == "trace")

    fields = ("emitted", "segments", "surface_hits", "ear_hits")
    output = []
    for study, reference, cases in (
        ("openmp50", "native-sse2", [f"sse2-{sch}-{n}" for sch in SCHEDULES for n in THREADS]),
        ("matched250", "sse2", ["sse2-guided8"]),
    ):
        expected = trace(study, reference)
        for case in cases:
            got = trace(study, case)
            equal = all(got[field] == expected[field] for field in fields)
            delta = abs(float(got["checksum"]) - float(expected["checksum"]))
            assert equal and delta <= 1e-9, (case, equal, delta)
            output.append((study, case, equal, delta))
    with (ROOT / "openmp-parity.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("series", "case", "same_counts", "absolute_energy_difference"))
        writer.writerows(output)


def zip_projects():
    refs = re.compile(r"\\(input|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}")
    for folder, name in ((SIMD, "SIMD-Overleaf.zip"), (OMP, "OpenMP-Overleaf.zip")):
        pending = [folder / "izvjestaj.tex"]
        used = set()
        while pending:
            path = pending.pop()
            if path in used:
                continue
            assert path.is_file() and path.stat().st_size, path
            used.add(path)
            if path.suffix == ".tex":
                text = path.read_text(encoding="utf-8-sig")
                assert "\ufffd" not in text and text.count("{") == text.count("}"), path
                assert text.count(r"\begin{") == text.count(r"\end{"), path
                pending.extend(folder / ref for _, ref in refs.findall(text))
        with ZipFile(V3 / name, "w", ZIP_DEFLATED) as zip_file:
            for path in sorted(used):
                zip_file.write(path, path.relative_to(folder))
        with ZipFile(V3 / name) as zip_file:
            assert zip_file.testzip() is None
            assert "izvjestaj.tex" in zip_file.namelist()


if __name__ == "__main__":
    data = sample_stats()
    build_comparisons(data)
    check_openmp()
    build_hybrid(data)
    defense(data)
    zip_projects()
