"""Fill the local SSE2 report and the SIMD-only v3 appendix from CSV results."""
import csv
from pathlib import Path
from shutil import copyfile
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def f(value, digits=2):
    return f"{value:.{digits}f}".replace(".", "{,}")


def time(path):
    return float(next(row for row in read(path) if row["phase"] == "trace")["median_ms"])


def main():
    for name in ("step-tests.log", "validation.log"):
        raw = (ROOT / name).read_bytes()
        encoding = "utf-16" if raw.startswith(b"\xff\xfe") else "utf-8"
        assert "EXIT=0" in raw.decode(encoding), name
    comparisons = read(ROOT / "comparisons.csv")
    final = {int(row["rays"]): row for row in comparisons if row["backend"] == "optimized"}
    old = {int(row["rays"]): row for row in comparisons if row["backend"] == "original"}
    million = final[1000000]
    mode = {r["mode"]: r for r in read(ROOT / "profile-counters.csv")}
    original_profile, packet = mode["original"], mode["packet"]
    packet_lanes = int(packet["active_lanes"]) / int(packet["packets"])
    packed_percent = 100 * int(packet["full_packets"]) / int(packet["packets"])
    profile_ms = int(original_profile["total_ns"])
    geo_share = 100 * int(original_profile["geometry_ns"]) / profile_ms
    exp_share = 100 * int(original_profile["attenuation_ns"]) / profile_ms
    receive_share = 100 * int(original_profile["receiver_ns"]) / profile_ms
    states = {m: median(float(r["ms"]) for p in (ROOT / "paired").glob(f"{m}-*.csv.samples.csv")
                        for r in read(p) if r["phase"] == "trace")
              for m in ("original", "optimized")}
    traces = {m: time(ROOT / "ablation" / f"{m}-room.csv")
              for m in ("original", "acoustic", "geometry", "optimized", "packet")}
    audit = read(ROOT / "isa-audit.csv")
    assert all(int(row["post_sse2_count"]) == 0 for row in audit if "AVX2" not in row["object"])
    symbols = read(ROOT / "assembly-counts.csv")
    worker = next(row for row in symbols if row["symbol"].startswith(
        "void acoustics::TraceRayRangeSse2Impl<true, true, true>"))
    packed, scalar = int(worker["packed"]), int(worker["scalar_fp"])
    equal = all(row["equal"] == "True" for row in read(ROOT / "parity.csv"))
    numbers = "Jednonitni brojači i kontrolne sume su identični." if equal else (
        "Jednonitni fizički brojači su identični, a zbir energije je unutar relativne "
        "tolerancije $10^{-7}$ pri poređenju originalnog i završnog SSE2-a.")

    report = rf"""
Originalni SSE2 pri milion zraka na ovom procesoru ima
${f(float(old[1000000]["speed_vs_serial"]))}\times$ prema Serialu.
Završni SSE2 postiže ${f(float(million["speed_vs_serial"]))}\times$ prema
Serialu i ${f(float(million["speed_vs_original_sse2"]))}\times$ prema
originalnom SSE2. Medijana SSE2 vremena smanjena je za
{f(float(million["reduction_vs_original_percent"]))}\%.
Smanjenje medijane prema originalnom SSE2 kroz pet veličina iznosi
od {f(min(float(row["reduction_vs_original_percent"]) for row in final.values()))}\%
do {f(max(float(row["reduction_vs_original_percent"]) for row in final.values()))}\%.
U dodatnom ABBA poređenju sa 100.000 zraka, zajedničke medijane dva
bloka po varijanti su {f(states["original"])} ms za original i
{f(states["optimized"])} ms za optimizovani SSE2. {numbers}

\paragraph{{Doprinos pojedinačnih izmjena.}}
U ablacijskoj seriji medijana originalnog SSE2 je {f(traces["original"])} ms,
akustičke pripreme {f(traces["acoustic"])} ms, kraćeg izlaza geometrije
{f(traces["geometry"])} ms, kombinacije bez pakovanja zraka
{f(traces["optimized"])} ms i punog direktnog paketa
{f(traces["packet"])} ms. Razlike iz pojedinačnih serija ne mogu se
sabirati zbog interakcije optimizacija i rasipanja vremena.
Završna varijanta koristi direktni paket samo na maloj geometriji.
Na 768 trouglova kombinacija bez paketa u ablacijskoj seriji ima
{f(time(ROOT / "ablation/optimized-medium.csv"))} ms prema
{f(time(ROOT / "ablation/original-medium.csv"))} ms za originalni BVH4
radnik. Na takvoj geometriji zadržan je originalni radnik.

\paragraph{{Popunjenost i preostali trošak.}}
U instrumentiranom originalu geometrija iznosi {f(geo_share)}\%
vremena radnika, slabljenje {f(exp_share)}\%, a prijemnik
{f(receive_share)}\%. Vremenski brojači imaju mjerni trošak.
Funkcija \texttt{{Exp4}} je umetnuta u tijelo
\texttt{{AttenuateSse2}}; sam poziv slabljenja postoji u originalnom radniku.
Kraći geometrijski izlaz smanjuje broj skalarnih operacija u
specijalizaciji BVH4. Pristupi steku i odvojeni pozivi postoje i dalje;
brojevi u \texttt{{assembly-counts.csv}} su statički i ne predstavljaju
broj promašaja predmemorije niti preljeva registara. U glavnom simbolu
paketnog radnika je {packed} packed i {scalar} skalarnih FP mnemonika na
XMM operandima. Skalarni čine {f(100 * scalar / (packed + scalar))}\%
ovog statičkog podskupa instrukcija. Od
{int(packet["packets"])} akustičkih koraka u paketnom testu
{f(packed_percent)}\% ima četiri aktivne trake, a prosjek je
{f(packet_lanes)}. Preostali prijemnik, RNG i prijelazi AoS--SoA
ograničavaju prednost. Širi paketni obilazak većih scena nije opravdan
samo na osnovu rezultata u prostoriji s 12 trouglova.

\paragraph{{Provjera.}}
Projektni objekti na SSE2 putanji nemaju AVX, AVX2 ni FMA.
Izolovani AVX2 objekt ima {audit[-1]["fma_count"]} FMA mnemonika i služi
za provjeru detekcije. \texttt{{AcousticsStepTests}} i
\texttt{{AcousticsValidationTests --backend all}} prolaze.
""".replace(r"\$", "$").lstrip()
    (ROOT / "nalazi.tex").write_text(report, encoding="utf-8", newline="\n")

    appendix = ROOT.parent / "simd_optimization_v3/simd_report"
    copyfile(ROOT / "sse2.png", appendix / "sse2-dopuna.png")
    introduction = r"""\section{Optimizacija SSE2 geometrije i akustike}
Slika~\ref{fig:sse2-trace} prikazuje lokalnu seriju od pet veličina.
Tabela~\ref{tab:sse-rates} prikazuje propusnost, tabela~\ref{tab:sse-stats}
rasipanje, tabela~\ref{tab:sse-ablation} pojedinačne izmjene, a
tabela~\ref{tab:sse-profile} softverske brojače.
Prag od 12 trouglova ograničava SSE2 na potvrđenu malu scenu:
svaka traka ispituje sve trouglove, a akustički dio obrađuje zraku
po zraku. Prag od 24 je izmjeren za AVX2 na dvije male topologije
i ne prenosi se na SSE2 bez zasebnog mjerenja međupragova.

"""
    profile_text = rf"""Slika~\ref{{fig:sse2-profile}} poredi instrumentirano vrijeme originalnog
SSE2 radnika i paketa. Geometrijski korak pada sa
{f(int(original_profile["geometry_ns"])/1e6)} na
{f(int(packet["geometry_ns"])/1e6)} ms, uz pad broja ulazaka u geometrijski
mjereni dio sa {original_profile["geometry_calls"]} na {packet["geometry_calls"]}.
Zbog promjene broja mjerenih poziva, ta vremena opisuju profil s
instrumentalizacijom. Kod paketa mjerač energije obuhvata i množenje
refleksije. Oko {f(geo_share, 0)}\% instrumentiranog vremena originalnog SSE2
pripada geometriji. Ako se mijenja samo taj dio, Amdahlova granica prema
originalnom SSE2 je približno ${f(1/(1-geo_share/100))}\times$ u tom uzorku.
AVX2 može ubrzati i veći dio akustike jer održava osam zraka u istom
akustičkom proračunu. Tabela~\ref{{tab:simd-matched}} pokazuje razliku
na istim ulazima u završnoj seriji.

\begin{{figure}}[htbp]
\centering\includegraphics[width=0.82\linewidth]{{sse2-profil.png}}
\caption{{Softverski profil SSE2 prije i poslije pakovanja, 50.000 zraka.}}\label{{fig:sse2-profile}}
\end{{figure}}

""".replace(r"\$", "$")
    tail = r"""\begin{figure}[htbp]
\centering\includegraphics[width=\linewidth]{sse2-dopuna.png}
\caption{Zasebna SSE2 serija na istom lokalnom procesoru, bez OpenMP-a.}\label{fig:sse2-trace}
\end{figure}

Samostalni tehnički izvještaj, sve tabele i sirova mjerenja su u
\texttt{sse2\_optimization} unutar rezultata projekta.
"""
    (appendix / "sse2-dopuna.tex").write_text(introduction + report + "\n" + profile_text + tail,
                                             encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
