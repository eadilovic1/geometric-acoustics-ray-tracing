"""Keep report cross-references and historical comparisons self-contained."""
import csv
import io
from pathlib import Path
import re
from analyze import fmt, read, tab

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / "simd_optimization_v3"
SIMD = V3 / "simd_report"
OMP = V3 / "openmp_report"


def label_captions(text, labels):
    labels = iter(labels)

    def add(match):
        label = next(labels, None)
        return match[0] if label is None else match[0] + rf"\label{{{label}}}"

    return re.sub(r"(\\caption\{[^}]+\})(?!\\label)", add, text)


def simd():
    path = SIMD / "izvjestaj.tex"
    s = path.read_text(encoding="utf-8-sig")
    if r"\section{Uvod i cilj}" not in s:
        s = s.replace(r"\section{Referenca i metodologija}", r"""\section{Uvod i cilj}
Traser geometrijske akustike prati refleksije i slabljenje u sedam
frekvencijskih opsega. Cilj je smanjiti trošak trasiranja jedne
niti uz iste fizičke postavke i validaciju echograma. Mjeri se
doprinos širine vektora, rasporeda podataka i odabira geometrijskog upita.

\section{Polazni backendovi i metodologija}""")
        s = s.replace(r"\section{Završni rezultati i zaključak}",
                      r"\section{Rezultati AVX2 i ograničenja vektorizacije}")
        s = s.replace(r"\input{findings.tex}", r"""Slike~\ref{fig:simd-speed} i~\ref{fig:throughput} i
tabele~\ref{tab:avx-rates} i~\ref{tab:avx-stats} prikazuju
AVX2 evaluaciju. Kontrolisana geometrija i poređenje slučajnih
ulaza prikazani su na slikama~\ref{fig:geometry} i~\ref{fig:rng};
brojčani podaci su u tabelama~\ref{tab:geometry} i~\ref{tab:rng}.

\input{findings.tex}""")
        s = s.replace(r"\input{sse2-dopuna.tex}", r"""\input{sse2-dopuna.tex}

\section{Poređenje konačnih backendova}
Tabela~\ref{tab:cohorts} prikazuje na istom mjestu kontrolne medijane
iz dvije lokalne serije. Serija S obuhvata izvorni i konačni SSE2.
Serija A obuhvata izvorni BVH4, AVX2 v2 i AVX2 v3. Ubrzanje za svaku
veličinu računa se prema Serial kontroli svoje serije. Direktno
poređenje šest backendova od 250.000 zraka u tabeli~\ref{tab:simd-matched}
koristi zajedničku završnu seriju. Ta tabela uključuje i zbir faza;
odvojene faze se nalaze u priloženom CSV-u.

\section{Zaključak}
Direktan paket donosi korist u maloj prostoriji jer uklanja zasebno
upravljanje stablom za svaku zraku. Širi AVX2 paket obrađuje više
zraka po instrukciji i vektorizuje veći dio akustičkog radnika.
SSE2 i dalje izvodi pojedinačne korake refleksije i prijema.
U kompleksnim scenama BVH4 ograničava broj kandidata. Trošak razilaženja
zraka umanjuje korist od zajedničkog obilaska na ispitanim scenama.
Ovi rezultati opravdavaju hibridni izbor geometrije prema veličini scene.
""")
        s = s.replace(r"\input{rng.tex}", r"""\input{rng.tex}

\section{Završna poređenja}
\input{comparison-final.tex}
\input{sse2-tabele.tex}""")
        s = label_captions(s, ("fig:geometry", "fig:rng", "fig:simd-speed", "fig:throughput"))
        path.write_text(s, encoding="utf-8", newline="\n")

    for name, labels in ("tables.tex", ("tab:avx-rates", "tab:avx-stats", "tab:scene-rates", "tab:geometry")), (
        "rng.tex", ("tab:rng", "tab:direct")):
        item = SIMD / name
        src = item.read_text(encoding="utf-8-sig")
        if r"\label{" not in src:
            item.write_text(label_captions(src, labels), encoding="utf-8", newline="\n")
    text = (SIMD / "sse2-dopuna.tex").read_text(encoding="utf-8-sig")
    if r"\label{fig:sse2-trace}" not in text:
        text = text.replace(r"\section{Dopuna: zasebna optimizacija SSE2}",
            r"""\section{Optimizacija SSE2 geometrije i akustike}
Slika~\ref{fig:sse2-trace} prikazuje lokalnu seriju od pet veličina.
Statistika, provjere pojedinačnih izmjena i softverski brojači u
tabelama~\ref{tab:sse-rates}--\ref{tab:sse-profile} koriste isto opterećenje.
Prag od 12 trouglova ograničava SSE2 na potvrđenu malu scenu:
svaka traka ispituje sve trouglove, a akustički dio obrađuje zraku
po zraku. Prag od 24 je izmjeren za AVX2 na dvije male topologije
i ne prenosi se na SSE2 bez zasebnog mjerenja međupragova.
""")
        (SIMD / "sse2-dopuna.tex").write_text(label_captions(text, ("fig:sse2-trace",)), encoding="utf-8")


def openmp():
    path = OMP / "izvjestaj.tex"
    s = path.read_text(encoding="utf-8-sig")
    if r"\section{Uvod i cilj}" not in s:
        s = s.replace(r"\section{Metodologija}", r"""\section{Uvod i cilj}
Nezavisne zrake daju prirodnu jedinicu za paralelizaciju.
Cilj evaluacije je izmjeriti dobit raspodjele rada na više niti
uz isti geometrijski i akustički model.

\section{Polazni backendovi i metodologija}""")
        s = s.replace("""Konačni v3 AVX2 iz izvještaja o vektorizaciji koristi se kao jednonitna
osnova hibridnog mjerenja.""", """Polazne putanje su optimizovani Serial, konačni SSE2 i konačni AVX2.
SSE2 i AVX2 koriste direktne pakete od četiri i osam zraka na malim
scenama, a BVH4 na većim.""")
        s = s.replace("""Matrica od 50.000 zraka koristi scalar i konačni AVX2 s jednom, dvije,
četiri i osam niti za rasporede static, dynamic i guided, uz po jedno
zagrijavanje i pet mjerenja. Dodatnih 250.000 zraka mjeri isti room,""",
            r"""Matrice od 50.000 zraka koriste Scalar, SSE2 i AVX2 s jednom, dvije,
četiri i osam niti za rasporede static, dynamic i guided, uz po jedno
zagrijavanje i pet mjerenja. Scalar i AVX2 su iz postojeće lokalne
serije. SSE2 ima novu matricu i vlastite jednonitne kontrole.
Za izvedbe iz ranije serije, omjeri skaliranja na 50.000 koriste
isključivo odgovarajuću OpenMP kontrolu sa jednom niti.
Zajednička nova serija od 250.000 zraka mjeri istu prostoriju,""")
        s = s.replace("postojeći raspoređivač", "postojeći raspoređivač")
        s = s.replace("Slučajne vrijednosti radnika zavise od indeksa zrake.",
            """Static svim nitima dodjeljuje uzastopne raspone od približno
$\\lceil R/p\\rceil$ zraka. Dynamic dodjeljuje raspoloživim nitima
blokove od 256 zraka. Guided koristi iste osnovne blokove, uz veće
grupe blokova na početku i manje pri završetku raspodjele.
Slučajne vrijednosti radnika zavise od indeksa zrake.""")
        s = s.replace("Za AVX2, kombinovano ubrzanje je", "Za SSE2 i AVX2, kombinovano ubrzanje je")
        s = s.replace("$T_{S,n}/T_{AVX2,n}$.", "$T_{S,n}/T_{b,n}$.")
        s = s.replace(r"\begin{figure}[htbp]", r"""\section{Skaliranje Scalar i AVX2 radnika}
Slika~\ref{fig:omp-old} i tabela~\ref{tab:omp-old} prikazuju
Scalar i AVX2 matrice iz iste prethodne lokalne serije.

\begin{figure}[htbp]""", 1)
        s = s.replace(r"""\section{Validacija i zaključak}
\input{findings.tex}""", r"""\section{SSE2 skaliranje i ukupni doprinos paralelizacije}
\begin{figure}[htbp]
\centering\includegraphics[width=\linewidth]{sse2-scaling.png}
\caption{SSE2 vrijeme i paralelna efikasnost po rasporedu.}\label{fig:sse2-scaling}
\end{figure}
\begin{figure}[htbp]
\centering\includegraphics[width=0.86\linewidth]{matched250.png}
\caption{Jednonitne i hibridne putanje iz jedne završne serije.}\label{fig:omp-matched}
\end{figure}
\input{sse2-nalazi.tex}

\section{Validacija i zaključak}
Testovi raspodjele uključuju jednonitni i višenitni SSE2, nepotpune
raspone i poređenje brojača, echograma i ukupne energije. Svaka nit
priprema svoj SSE2 paket u privatnoj radnoj memoriji, dijeli samo
čitljivu geometriju i upisuje u svoj echogram. Rezultati se sabiraju
nakon završetka radnika. Podudarnost brojača i greška zbira energije
u novoj matrici provjerene su za sva tri rasporeda.
Na većem problemu, udio RIR-a, konvolucije i ostalih nepodijeljenih
faza ograničava ukupnu dobit i kad se vrijeme trasiranja znatno smanji.
""")
        s = s.replace(r"\input{tables.tex}", r"\input{history-matrix.tex}" + "\n" + r"\input{sse2-tabele.tex}")
        s = s.replace(r"\caption{Lokalna OpenMP matrica, medijana trasiranja za 50.000 zraka.}",
            r"\caption{Scalar i AVX2 matrice na 50.000 zraka.}\label{fig:omp-old}")
        s = s.replace("skripta za reprodukciju i logovi provjere", """skripta za reprodukciju i logovi provjere""")
        s = s.replace(r"fizičkih svojstava i raspodjele rada.", r"""fizičkih svojstava i raspodjele rada.
Nova serija je u \texttt{results/sse2\_optimization}; datoteke
\texttt{openmp50}, \texttt{matched250}, \texttt{hybrid-summary.csv}
i \texttt{openmp-parity.csv} sadrže uzorke, komande, statistiku
i provjeru ponovljivosti.""")
        path.write_text(s, encoding="utf-8", newline="\n")

    rows = read(V3 / "openmp-comparisons.csv")
    buffer = io.StringIO()
    tab(buffer, "Prethodna lokalna matrica Scalar i AVX2 za 50.000 zraka",
        ["Raspored, niti, backend", "ms", "$S_1$", "$E$ (\\%)"],
        [[f'{r["schedule"]}, {r["threads"]}, {r["backend"]}',
          fmt(float(r["trace_median_ms"])), fmt(float(r["speed_vs_omp_1"])),
          fmt(100 * float(r["efficiency"]))]
         for r in rows])
    (OMP / "history-matrix.tex").write_text(label_captions(buffer.getvalue(), ("tab:omp-old",)), encoding="utf-8")


if __name__ == "__main__":
    simd()
    openmp()
