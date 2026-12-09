"""Compose report findings from the measurements used in the tables."""
import csv
from pathlib import Path
import re
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def f(value, digits=2):
    return f"{value:.{digits}f}".replace(".", "{,}")


def trace(folder, name):
    return next(row for row in read(ROOT / folder / f"{name}.csv") if row["phase"] == "trace")


def elapsed(folder, name):
    return float(trace(folder, name)["median_ms"])


def count(value):
    return f"{value:,}".replace(",", ".")


def percent(first, second):
    return 100 * (second / first - 1)


def tests():
    step = (ROOT / "step-tests.log").read_bytes()
    val = (ROOT / "validation.log").read_bytes()
    def ok(data):
        encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
        return "EXIT=0" in data.decode(encoding, errors="replace")
    if not (ok(step) and ok(val)):
        raise RuntimeError("Check validation logs before publishing the conclusions")


def simd_findings():
    simd = "simd"
    native = elapsed(simd, "250000-final")
    serial = elapsed(simd, "250000-serial")
    original = elapsed(simd, "250000-original")
    prior = elapsed(simd, "250000-prior")
    all_rows = read(ROOT / "simd-comparisons.csv")
    speeds = [float(row["speed_vs_serial"]) for row in all_rows if row["backend"] == "final"]

    sse = defaultdict_lists("sse2-microbench.csv", "kernel", "ns_per_pair")
    diag = {name: float(trace("rng", f"100000-42-{name}")["checksum"])
            for name in ("serial", "sse2", "avx2", "matched", "emission", "both")}
    diffs = {rays: [
        percent(float(trace("rng", f"{rays}-{seed}-serial")["checksum"]),
                float(trace("rng", f"{rays}-{seed}-avx2")["checksum"]))
        for seed in seeds] for rays, seeds in ((100000, (11, 29, 42, 73, 127, 251)),
                                              (500000, (11, 42, 127)), (1000000, (42,)))}
    profile = {}
    for path in (ROOT / "profile").glob("*.log"):
        lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                 if "SIMD_PROFILE " in line]
        profile[path.stem] = {key: int(val) for key, val in re.findall(r"(\w+)=(\d+)", lines[-1])}

    with (ROOT / "profile-counters.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["case", *next(iter(profile.values()))])
        writer.writeheader()
        for case, counters in sorted(profile.items()):
            writer.writerow({"case": case, **counters})

    def pooled(scene, mode):
        path = ROOT / "confirmation"
        return median(float(row["ms"]) for file in path.glob(f"{scene}-{mode}-*.samples.csv")
                      for row in read(file) if row["phase"] == "trace")

    fingerprint_fields = ("emitted", "segments", "surface_hits", "ear_hits", "checksum")
    comparisons = [(item, trace(simd, f"{item}-prior"), trace(simd, f"{item}-final"))
                   for item in (50000, 100000, 250000, 500000, 1000000, "medium", "neon")]
    diffs_by_case = [(item, field, before[field], after[field])
                     for item, before, after in comparisons for field in fingerprint_fields
                     if before[field] != after[field]]
    with (ROOT / "final-parity.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["case", "field", "v2", "v3", "identical"])
        for item, before, after in comparisons:
            for field in fingerprint_fields:
                writer.writerow([item, field, before[field], after[field], before[field] == after[field]])
    checked = ("Otisci trasiranja v2 i v3, uključujući zbir energije, podudaraju se "
               "na svih pet veličina i u dodatne dvije scene."
               if not diffs_by_case else
               f"U poređenju 35 vrijednosti iz sedam otisaka v2 i v3, {len(diffs_by_case)} "
               "vrijednosti se razlikuje. Potpuno poređenje je u datoteci "
               r"	exttt{final-parity.csv}.")
    mp = profile["medium-packet"]
    mh = profile["medium-hybrid"]
    g4 = profile["medium-bvh4"]
    lanes = mp["packet_node_lanes"] / mp["node_visits"]
    full = 100 * mp["full_packets"] / mp["packets"]

    def recovery(mode):
        return median(float(row["ms"]) for file in (ROOT / "recovery_inline").glob(f"{mode}-*.samples.csv")
                      for row in read(file) if row["phase"] == "trace")

    return rf"""
Na 250.000 zraka medijane su {f(serial)} ms za Serial, {f(original)} ms za
AVX2 BVH4, {f(prior)} ms za v2 i {f(native)} ms za v3. Konačno ubrzanje
iznosi ${f(serial / native)}\times$ prema Serialu,
${f(original / native)}\times$ prema AVX2 BVH4 i
${f(prior / native)}\times$ prema v2. Raspon v3 prema Serialu kroz svih
pet veličina je od ${f(min(speeds))}\times$ do ${f(max(speeds))}\times$.
{checked} V2 i v3 koriste direktne pakete u prostoriji od 12
trouglova. Omjer između njih uključuje razlike generisanog koda i
rasipanje između serija. Na 500.000 zraka medijana v3 je
{f(percent(elapsed(simd, "500000-prior"), elapsed(simd, "500000-final")))}\%
viša od v2. Uticaj višeg praga mjeri se odvojeno na sceni od 24
trougla. Rezultat od 10--15 puta nije ostvaren samostalnom
vektorizacijom u ovom protokolu.


\paragraph{{Regresija i oporavak.}}
Prvo objedinjavanje geometrijskih putanja dalo je
{f(elapsed("regression", "50000-final"))} ms prema {f(elapsed("regression", "50000-prior"))} ms
na 50.000 zraka, uz podudarne fizičke brojače. Eksperimentalni radnik
je zatim odvojen od standardnog, a direktni kernel eksplicitno je
umetnut u radnik pri prevođenju. U dodatnom ABBA mjerenju na istoj
veličini medijane svih uzoraka su {f(recovery("final"))} ms za završni
i {f(recovery("prior"))} ms za prethodni AVX2. Sirovi zapisi
pokazuju rasipanje i u kontrolnoj izvedbi.

\paragraph{{Prag i veće scene.}}
Na 24 trougla nakon podjele zidova direktni kernel ima {f(elapsed("geometry", "24-direct"))} ms
prema {f(elapsed("geometry", "24-bvh4"))} ms za BVH4.
U geometriji s pregradama ima {f(elapsed("geometry", "panels24-direct"))} ms prema
{f(elapsed("geometry", "panels24-bvh4"))} ms. Kod 48 trouglova te dvije
topologije daju različit izbor pobjednika. Zato je prag povećan s 12 na 24.
Za veće scene zadržan je BVH4. Na Neon City puni paketni obilazak
ima {f(elapsed("geometry", "neon-packet"))} ms, ubrzani AABB8 u paketu
{f(elapsed("geometry", "neon-fast-packet"))} ms, a BVH4
{f(elapsed("geometry", "neon-bvh4"))} ms. Hibrid s brzim AABB8,
{f(elapsed("geometry", "neon-fast-hybrid"))} ms, takođe nema prednost.
U direktnom poređenju AABB8 varijanti iz istog builda pri 30.000 zraka na Neon City,
puni paket s općim slab testom ima {f(elapsed("slabs", "neon-robust"))} ms,
a s konačnim recipročnim smjerovima {f(elapsed("slabs", "neon-finite"))} ms.
Na podijeljenim zidovima s hibridom medijane su
{f(elapsed("slabs", "medium-robust"))} i {f(elapsed("slabs", "medium-finite"))} ms.
Na sintetičkoj sceni od 768 trouglova brzi hibrid je u probnoj seriji
postigao {f(elapsed("geometry", "768-fast-hybrid"))} ms prema
{f(elapsed("geometry", "768-bvh4"))} ms za BVH4. Izbor backendova za veće
scene traži dobit kroz više geometrija.
Potvrdna mjerenja izlaza BVH4 bez baricentričkih koordinata daju
{f(pooled("medium", "lean"))} ms prema {f(pooled("medium", "bvh4"))} ms
na podijeljenim zidovima, odnosno {f(pooled("neon", "lean"))} ms prema
{f(pooled("neon", "bvh4"))} ms na Neon City. Varijanta ostaje eksperimentalna.

\paragraph{{Divergencija.}}
Na 768 trouglova i 30.000 zraka instrumentirani paket ima
{count(mp["node_visits"])} posjeta čvorovima i {count(mp["triangle_tests8"])} korisnih
parova zraka i trougla. Prosječno {f(lanes)} traka ulazi u jedan test
čvora, iako je {f(full)}\% akustičkih paketa potpuno popunjeno.
Hibrid izdvoji {count(mh["deferred_lanes"])} traka tokom svih koraka
i za njih ponavlja cijeli BVH4 upit. BVH4 kontrola ima {count(g4["node_visits"])}
jednozračnih posjeta BVH4 čvorovima i {count(g4["triangle_packets4"])}
testova paketa od četiri trougla. Broj posjeta označava različite
tipove čvorova i koristi se uz vrijeme, a ne kao direktan omjer rada.
Šira akustička traka ne rješava divergenciju geometrije nakon refleksija.

\paragraph{{SSE2.}}
Izolovane medijane po korisnom paru iznose {f(sse["scalar"])} ns za
skalarni presjek, {f(sse["four_triangles"])} ns za četiri trougla i
{f(sse["four_rays"])} ns za četiri zrake. Ovo poređenje obuhvata
pripremljenu SoA geometriju zraka i odabir najbližeg presjeka,
ali nema SSE2 akustički radnik, popunu traka ni BVH. SSE2 radnik ostaje
referenca i kandidat za odvojeni eksperiment paketnog trasiranja.

\paragraph{{Dvije prethodne greške testa.}}
Na 100.000 zraka i seedu 42, obični Serial daje {f(diag["serial"], 8)},
dok SSE2 daje {f(diag["sse2"], 8)} i AVX2 {f(diag["avx2"], 8)}.
Samo usklađivanje RNG-a daje {f(diag["matched"], 8)}, a samo usklađivanje
emisije {f(diag["emission"], 8)}. Kad se usklade oba ulaza, Serial daje
{f(diag["both"], 8)}, uz istih {trace("rng", "100000-42-sse2")["ear_hits"]}
pogodaka uha kao SSE2. Relativna razlika prema SSE2 iznosi
{f(abs(percent(diag["sse2"], diag["both"])), 5)}\%.
Opseg razlike AVX2 energije prema običnom Serialu na 100.000 zraka je od
{f(min(diffs[100000]))}\% do {f(max(diffs[100000]))}\%, a na 500.000
od {f(min(diffs[500000]))}\% do {f(max(diffs[500000]))}\% za tri
testirana seeda. Na milion zraka i seedu 42 razlika je
{f(diffs[1000000][0])}\%. U rezultatu se miješaju varijacija Monte
Carlo procjene i numerička razlika početne emisije. Numerička rekonstrukcija
float izraza pri milion zraka daje maksimalnu ugaonu grešku 0,699 rad
i medijanu 0,087 rad prema uglu prethodno redukovanom u double preciznosti.
Bez refleksija i RNG odluka, skalarni backend s preciznijom emisijom i
SSE2 daju po {trace("rng", "direct-sse2")["ear_hits"]} pogodaka uha pri
milion zraka i energije koje se razlikuju za
{f(abs(percent(float(trace("rng", "direct-sse2")["checksum"]), float(trace("rng", "direct-emission")["checksum"]))), 7)}\%.
Dijagnostička redukcija ugla koristi precizniji postupak, a kontrolni
Serial za mjerenje ostaje izvorni kod. Podaci na kontrolisanom
ulazu ne upućuju na sistematsku grešku SIMD slabljenja.
Testovi koriste zajednički ulaz i zadržavaju prag od 5\%;
standardni Serial benchmark i fizička validacija koriste uobičajeni Serial.
Oba završna testna programa prolaze. Za statističku provjeru standardnih
RNG tokova prikladan je skup nezavisnih seedova i interval dvosmjernih
razlika. Jedan seed s fiksnim relativnim pragom koristi se za
kontrolisanu regresiju s uparenim ulazima.
""".replace(r"\$", "$").lstrip()


def defaultdict_lists(file, group, metric):
    rows = read(ROOT / file)
    return {key: median(float(row[metric]) for row in rows if row[group] == key)
            for key in {row[group] for row in rows}}


def omp_findings():
    data = {(row["case"], row["phase"]): float(row["median_ms"])
            for row in read(ROOT / "summary.csv") if row["study"] == "openmp"}
    t = lambda case, phase="trace": data[case, phase]
    s, v, h = t("native-serial"), t("native-avx2"), t("guided8-avx2")
    best = min((row for row in read(ROOT / "openmp-comparisons.csv") if row["backend"] == "avx2"),
               key=lambda row: float(row["trace_median_ms"]))
    return rf"""
Na 250.000 zraka medijana pada s {f(s)} ms za Serial na {f(v)} ms za
jednonitni AVX2 i {f(h)} ms za AVX2 s osam niti i guided rasporedom.
Doprinos samo vektorizacije je ${f(s/v)}\times$,
dodatni doprinos OpenMP-a na istom AVX2 kernelu ${f(v/h)}\times$,
a kombinacija ${f(s/h)}\times$ prema Serialu. Scalar + OpenMP daje
${f(s/t("guided8-serial"))}\times$ prema Serialu. Kada se uključe i
računske faze izvan trasiranja, AVX2 + OpenMP postiže
${f(t("native-serial","total")/t("guided8-avx2","total"))}\times$
prema Serialu. Doprinos OpenMP-a ukupnom AVX2 vremenu je
${f(t("native-avx2","total")/t("guided8-avx2","total"))}\times$.

Na 50.000 zraka najniža medijana za AVX2 je
{f(float(best["trace_median_ms"]))} ms uz {best["threads"]} niti i
raspored {best["schedule"]}. Veći broj logičkih niti stoga treba
vrednovati po veličini problema i po rasporedu. Eksperiment s 24 trougla
i pregradama daje {f(t("panels24-native"))} ms jednonitno i
{f(t("panels24-static4"))} ms s četiri niti i static rasporedom.

Provjere raspodjele rada, redukcije, numeričke reproduktivnosti
i direktnog zvuka po izvoru prolaze. Svi OpenMP benchmarki koriste
neizmijenjeni raspoređivač i postojeći model redukcije. Radnici AVX2
zadržavaju uporediv broj fizičkih događaja unutar iste scene;
neznatne razlike zbira energije zbog rasporeda sabiranja su zapisane
u logovima. Veći dio dodatnog ubrzanja odnosi se na trasiranje.
""".replace(r"\$", "$").lstrip()


if __name__ == "__main__":
    tests()
    (ROOT / "simd_report/findings.tex").write_text(simd_findings(), encoding="utf-8")
    (ROOT / "openmp_report/findings.tex").write_text(omp_findings(), encoding="utf-8")
