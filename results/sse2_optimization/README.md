# Završna SSE2 dopuna

Ovaj direktorij sadrži zasebnu evaluaciju SSE2-a bez OpenMP raspodjele.
Glavni fajl je `izvjestaj.tex`, uz `nalazi.tex`, `tabele.tex` i
`sse2.png`. Zbirni rezultat je uključen i u v3 SIMD izvještaj.
Historijska v3 mjerenja ostaju odvojena od ove kampanje.

## Reprodukcija

Referentni benchmark je iz `99fcdbe` (v3 radnik prije SSE2 izmjena).
Na lokalnom računaru originalna binarna datoteka sačuvana je u
`build/simd-baseline/sse2-control/AcousticsSerialBench.exe` prije izmjene
izvora. Za reprodukciju u drugom radnom stablu, zasebno izgraditi taj
commit i kopirati njegov benchmark na tu putanju. Završni Release build
koristi `build/simd-baseline/src/AcousticsSerialBench.exe`.

Iz korijena repozitorija uz GCC, MinGW Make i CMake u PATH-u:

```powershell
$out = 'results/sse2_optimization'
python "$out/measure.py" baseline
python "$out/measure.py" experiments
python "$out/measure.py" final
python "$out/audit.py"
python "$out/profile.py"
python "$out/analyze.py"
python "$out/findings.py"
python "$out/hybrid.py"
python "$out/report_layout.py"
python "$out/final_documents.py"
```

Mjerni program odbija prepisati postojeći CSV, pa za novi prolaz treba
koristiti kopiju mape ili premjestiti prethodne izlaze. `Original` je
četverolan BVH4 za pojedinačnu zraku. `Acoustic` koristi pripremljene
akustičke koeficijente, `Geometry` kraći izlaz BVH4, `Optimized` je
ablacijska kombinacija tih dviju izmjena, a `Packet` je završni režim
sa četiri zrake do 12 trouglova i originalnim radnikom iznad tog praga.
U primarnoj tabeli naziv „SSE2 optimizovan” označava režim `Packet`.

Skripta za audit koristi GNU objdump nad objektima, uz zaseban
AVX2 objekt kao pozitivnu kontrolu. Skripta za profilisanje gradi
posebne instrumentirane objekte. Instrumentalizacija je isključena
u ablacijskoj i završnoj seriji mjerenja.

U mapi izvještaja `pdflatex izvjestaj.tex` koristi samo priloženi PNG
i lokalne LaTeX tabele. U ranijem SIMD izvještaju dopuna koristi zasebnu
kopiju uporedivog grafikona i dinamički generisane završne nalaze.

Nova paralelna mjerenja su u openmp50 i matched250. Datoteka
final-comparison-250000.csv upoređuje backendove iz iste serije.
openmp-parity.csv provjerava SSE2 brojače i razliku energije.
Overleaf arhive i dokument za odbranu su u results/simd_optimization_v3.
