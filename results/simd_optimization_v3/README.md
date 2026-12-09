# Evaluacija SIMD-a i OpenMP-a, etapa v3

- `simd_report/izvjestaj.tex` sadrži samo SIMD evaluaciju bez OpenMP raspodjele.
- `openmp_report/izvjestaj.tex` sadrži samostalni doprinos OpenMP-a i hibridnu evaluaciju.
- Svaka mapa izvještaja uključuje vlastite slike i LaTeX tabele.
- `summary.csv` sadrži statistiku vremena. Posebni `simd-comparisons.csv`,
  `openmp-comparisons.csv` i `rng-comparisons.csv` sadrže omjere i brojila za analizu.

## Završni paketi

- [SIMD Overleaf](SIMD-Overleaf.zip) i [OpenMP Overleaf](OpenMP-Overleaf.zip)
  uključuju glavnu datoteku i lokalne priloge.
- [Priprema za odbranu](odbrana.md) sadrži rezultate zajedničke završne serije.
- [Zasebna SSE2 evaluacija](../sse2_optimization/README.md) sadrži nove
  sirove podatke, upareno OpenMP poređenje i audit. Historijske serije ostaju zasebne.

## Verzije i reprodukcija

Kontrola je commit `137e022` s v2 izvedbom, a v3 eksperimenti i odabir su u commitovima
`0f84175` i `99fcdbe`. Prethodna mjerenja i izvještaj ostaju u
`../simd_optimization_v2`. Lokalni postupak koristi isti GNU Release build
u `build/simd-baseline`, s istim ovisnostima i procesorom. Arhivirani v2
benchmark je kopiran u `build/simd-baseline/v3-control/AcousticsSerialBench.exe`
prije v3 builda. Za reprodukciju na drugom računaru zasebno kompajlirati
kontrolni commit i kopirati njegov benchmark na tu putanju. Kopija nije
dio Git repozitorija.

Iz korijena projekta, nakon pripreme lokalnih FetchContent ovisnosti:

```powershell
$out = 'results/simd_optimization_v3'
$env:Path = 'C:\msys64\ucrt64\bin;' + $env:Path
powershell -NoProfile -ExecutionPolicy Bypass -File 'results/simd_optimization_v2/build-release.ps1' -Build 'build/simd-baseline' -CachedSources 'build/_deps'
python "$out/measure.py" simd
python "$out/measure.py" openmp
python "$out/profile.py"
python "$out/analyze.py"
python "$out/findings.py"
```

Skripta za mjerenje očekuje novi direktorij rezultata za svaki prolaz i
štiti postojeće CSV fajlove od prepisivanja. Sirovi CSV i JSON čuvaju
parametre i tačnu naredbu. Eksperimentalne serije `geometry`,
`geometry_followup`, `confirmation` i `rng` koriste se istim načinom.
Prva geometrijska serija prethodila je dodavanju brze slab varijante.
U toj seriji `--bvh4` uključuje eksperimentalni manji izlaz BVH4.
U završnom buildu za isti eksperiment služi `--lean-bvh4`.
Mapa `regression` čuva prekinutu probnu seriju prije izdvajanja eksperimenata iz
direktne putanje. Dovršeni zapisi kontrolne binarne datoteke preuzeti su iz te
serije bez izmjene vremena ili parametara. Probne mjere starog v3 ostale su u
`regression`, `recovery` i `recovery_inline` čuvaju zasebne ABBA provjere.
U mjerenjima `simd` OpenMP je isključen pri izvršavanju, iako je podrška
ugrađena u obje kontrolisane Release binarne datoteke.

`AcousticsStepTests.exe` i `AcousticsValidationTests.exe --backend all`
izvedeni su u završnom buildu. Skripta `findings.py` provjerava izlazne
kodove iz `step-tests.log` i `validation.log`. Za izolovani SSE2 kernel
pokrenuti iz CMake izlazne mape `build/simd-baseline/src`:

```powershell
g++ '-std=c++20' -O3 -DNDEBUG -msse2 -mno-avx -mno-fma '@CMakeFiles/RendererLib.dir/includes_CXX.rsp' $source '@CMakeFiles/AcousticsSerialBench.dir/linkLibs.rsp' -o v3_sse2_microbench.exe
```

`$source` je apsolutna putanja do `sse2_microbench.cpp`.
`profile.py` kompajlira izdvojene instrumentirane objekte i zapisuje
brojače. Sva završna mjerenja koriste Release bez tih brojača.

## LaTeX

Iz svake od mapa izvještaja pokrenuti `pdflatex izvjestaj.tex` dvaput.
Grafikoni su PNG, tabele su UTF-8 LaTeX, a paketi su navedeni u preambuli.
Izvještaji ne zavise od izvornih CSV fajlova kad se kompajliraju.
