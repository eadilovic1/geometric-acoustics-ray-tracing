# SIMD optimizacija i mjerenja

Izvještaj je u `izvjestaj.tex`, a priprema za odbranu u `odbrana.md`.
Početni commit je `2202935`, eksperimentalni commit je `9ab49eb`, a izbor
direktnog AVX2 kernela i dodavanje Neon City benchmarka su u `b94af0e`.
Datoteke `environment.txt` i `build-flags.txt` sadrže konfiguraciju.

## Pokretanje

Iz korijena repozitorija, sa GCC, MinGW Make i CMake u `PATH`:

```powershell
$results = 'results/simd_optimization_v2'
$build = 'build/simd-baseline'
powershell -NoProfile -ExecutionPolicy Bypass -File "$results/build-release.ps1" -Build $build -CachedSources build/_deps
```

Skripta koristi već preuzete FetchContent zavisnosti. Za čisti build bez lokalne
predmemorije upotrijebiti standardni CMake s istim Release i OpenMP opcijama.

```powershell
& "$build/src/AcousticsStepTests.exe"
& "$build/src/AcousticsValidationTests.exe" --backend all
powershell -NoProfile -ExecutionPolicy Bypass -File "$results/final.ps1" -Build $build
```

`measure.ps1` štiti ranije rezultate tako što traži neiskorišteno ime mjerenja.
Za novo izvršavanje čitave serije treba kopirati skripte u novi direktorij
istog nivoa ili preimenovati postojeće izlaze. Svaka datoteka
`*.command.json` sadrži konkretan poziv benchmarka.

Na ovoj mašini su početni binarni fajlovi sačuvani kao
`build/simd-baseline/src/*-baseline.exe`. Zapisivanje pojedinačnih vremena
dodano je mjernom programu prije početnog mjerenja. Akustički radnici u tom
buildu izvorno su iz `2202935`. Čisti checkout tog commita reprodukuje
referentne radnike i daje agregatne CSV rezultate postojećeg benchmarka.
Opcija `--bvh4` u završnom buildu omogućava poređenje s BVH4 putanjom uz isti
CMake build, a `experiments.ps1` koristi opcije iz commita `9ab49eb`.

## Obrada rezultata

```powershell
$samples = Get-ChildItem "$results/*.samples.csv" | ForEach-Object FullName
python "$results/summarize.py" @samples --output "$results/summary.csv"
python "$results/plot.py" "$results/summary.csv"
python "$results/tables.py"
python "$results/speedups.py"
```

Grafikoni koriste matplotlib. Za PDF izvještaja pokrenuti `pdflatex izvjestaj.tex`
iz ovog direktorija, dvaput zbog referenci i preloma stranica.
Sirovi podaci, konzolni logovi, logovi validacije i gprof izlazi su integrisani
s izvještajem. Prisustvo više agregata potiče iz odvojenih scenarija, veličina
i OpenMP rasporeda.

Opcioni CMake parametar `-DACOUSTICS_ENABLE_SIMD_PROFILE=ON` ispisuje broj
geometrijskih testova i čvorova, popunjenost paketa, popune i trajanja faza.
Za GNU izdvojeno profilisanje koristi se `profile.py`. Primjenjuje se na
postojeći Release build s OpenMP podrškom. Argument `--counters` uključuje
softverske brojače umjesto opcije `-pg`.

Izolovani `exp_microbench.cpp` i `geometry_microbench.cpp` koriste iste
ulazne vrijednosti za sve upoređene širine. Za lokalni MinGW build,
pokrenuti sljedeće iz `build/simd-baseline/src`, s apsolutnom putanjom
do izvornog fajla.

```powershell
g++ '-std=c++20' -O3 -DNDEBUG -mavx2 -mfma '@CMakeFiles/RendererLib.dir/includes_CXX.rsp' $source '@CMakeFiles/AcousticsSerialBench.dir/linkLibs.rsp' -o microbench.exe
```
