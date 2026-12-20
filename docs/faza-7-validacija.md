# Faza 7 | Završna validacija

## Lokalno okruženje

Windows, MinGW Release, Intel Core i5-1035G1, Intel UHD. Aktivna grana feature/realtime-acoustics. Prethodni CSV rezultati ostaju netaknuti. CUDA kompajler i NVIDIA GPU nisu dostupni. Nema izmjerenog GPU budžeta ni testiranja CUDA uz aktivni renderer.

## Ponovljivi PowerShell koraci

Iz korijena repozitorija, sa već preuzetim FetchContent zavisnostima. Kod prve konfiguracije ukloniti -DFETCHCONTENT_FULLY_DISCONNECTED=ON.

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DACOUSTICS_ENABLE_OPENMP=OFF -DACOUSTICS_ENABLE_CUDA=OFF
cmake --build build --target LiveSpaceTests StreamingTests LiveAudioTests AcousticsStepTests AcousticsValidationTests ShoeboxSourceTests TestApp AcousticsSerialBench AuralizationDemo --parallel 4
ctest --test-dir build -C Release --output-on-failure
./build/src/AcousticsValidationTests.exe --backend all
./build/src/AcousticsSerialBench.exe --variant all --rays 50000 --warmup 1 --repeats 3 --no-audio --direct-sound
./build/test-app/LiveSpaceTests.exe --device-geometry 600
python scripts/phase7-latency.py
./build/test-app/TestApp.exe
```

Za izolovani OpenMP test na istom MinGW buildu mogu se ponovo izgraditi scheduler i test s OpenMP opcijom i linkovati s istim ostatkom biblioteke. U ovoj regresiji ponovo je pokrenut već izgrađeni live-omp.exe iz Faze 4. CPU jezgre i njihov scheduler nisu mijenjani tokom Faza 5–7. OpenMP aplikacija sa GUI-em nije mjerena.

```powershell
Push-Location build/src
$inc='@CMakeFiles/AcousticsStepTests.dir/includes_CXX.rsp'
$libs='@CMakeFiles/AcousticsStepTests.dir/linkLibs.rsp'
g++ -std=c++20 -O3 -DNDEBUG -DACOUSTICS_HAS_OPENMP=1 -fopenmp $inc ../../src/opengl/acoustics/AcousticSimulation.cpp ../../src/opengl/acoustics/AcousticsStepTests.cpp $libs -o ../live-omp.exe
Pop-Location
./build/live-omp.exe
```

Za izgradnju cijele aplikacije s OpenMP postaviti -DACOUSTICS_ENABLE_OPENMP=ON i ponoviti build. Za CUDA potreban je poseban build s podržanim CUDA host kompajlerom. Na ovom Intel računaru ostaviti CUDA opciju isključenom. [Colab postupak i ZIP](colab-upute.md).

## Potvrđeno na CPU-u

| Release provjera | Ishod | Vrijeme |
|---|---|---:|
| StreamingTests | PASS | 0,96 s |
| LiveAudioTests | PASS | 0,30 s |
| AcousticsStepTests | PASS | 6,81 s |
| AcousticsValidationTests | PASS | 37,55 s |
| LiveSpaceTests | PASS | 4,59 s |
| ShoeboxSourceTests | PASS | 0,15 s |
| CTest | 6/6 PASS | 50,40 s |

AcousticsValidationTests --backend all prošao je za Serial/SSE2/AVX2. Srednji RT60 za 128.000 zraka i 8 ponavljanja je 0,6690 / 0,6933 / 0,6929 s, kao u Fazi 4. OpenMP koraci prošli su za sve tri jezgre, uključujući transmisiju i energiju dva izvora po uhu i pojasu. TestApp i AuralizationDemo uspješno su linkovani. Izvoz iz stvarne Shoebox scene potvrdio je 49.944 trougla i podudaranje 110 proceduralnih trouglova i materijala.

| 50.000 zraka | Faza 0 sredina ms | Faza 4 sredina ms | Sada sredina ms | Medijan ms | SD ms |
|---|---:|---:|---:|---:|---:|
| Serial | 841,66 | 860,23 | 807,22 | 830,13 | 88,13 |
| SSE2 | 439,67 | 394,37 | 332,26 | 330,46 | 3,13 |
| AVX2 | 137,22 | 142,19 | 140,47 | 138,62 | 3,81 |

AcousticsSerialBench, jedna priprema i tri ponavljanja, direktni zvuk bez audio obrade. AVX2 je 5,75 puta brži od sadašnjeg Serial prosjeka. U odnosu na Fazu 4 nema izmjerene regresije sredine, ali tri ponavljanja nisu dokaz ubrzanja izmjenama CUDA koda. Raniji upareni test Faze 1 i FFT matrica nisu ponavljani jer se te putanje nisu promijenile. [CPU referenca](faza-4-realtime.md) uključuje prvi nenulti blok 178,828 ms, 31,93 direktne i 7,44 IR obrade/s, medijane 27,17 i 36,99 ms za trasiranje i pripremu, maksimalno 5,103 ms DSP-a na uređaju i nula underruna. Mjerenja potiču iz različitih kontrolisanih testova.

## CUDA i Colab

C++ host provjere koristile su lokalne dijagnostičke zamjene CUDA API-ja samo u build direktoriju, uz pretvaranje launch sintakse u serijske petlje radi provjere logike. Prvi pokušaj je otkrio nedostajuću cudaMemcpy2D u testnoj zamjeni. Nakon dopune dijagnostičkog zaglavlja kontrolni testovi su prošli. Takav postupak ne provjerava nvcc, pravi raspored niti, FP32 redoslijed atomika, memoriju uređaja niti trajanje GPU posla. Nijedan rezultat iz tih zamjena nije u GPU CSV-u. Dijagnostičke zamjene nisu dio paketa ili produkcije.

Notebook je provjeren kao JSON s Python sintaksom šest izvršnih ćelija. Izvršavanje u Colabu, instalacija zavisnosti na Linuxu, CUDA build, A/B kontrola, energy/RT60 na T4, učestalost IR-a, frame budžet i GPU memorija čekaju mjerenja. Pogledati [Fazu 5](faza-5-cuda-transmission.md) i [Fazu 6](faza-6-gpu-realtime.md).

## Latencija

[Kontrolna tabela](faza-7-latency.csv) izračunata je iz [Faze 3](faza-3-streaming-fft.csv) za 4 × 5 s, tri ponavljanja bez zagrijavanja u statistici. DSP period za B=1024 je 21,33 ms. Za blokove 128/256/512/1024 ranija mjerenja bilježe 23/6/1/0 prekoračenja. Postojeća konfiguracija 4 interna + 3 WinMM bloka ima 149,33 ms kapaciteta. Kandidati 3+3 i 4+2 imaju po 128 ms. Isti podaci o DSP-u ponovljeni u tabeli za isti B predstavljaju samo procjenu, nema novih hardverskih rezultata tih kandidata.

U zasebnim eksperimentalnim buildovima mijenjati samo jednu dubinu, zadržati 1024 i isti model, izvesti tri prolaza --device-geometry 600 po konfiguraciji, bilježiti maksimum, greške, starost IR-a i odziv nakon pokreta. Prihvatiti samo bez pražnjenja i prekoračenja uz slušni test i loopback mjerenje. Manji B zahtijeva i promjenu FDL i obrade Space::Process. Nijedan kandidat nije uveden kao zadani. Fizička latencija i slušni kvalitet ostaju otvoreni.

## Završni test kompletne scene

[WinMM CSV](faza-7-device.csv) sadrži 61 zapis. Izlazni kod je 0. Učitana je puna geometrija u skrivenom GL kontekstu uz stvarni WinMM sat i utišani master. Sva četiri glasa imaju signal prije mastera, nove revizije i kontinuirane kursore. Postavke CPU Auto, 4 × 2048, 2 s, 8 Hz, 35 ms, 1024, 4+3.

| Metrika | Faza 4 uređaj | Faza 7 uređaj |
|---|---:|---:|
| Trajanje s | 600,020 | 600,002 |
| Generisani uzorci prvog izvora | 28.806.144 | 28.806.144 |
| Underrun / kasni DSP / kasni callback | 0 / 0 / 0 | 0 / 0 / 0 |
| DSP maksimum ms | 5,103 | 4,268 |
| Uzorkovani maksimum callbacka µs | 198 | 330 |
| Direktne obrade | 19.159 | 19.139 |
| Objave IR-a | 4.462 | 4.461 |
| Najstariji aktivni IR ms | 1019 | 1161 |
| Najduži razmak proizvodnje ms | 802,380 | 976,239 |
| Izgradnje BVH-a | 1 | 1 |
| Završni radni skup KiB | 100.944 | 100.820 |

Učestalosti su 31,90 i 7,43 Hz. Oba povećana maksimuma starosti IR-a i razmaka proizvodnje bila su prisutna već u prvom intervalu od 10 s, u koji ulazi i čekanje između inicijalnog punjenja reda i početka rada uređaja. Ne postoje podaci koji ih pouzdano razdvajaju od ostalih uzroka. Uzorkovani maksimum callbacka se povećao za 132 µs, ali i dalje je ispod roka 21.333 µs i svi brojači kašnjenja su ostali na nuli. Bez aktivnog renderovanja i fizičkog slušnog testa ne tvrdi se da su svi zahtjevi demonstracije potvrđeni.

Završna host provjera uključila je i TestFrameOwnership te kompajliranje C++ benchmarka uz dijagnostička zaglavlja. Svih osam poređenja novih poza i zadržane memorije prošlo je na hostu. CUDA kompajliranje, paralelno izvršavanje, validacija numerike i mjerenja OSTAJU NOT_RUN do stvarnog NVIDIA testa.
