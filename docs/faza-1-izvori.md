# Faza 1 | Nezavisni izvori i odvojeni ehogrami

Grana `feature/realtime-acoustics`. Polazna revizija `00b3422`. Referenca je [audit Faze 0](faza-0-audit.md), a sirovi podaci su u [Fazi 0](faza-0-audio.csv) i [Fazi 1](faza-1-izvori.csv).

## Kako isprobati rezultat

Pokrenuti TestApp iz korijena projekta, otvoriti **Coupled Rooms Acoustics → Acoustics → Sound Sources**. U ovoj sceni postoje četiri zasebna zapisa, svaki s vlastitim ID-jem, položajem, snagom, smjerom, direktivnošću i WAV putanjom. Svi klipovi imaju po 1.440.000 mono uzoraka na 48 kHz.

| Prostorija | Izvor | Položaj u metrima | Snaga | WAV u assets/audio |
|---|---|---|---:|---|
| A | Doorway Omni | (−2.6, 1.6, −0.4) | 4 | ljubi_se_istok_i_zapad.wav |
| A | Kitchen Corner | (−7.8, 1.5, 1.8) | 3.5 | mjerkam_te.wav |
| B | Center Omni | (3.2, 1.6, 0) | 4 | romanija.wav |
| B | Corner Spot | (5.3, 2.3, 2.3) | 6 | zastave.wav |

1. Pokrenuti **Run Simulation** sa 50.000 zraka po izvoru. U **Last Simulation** provjeriti 200.000 emitovanih zraka. U **Acoustic Graphs** izabrati Echogram pa Response za zbir ili pojedinačni ID. Lijevo i desno uho imaju zajedničku skalu unutar prikazanog odziva. Krive opadanja i Room Metrics opisuju zbir.
2. Pomjeriti jedan izvor, rotirati glavu ili izmijeniti snagu. Ponovo pokrenuti simulaciju. Za kontrolu nezavisnosti mijenjati samo jedan izvor uz fiksnog slušaoca. Solo je dostupan i za utišan izvor s pozitivnom snagom.
3. **Simulate & Play** pravi jednu novu simulaciju i iz nje offline miks. Za brzu provjeru koristiti Run Simulation bez konvolucije. Replay (Current Pos) je eksplicitan zahtjev za novu pozu i ponovo pokreće simulaciju ako postoje aktivni izvori. Promjena vrijednosti u panelu sama ne mijenja već pripremljeni zvuk.

## Arhitektura i izmijenjeni fajlovi

| Fajl | Odgovornost |
|---|---|
| `src/include/acoustics/SoundSources.h`, `src/opengl/acoustics/SoundSources.cpp` | SoundSource::ToEmitter, SoundSources::Add, Remove, At i ImportLightsOnce. ID je ključ mape, ime, WAV i redni broj u UI-u se mogu promijeniti nezavisno. |
| `src/include/scene/Scene.h`, `src/opengl/scene/Scene.cpp` | Scene posjeduje kolekciju. GetSoundSources daje pristup, a InternalUpdate podržava jednokratni uvoz za stare scene nakon OnUpdate. Povratak u postojeći objekt scene zadržava izmjene i nakon brisanja svih izvora. |
| `test-app/src/ShoeboxAcousticsScene.h`, `test-app/src/ShoeboxAcousticsScene.cpp` | Konstruktor eksplicitno kreira tri Omni i jedan Cone. Preset kamere i svjetala ih ne prepisuje. Geometrija, namještaj i materijali ostaju isti. |
| `src/include/acoustics/SourceResponses.h` | IdentifiedSource, SourceResponse, SourceResponses, TraceSources i Impulse. ID 0 je rezervisan. Duplikati se odbijaju prije emitovanja. |
| `src/opengl/acoustics/SourceResponses.cpp` | HasEnergy i MixResponses prihvataju već izračunate odzive i klipove po ID-ju. Nemaju pristup instanci simulatora. |
| `src/include/ui/RendererUI.h`, `src/opengl/ui/RendererUI.cpp` | AcousticRun čuva zbir, pojedinačne rezultate i snimljene putanje WAV-ova. ExecuteAcousticSimulation filtrira aktivne izvore i bira backend. PlayAcousticResponse koristi audio cache i miks. DrawTabAcoustics, DrawAcousticDebug i DrawAcousticGraphs rade s trajnim ID-jevima i snimljenim rezultatima. |
| `src/opengl/acoustics/AcousticsStepTests.cpp`, `src/opengl/acoustics/cuda/AcousticsCudaTests.cpp`, `test-app/src/ShoeboxSourceTests.cpp` | Testovi životnog ciklusa, energije, miksanja, CPU i CUDA rezultata te stvarnih datoteka pokazne scene. |
| `src/CMakeLists.txt`, `test-app/CMakeLists.txt` | Registracija novih implementacija i headless CTest provjere scene. |
| `scripts/phase1.cpp` | Izolovani benchmark s odvojenim mjeračima faza i provjerom broja zraka. |

SourceId važi tokom procesa. Monotoni brojač ne vraća obrisane ID-jeve. ID nije trajno serijalizovan na disk. Stare scene kopiraju point i spot svjetla samo jednom. Nema povratnog upisa iz akustike u rasvjetu. Pomjeranje paralelnog izvora za poluprečnik aperture i rayOffset primjenjuje se samo u ToEmitter.

### Dokaz broja zraka

Za svaki od S aktivnih izvora TraceSources poziva postojeći Simulator::Run sa jednim emiterom i originalnim N, bez zasebnog zajedničkog trasiranja. Ukupni TraceStats nastaje sabiranjem stvarno vraćenih brojača. Echogram::MergeFrom sabira po vremenskom binu, uhu i oktavnom pojasu. Kombinovani rezultat koristi se za analizu prostora. Audio nastaje konvolucijom svakog klipa sa njegovim zasebnim IR-om. Zbir energija prije sinteze ne može zamijeniti taj postupak.

| Četiri aktivna izvora sa četiri različita WAV-a | Faza 0 | Faza 1 |
|---|---:|---:|
| ExecuteAcousticSimulation | jedan poziv sa 4N | četiri poziva po N |
| PlayAcousticResponse | četiri poziva po N | 0 |
| Ukupno za N = 50.000 | 400.000 | 200.000 |

Brojači su provjereni u testovima za svaki ID i njihov zbir, a benchmark prekida rad ako emitovani broj odstupa od S × N. U starom toku 400.000 je izračunato iz poziva u kodu i parametara Faze 0. Dva izvora s istim WAV-om dijele dekodirani PCM, ali i dalje imaju dva odziva. Svi dostupni klipovi kreću od početka. Impulse isključuje peakNormalize. Konvolucija i sabiranje zadržavaju linearni nivo, a postojeća PCM konverzija primjenjuje zajedničko slabljenje po potrebi. Pri četverostrukoj snazi na istoj poziciji direktni IR ima dvostruku amplitudu.

### Backend i geometrija

TraceSources kopira Settings i mijenja samo randomSeed vezujući ga za ID. Prvi ID 1 zadržava polazni seed. Indeks u svakom singleton pozivu je nula. ID ostaje isti pri solo pozivu, brisanju ili promjeni redoslijeda drugih emitera. Realizacija Monte Carlo putanja može se razlikovati od starog višestrukog Run poziva. Zbog toga je precizna referenca za zbir zbir uparenih pojedinačnih odziva. Deterministički direktni rezultat se dodatno poredi sa starim Run za sve izvore odjednom.

Zadržani su Serial, SSE2, AVX2, OpenMP sa sva tri CPU kernela i CUDA. Nema novog preusmjeravanja na Serial. Izbor zavisi od postojećeg ResolveExecutionBackend i hardverskih mogućnosti. U UI-u ista instanca Simulator koristi isti BVH dok se ne promijene ulazni podaci geometrije, matrice ili ID materijala. Listener i emiteri nisu dio tog ključa. Test dodatno provjerava nepromijenjenu reviziju BVH tokom ponovljenih prolaza.

**CUDA granica**. Ostaju referentni i optimizovani režim, cache scene, reuse buffera, trim i izbor direct/BVH. Svaki izvor proizvodi odvojeni rezultat kroz postojeći GPU poziv. Trenutno svaki takav poziv zasebno čeka završetak i prenosi podatke. LastCudaTimings opisuje posljednji poziv, dok UI vrijeme obuhvata sve izvore i spajanje. CPU obrađuje transmisiju kroz zid uz T/p, stanje unutar zida i exp(−μd). CUDA pakuje samo reflektovani dio i scattering, nema putanju kroz zid, odgovarajuće brojače i peto RNG izvlačenje na odbijanju. HeadTransmission opisuje sjenu glave. Deterministički direktni Omni se dodaje na CPU-u i prepreka ga blokira. Numeričke razlike mogu poticati i od FP32 atomika, SIMD matematike i redoslijeda RNG. Novi GPU test koristi nepropusne zidove i jedno odbijanje. Paritet transmisije ostaje Faza 5.

## Mjerenja prije i poslije

Windows, Intel Core i5-1035G1, MinGW UCRT g++ 16.2, Release -O3 -DNDEBUG, Serial, seed 42, direktni zvuk i debug uključeni. Scena kao u Fazi 0 je difuzna soba 10 × 3 × 8 m sa 12 trouglova, A = 0,2, scattering = 1, T = 0. Transmisija je uključena u postavkama. Prolazak kroz zid testira zaseban fixture. Po izvoru je emitovano 50.000 zraka s najviše 50 odbijanja. Odziv ima 96.000 binova po uhu na 48 kHz. Korištene su iste pozicije i klipovi kao u scripts/phase0.cpp. Ovo je kontrolni CPU benchmark, a ne mjera performansi namještene Shoebox scene.

Faza 0 je jedan izmjeren prolaz po kombinaciji. Faza 1 koristi jedno zagrijavanje po kombinaciji (iteration = 0 u CSV-u, isključeno iz statistike) i aritmetičku sredinu tri naredna prolaza. Za vrijeme zagrijavanja je radio i build. Mjerena ponavljanja su odvojena od kompilacije i testova. Nema aplikacijskog cache hita između prolaza. OS cache i takt procesora nisu fiksirani.

**Vremena u ms.** 0 i 1 označavaju faze. Trasiranje 0 uključuje initial_ms + extra_ms. Ubrzanje je vrijeme Faze 0 podijeljeno vremenom Faze 1. Vrijednost manja od 1 označava usporenje.

| s × izvori | Trace 0 | Trace 1 | IR 0 | IR 1 | Konv. 0 | Konv. 1 | Ukupno 0 | Ukupno 1 | Ubrzanje trace | Ubrzanje ukupno |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 × 1 | 752,95 | 877,10 | 198,70 | 212,80 | 6151,77 | 5617,77 | 7146,92 | 6756,52 | 0,858× | 1,058× |
| 5 × 4 | 6660,79 | 3659,96 | 872,11 | 962,53 | 24414,50 | 23503,06 | 32014,60 | 28179,65 | 1,820× | 1,136× |
| 30 × 1 | 763,27 | 839,97 | 195,72 | 207,12 | 34164,60 | 35418,88 | 35232,10 | 36608,89 | 0,909× | 0,962× |
| 30 × 4 | 6530,04 | 3854,84 | 917,58 | 892,20 | 134283,00 | 134360,77 | 141899,00 | 139253,27 | 1,694× | 1,019× |

**Ukupna vremena u sekundama.** Razlika je novo vrijeme umanjeno za staro. Pozitivna ušteda znači bržu obradu.

| s × izvori | Prolaz 1 | Prolaz 2 | Prolaz 3 | Sredina | Razlika | Ušteda |
|---|---:|---:|---:|---:|---:|---:|
| 5 × 1 | 6,907 | 6,759 | 6,603 | 6,757 | -0,390 | 5,46% |
| 5 × 4 | 29,597 | 29,444 | 25,498 | 28,180 | -3,835 | 11,98% |
| 30 × 1 | 39,038 | 37,154 | 33,634 | 36,609 | 1,377 | -3,91% |
| 30 × 4 | 147,023 | 139,041 | 131,696 | 139,253 | -2,646 | 1,86% |

Kod četiri puna klipa broj zraka pada za 50%, a vrijeme trasiranja za 2,675 s (41,0%). Cijela priprema je kraća za 2,646 s (1,86%). Konvolucija i dalje troši oko 96,5% vremena. Razlika ukupnog vremena je manja od raspona ponavljanja pa benchmark ne potvrđuje stabilno ubrzanje cijelog procesa u svakoj sesiji. Na jednom izvoru nema duplog rada u Fazi 0. Nova verzija ima dodatni ehogram i spajanje. Trace je sporiji u oba slučaja s jednim izvorom. Za 30 s × 1 najveći dio ukupnog usporenja dolazi iz vremenske varijacije neizmijenjene konvolucije. Promjenu njene brzine ne pripisujemo novoj arhitekturi.

Benchmark mjeri TraceSources, RoomMetrics, ReadMonoWav, Impulse, Convolve, zasebno sabiranje punih buffera i PCM pripremu do gotovog memorijskog WAV-a. Zbog odvojenih mjerača reprodukuje korake miksera unutar petlje, bez UI-a i WAV cachea. Ne uključuje izgradnju BVH, grafiku, pretragu energije u UI-u, PlaySoundW ni latenciju uređaja. Dužina izlaza je ista kao u Fazi 0, 1.344.040 ili 6.144.040 bajtova.

## Rezultati provjera

| Provjera | Ishod |
|---|---|
| Release build | Uspješno izgrađeni TestApp, AcousticsStepTests, ShoeboxSourceTests, AcousticsValidationTests, AcousticsSerialBench i AuralizationDemo. |
| CTest | 3/3 prošla za 38,93 s. AcousticsStepTests 5,71 s, AcousticsValidationTests 33,05 s, ShoeboxSourceTests 0,14 s. |
| AcousticsValidationTests --backend all | Prošli Serial, SSE2, AVX2 i poređenje energije i RT60 sa milion zraka. |
| OpenMP Release | Prošao cijeli AcousticsStepTests iz izolovanog builda. Nove provjere traže četiri stvarne niti za scalar, SSE2 i AVX2. Cijeli TestApp s OpenMP nije zasebno izgrađen. |
| Benchmark | 4 zagrijavanja i 12 mjerenih slučajeva. Svih šest mjerenja sa četiri izvora vratilo je po 200.000 zraka. Svih šest s jednim izvorom vratilo je po 50.000. |
| CUDA | Dodan TestSeparatedSources u AcousticsCudaTests. Izvršavanje i provjera na Tesla T4 ostaju otvoreni. |

TestSoundSourceLifetime provjerava uvoz, brisanje, nepovratnost ID-ja, promjenu svjetala i Parallel pomak. ShoeboxSourceTests kreira stvarni objekt scene bez grafičkog konteksta, otvara sva četiri WAV-a i nakon promjene preseta provjerava izmijenjeni položaj i broj preostalih izvora.

TestSourceBackends koristi 1, 2 i 4 izvora sa 4.096 zraka po izvoru u difuznoj sobi. Provjerava pojedinačne i ukupne brojače, zbir binova, izdvajanje po nesusjednim ID-jevima, očuvanje drugih odziva pri pomjeranju, promjenu redoslijeda, solo, reviziju BVH i direktni doprinos u odnosu na stari višestruki Run. TestSourceMix provjerava vrijeme dolaska i zakon obrnutog kvadrata po uhu i pojasu, odnos snaga, zajednički i različite klipove, nejednake dužine, nedostajući signal i neispravne ID-jeve. Prošireni TestWallTransmissionAndThickness koristi istovremeno vidljiv i zaklonjen izvor. Integrisana energija svakog uha i pojasa odgovara uparenom Serial rezultatu unutar 1e−9 + 2e−4 × Eref na svih šest CPU varijanti.

## Preostala ograničenja i spremnost

- Za 2 s na 48 kHz jedan ehogram ima 6.144.000 B binova. Za četiri izvora i zbir potrebno je 30.720.000 B (oko 29,3 MiB), bez metrika, debug segmenata, zvuka i privremenih OpenMP rezultata. Novi Run može privremeno koegzistirati s prethodnim u UI-u. IR se sintetizuje po potrebi i oslobađa poslije pojedinačne konvolucije.
- Svaki poziv ponavlja pripremu radnika, a debug uzorkovanje sada može vratiti do 200 putanja po izvoru. Zajednička geometrija i backend ostaju sačuvani. Ako više izvora koristi isti WAV, odvojene konvolucije mogu koštati više od starog grupisanja. Različite putanje do iste datoteke i dalje mogu dati više zapisa u cacheu.
- Stabilnost drugih izvora testirana je za fiksni seed, isti backend i statički raspored. Kod paralelne redukcije s drugim rasporedom ili GPU atomika očekuju se male numeričke razlike. Za CPU putanje i dalje vrijedi ograničenje prepoznavanja izlaza iz punog zida opisano u Fazi 0.
- Offline režim ostaje sinhron na glavnoj niti do WinMM reprodukcije. Nema novih audio niti, kursora, kontinuirane konvolucije ili GPU budžetiranja. Nisu izvršeni slušni test, interaktivni pregled OpenGL panela ni CUDA build i izvršavanje na T4. Provjera scene pokriva njenu konfiguraciju prije učitavanja GL resursa.
- **Faza 2 može početi na CPU-u.** Za svaki ID treba uvesti zaseban glas, kursor, gain i stanje transporta. Dijeliti dekodirani klip bez dijeljenja kursora, a callback testirati lažnim uređajem, uključujući dva glasa na istom klipu. UI kolekciju i cache ne čitati direktno iz callbacka. Zadržati offline mikser kao referencu. GPU kompatibilnost novog testa ostaje nepotvrđena do T4 provjere.

## Lokalna reprodukcija

PowerShell iz korijena projekta, postojeći MinGW Makefiles build sa popunjenim build/_deps. Za prvu konfiguraciju bez lokalnih zavisnosti izostaviti FETCHCONTENT_FULLY_DISCONNECTED. Pokrenuti aplikaciju iz korijena radi relativnih putanja do assets.

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DACOUSTICS_ENABLE_OPENMP=OFF -DACOUSTICS_ENABLE_CUDA=OFF
cmake --build build --parallel 4 --target AcousticsStepTests ShoeboxSourceTests AcousticsValidationTests TestApp AcousticsSerialBench AuralizationDemo
ctest --test-dir build -C Release --output-on-failure
./build/src/AcousticsValidationTests.exe --backend all
./build/test-app/TestApp.exe
```

Izolovani OpenMP test uz već izgrađenu Release biblioteku iz prethodnih komandi. Linker uzima direktno kompajlirani objekt simulatora s OpenMP prije statičke biblioteke. Ostali objekti, uključujući AVX2/FMA, ostaju iz postojećeg builda.

```powershell
New-Item -ItemType Directory -Force build/phase1 | Out-Null
Push-Location build/src
$flags=@('-std=c++20','-O3','-DNDEBUG','-DACOUSTICS_HAS_OPENMP=1','-fopenmp','@CMakeFiles/AcousticsStepTests.dir/includes_CXX.rsp')
g++ @flags ../../src/opengl/acoustics/AcousticSimulation.cpp ../../src/opengl/acoustics/AcousticsStepTests.cpp '@CMakeFiles/AcousticsStepTests.dir/linkLibs.rsp' -o ../phase1/omp-steps.exe
Pop-Location
if ($LASTEXITCODE) { throw 'Build failed' }
./build/phase1/omp-steps.exe
```

Za kompletan OpenMP build u zasebnom direktoriju uz dostupne zavisnosti može se koristiti i sljedeća konfiguracija.

```powershell
cmake -S . -B build/omp -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DACOUSTICS_ENABLE_OPENMP=ON -DACOUSTICS_ENABLE_CUDA=OFF
cmake --build build/omp --parallel 4 --target AcousticsStepTests ShoeboxSourceTests AcousticsValidationTests TestApp
ctest --test-dir build/omp -C Release --output-on-failure
```

### Ponovljeni audio benchmark

Samo za MinGW Makefiles i iznad navedeni build sa OpenMP OFF. Benchmark koristi response fajlove iz CMake-a. Pokretanje upisuje novi CSV u build/phase1. Tokom mjerenih prolaza ne pokretati testove, drugi benchmark ili kompilaciju.

```powershell
New-Item -ItemType Directory -Force build/phase1 | Out-Null
Push-Location build/src
g++ -std=c++20 -O3 -DNDEBUG '@CMakeFiles/AcousticsStepTests.dir/includes_CXX.rsp' ../../scripts/phase1.cpp '@CMakeFiles/AcousticsStepTests.dir/linkLibs.rsp' -o ../phase1/profile.exe
Pop-Location
if ($LASTEXITCODE) { throw 'Build failed' }
./build/phase1/profile.exe
Import-Csv build/phase1/results.csv | Where-Object { $_.iteration -ne '0' } | Format-Table
```

### Buduća provjera na Colabu, Tesla T4

Sljedeće komande nisu izvršene lokalno. Potreban je Toolkit 13 prema postojećoj CMake konfiguraciji, kompatibilan host compiler, zavisnosti projekta i NVIDIA uređaj. Iz direktorija repozitorija u Bash sesiji pokrenuti

```bash
nvidia-smi
nvcc --version
cmake -S . -B build-t4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DACOUSTICS_ENABLE_CUDA=ON -DACOUSTICS_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)"
cmake --build build-t4 --parallel 2 --target AcousticsCudaTests AcousticsValidationTests ShoeboxSourceTests
./build-t4/src/AcousticsCudaTests
./build-t4/src/AcousticsValidationTests --backend cuda
./build-t4/src/AcousticsValidationTests --backend cuda-optimized
./build-t4/test-app/ShoeboxSourceTests
```

Ako neki raniji CUDA test prijavi odstupanje, sačuvati izlaz i provjeriti da li koristi T > 0 ili više stohastičkih odbijanja. Ne pripisivati rezultat novoj provjeri bez odvojenog pregleda.
