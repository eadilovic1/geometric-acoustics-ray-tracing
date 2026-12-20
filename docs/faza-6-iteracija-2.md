# Faza 6 · druga CUDA iteracija

## Šta je izmjereno

Jedina stvarna GPU mjerenja su iz [prvog T4 testa](baseline-t4/PRS-CUDA-results.zip), SHA-256 AD507724505032CAEBC61852E6E872A7A6A2E1362050ED711C8FCC781463DA54. Izvorni paket D48FC8DBBCEB0BB86B66D7A99A7380136E578668A60ADE3C37F63CE7E2F0F298 odgovara zapisu iz arhive. Tesla T4, sm_75, Toolkit 13.0. AcousticsCudaTests i validacije all, cuda, cuda-optimized prošle su na toj verziji. Pregledano je 213.047 frame redova, 496 ažuriranja, 600 redova kretanja i 14 konfiguracija. [Matrica](baseline-t4/faza-6-gpu-realtime.csv) i [sažetak](baseline-t4/summary.json) ostaju odvojeni od nove iteracije.

Puna scena ima 49.944 trougla. Četiri izvora emituju po 2.048 zraka. Vremena u tabeli su u ms.

| Režim | Uzorci | Prosjek | Medijan | P95 | P99 | Max | >1 ms | GPU po odzivu | Frameova |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive | 12.288 | 1,152 | 1,101 | 1,655 | 2,247 | 2,30442 | 7.817 (63,61%) | 73,730 | 64 |
| whole | 60 | 2,021 | 1,957 | 2,253 | 2,386 | 2,395 | 60 (100%) | 8,085 | 4 |
| wave | — | — | — | — | — | — | čeka T4 | — | — |

Stari model izostavlja ostatak zadnjeg framea. Zato su 0,948 i 18,148 Hz procjene latencije do završetka. Kontinuirano trošenje jednog kredita po frameu ograničava ih na 0,9375 i 15 Hz pri 60 FPS. Novi sažetak uzima manju vrijednost između tog limita i procjene iz vremena radne niti. Kretanje u prvom testu dalo je 9 ažuriranja za 9,983 s (0,901 Hz), završnu starost 1.550 ms i 583 prekoračenja u 594 aktivna intervala. Hladni skup svih konfiguracija imao je 2.831 prekoračenje u 4.251 redu. Maksimalni prijavljeni relativni L1 provjerenih poza bio je 3,21 × 10⁻⁸.

## Uzrok i granice dokaza

| Grupa | Broj | GPU | Kernel | D2H | Predaja CPU |
|---|---:|---:|---:|---:|---:|
| adaptive bez završnog prenosa | 11.520 | 1,1177 | 1,1093 | 0,0020 | 0,0145 |
| adaptive završni | 768 | 1,6672 | 1,2429 | 0,4201 | 0,0433 |
| whole | 60 | 2,0212 | 1,5552 | 0,4205 | 0,0788 |

- CudaFrames.cpp, Frames::Step i CudaTrace.cu, LaunchTrace pokreću po jedan izvor. Svih 128 zraka stane u jedan blok od četiri warpa na jednom od 40 SM-ova. Sa 2.048 zraka ima 16 blokova. Šesnaest puta više rada traje oko 1,40 puta duže u kernelu. Cijelo ažuriranje koristi oko 9,12 puta manje GPU vremena u whole, ali svaki interval probija budžet. Iz podataka se vidi nedostatak paralelnih blokova. Stvarna occupancy, zastoji memorije i raspored registara nisu izmjereni.
- Najduža putanja zadržava blok. Razlikuju se dubina obilaska BVH, difuzne i zrcalne grane, rulet i izlazak iz materijala. Limit od 50 bounce operacija nije limit od 50 segmenata. U lokalnom serijskom izvršenju logike kernela za pozu t=0 bilo je 98.214 segmenata, 86.505 površinskih pogodaka i 10.256 transmisija na 8.192 zrake. Nakon 25 segmenata ostala je 851 aktivna zraka. To objašnjava potrebu za kontrolom dugih putanja. Pojedinačni trošak transmisije nije izolovan.
- CudaPrimitives.cuh, IntersectClosest koristi dinamički indeksiran stek. Sa 64 indeksa to je 256 bajtova po niti u izvornom kodu. Moguća lokalna memorija i spillovi traže provjeru ptxas izvještaja u build.log. Novi stek od 32 indeksa koristi se samo za dubinu do 30. Puna scena ima dubinu 25. Dublje stablo zadržava 64 i provjeru prekoračenja.
- H2D i reset nezavršnih koraka prosječno su 0,0024 i 0,0040 ms. CudaScene.cpp zadržava geometriju i materijale po reviziji. CudaBackend.cpp već ima zasebnu monolitnu putanju s ponovnom upotrebom memorije. Uočena uska grla ne opravdavaju promjenu offline implementacije.
- CUDA događaji mjere interval u privatnom streamu, uključujući moguće praznine između predaja. CPU submit se ne sabira još jednom. Hladni upload se obračunava posebno i ulazi u GPU iznos prvog koraka. Alokacije, transpozicija na CPU-u i čekanje vidljivi su kroz worker i e2e. Iz jednog snimka nvidia-smi ne može se dokazati pad takta. Novi clocks.csv uzorkuje stanje svakih 250 ms, što nije profil svakog kernela.
- Atomska sabiranja energije ostaju po uhu, pojasu i vremenu. Sudari i cijena atomika nisu izmjereni. Dodatna redukcija i kompaktiranje bi tražili premještanje stanja ili indeksa. Za odluku koristiti alive, segments, hits, tx i kernel_ms. Simple scena već ima 0/960 prekoračenja, povezana 26/689, a puna čak sa samo 512 zraka po izvoru 231/240. Smanjenje broja zraka ne rješava dugo trajanje jednog bloka.

## Izmjene i invarijante

- CudaTrace.h i CudaTrace.cu, Advance (192), WaveKernel (283), LaunchWave (369). TraceKernel ostaje referenca. Dijele ista pravila RNG, energije, ruleta, refleksije i Beer–Lambert transmisije. WaveState čuva zraku, sedam energija, pređenu udaljenost, RNG, materijal zida i bounce. Prekinuti ulazak u zid nastavlja se izlaskom. Završene zrake imaju oznaku InvalidIndex. Wave prikuplja samo brojače potrebne za kontrolu i mjerenje.
- CudaFrames.h i CudaFrames.cpp, Begin (67), Wave (121), Step (222). Stabilni ID određuje seed, lokalni indeks određuje uzorak. Svaki izvor zadržava vlastiti stereo ehogram. PackEmitter dijeli snagu sa N samo pri emisiji. Jedan grid od 8.192 niti ima 128, 64 ili 32 bloka pri veličinama 64, 128 i 256. Svi izvori napreduju za isti limit segmenata. Početni limit je 6, raspon 1–16, cilj 0,70 ms sa ograničenim rastom. Prvi korak obučava početni limit sljedeće poze. Rep putanja ima vlastitu adaptaciju. Jedan segment još može probiti budžet.
- CudaScene.h/.cpp čuvaju dubinu pri izgradnji DeviceGeometry. Buffere zraka, emitera i ehograma zadržavamo do povećanja kapaciteta. Reset energije ide jednom po pozi. Svaki aktivni korak čita male brojače. Potpuni D2H koristi pinned memoriju i cudaMemcpyAsync za po jedan izvor u zasebnom frameu. Svaki prenosi 2 × 7 × 96.000 floatova, odnosno 5.376.000 bajtova. Četiri takva framea troše 66,7 ms kredita pri 60 FPS. Za 4 Hz ostaje najviše 11 računskih koraka u prosjeku. Sparse format i promjena rezolucije nisu uvedeni.
- LiveSpace.cpp, traceCuda (298) koristi Wave, sa jednom nepromjenjivom pozom i jednim kreditom po reviziji. Promjena modela, backenda ili identiteta prekida akumulaciju, a granica starosti je 2 s. Kretanje unutar tog roka može proizvesti zaostajanje. Objavljuje se samo kompletan skup. Parcijalna suma prvih segmenata sistematski izostavlja kasne refleksije i ne može se korigovati jednim faktorom. Direktna komponenta ostaje zasebna.
- AcousticsCudaTests.cpp, TestFrameOwnership provjerava prekid, ponovno korištenje, slotove 0 i 6 i bilateralnu energiju. AcousticsFrameBench.cpp, run, compare i liveTest provjeravaju broj emisija, završetak, konačnost energije, odziv prema monolitnom pokretanju po uhu, izvoru, vremenu i pojasu na odabranim pozama. Prag je L1 ≤ 1e-9 + 2e-4 × energija. RT60 može biti NA pri nedovoljnom opadanju. src/CMakeLists.txt uključuje ptxas statistiku. scripts/prepare-colab.py dodaje raniji sažetak za grafikon.

## Provjera i nastavak

Release bez CUDA i bez OpenMP u glavnom buildu. CTest 6/6 za 46,43 s (StreamingTests, LiveAudioTests, AcousticsStepTests, AcousticsValidationTests, LiveSpaceTests, ShoeboxSourceTests). Dodatni --backend all i ranije izgrađeni live-omp.exe prošli su. Lokalni host adapter za CUDA pozive prošao je logičke testove i poređenje za punu pozu t=0, L1=0. Adapter serijski izvršava niti i ne provjerava NVCC, stvarne atomike, simultanost ili performanse. Audio engine, FFT, WinMM i CPU putanje nisu mijenjani. Desetominutni WinMM nije ponavljan.

~~~powershell
cmake --build build --target AcousticsStepTests AcousticsValidationTests --parallel 4
ctest --test-dir build -C Release --output-on-failure
./build/src/AcousticsValidationTests.exe --backend all
./build/live-omp.exe
python scripts/prepare-colab.py
Get-FileHash build/PRS-Realtime.zip
~~~

U Colabu otvoriti notebooks/PRS_CUDA_Iteration2.ipynb, odabrati T4 i Run all. Ostaviti REPO prazan, FULL=False i učitati build/PRS-Realtime.zip. Notebook provjerava arhitekturu i kompajlira Release, izvršava četiri funkcionalne provjere, mikrotestove 128/512/2048, adaptive/whole i wave 64/128/256, zatim 600 frameova kretanja. Quick ima po jednu hladnu i zagrijavajuću pozu i 3 × 12 mjerenih poza po konfiguraciji. Bez novog argumenta AcousticsFrameBench i dalje ima prethodnu matricu Step.

Ako wave 128 ima prosjek <0,8 ms, P95 <1 ms i oba pokazatelja ≥4 Hz, u zadnjoj ćeliji uključiti FULL i pokrenuti samo tu ćeliju. Full varira scene, broj izvora i zraka te limit 12/25/50/75 uz nepromijenjen osnovni test. Više zraka smanjuje varijansu uzorkovanja, dok niži limit može izgubiti kasnu energiju. Uporediti energiju, RT60 i trošak po ažuriranju pri jednakim pozama. L1 prema istom limitu potvrđuje paritet, ne jednakost kvaliteta različitih limita.

Preuzeti PRS-CUDA-iteration2.zip. Sačuvati build.log, clocks.csv, frames.csv, updates.csv, phases.csv, cold.csv, overruns.csv, summary.csv, grafikone i quick/motion.*. Rep -1 je hladan, 0 zagrijavanje. Slot 4294967295 označava zajedničko računanje, batch samo novoemitovane zrake. Pregledati P99, maksimum i sva prekoračenja uključujući hladni start odvojeno. Strogi budžet traži nula prekoračenja. Novi T4 rezultat, izvršavanje uz renderer i subjektivna audio provjera ostaju otvoreni.
