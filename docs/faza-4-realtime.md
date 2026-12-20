# Faza 4 | Interaktivna geometrijska akustika

## Demonstracija na Windowsu

Pokrenuti iz korijena, s priključenim slušalicama i malom sistemskom glasnoćom.

1. Otvoriti TestApp. Prva scena (1) je **Coupled Rooms Acoustics**. U Acoustics odabrati **Real-Time Acoustics**, uključiti **Loop** i **Follow camera (Live tracking)**. Početi s Auto, 2048 zraka po izvoru, ciljnih 8 Hz, 35 ms prelaza i 7,5 cm radijusa prihvata zraka. Pritisnuti **Start Real-Time** jednom. P i Run Simulation pripadaju offline režimu.
2. **F2** uključuje FirstPerson, **F1** FreeFly. Tab ili desni klik za miš, WASD za hodanje, Shift za ubrzanje. Start je oko x = −1,6 m. Okrenuti se prema otvoru i proći kroz njega prema pozitivnom X, uz z oko nule. Pregrada zauzima x od 0 do 0,2 m, otvor je širok 2,2 m i visok 2,4 m. Kontroler nema kolizije pa je moguće proći i kroz zid.
3. Vratiti miš u UI. U listi izvora uključiti Solo za Doorway Omni (Ljubi se istok i zapad), okrenuti se za 180°, uporediti položaj kod vrata i iza pregrade. Isključiti Solo, provjeriti Kitchen Corner (Mjerkam te), Center Omni (Romanija) i Corner Spot (Zastave). Uz markere su ID i ime WAV-a. Promijeniti Position, za Spot i Direction, ili uključiti **Move along Z (+/- 0.6 m)** na jednom izvoru. Klip se pritom ne otvara ponovo.
4. **Live diagnostics** prikazuje udaljenosti, vrhove L/R prije korisničkih kontrola, reviziju i starost IR-a u DSP-u, vrijeme od objave, trajanje trasiranja i pripreme, callback i DSP, broj glasova, backenda, zraka, BVH izgradnji, transmisija i grešaka. Provjeriti Pause/Resume, Stop i ponovno pokretanje. Promjena scene na MaterialRooms (2) zaustavlja sesiju. Offline Simulation zadržava postojeću simulaciju, grafove i izvoz.

## Arhitektura i status implementacije

```text
GUI / kamera / izvori ── Session::Sync ── WAV radnik ── PCM po SourceId ─┐
       │                                                                │
       └─ Snapshot(revizija, model, uši, izvori)                         │
              │                                                         │
         directLoop + BVH ───────────── kašnjenja i 7 pojačanja po uhu ─┤
              └─ traceLoop ── L/R ehogrami ── prepareLoop ── banke IR ──┤
                                                                        ▼
      waveOut ← Playout::Callback ← SPSC red ← Mixer::Render + Voice::render
```

| Područje | Implementirano | Granica |
|---|---|---|
| 2.1–2.3 | [Audio engine](faza-2-audio-engine.md), zasebni kursori i kontrole, asinhroni WAV, dvije banke po slotu, zajednički limiter, offline i live UI | Osam istovremenih slotova, WinMM na Windowsu. Klipovi su u RAM-u. Asinhrono učitavanje može pomjeriti početak pojedine pjesme za nekoliko blokova. |
| 3.1–3.3 | [FDL i mjerenja](faza-3-streaming-fft.md), uniformni overlap-save i istorija po glasu, planovi izvan DSP petlje | Pri prelazu se čitaju oba filtera s istim ulaznim spektrom. Jedna IFFT po uhu i filteru. |
| 4.1 | RendererUI::Draw ažurira kameru i izvan otvorenog panela. UpdateLive predaje najnoviji snapshot. Svaka međufaza drži najviše jedan zahtjev na čekanju. | Identitet modela i ID izvora provjeravaju se pri objavi. Starija poza istog modela može završiti da stalno kretanje ne bi zaustavilo objave. |
| 4.2–4.3 | Receiver::FollowCamera, položaji ušiju, ComputeDirect i DepositDirectSound za vidljivost, udaljenost, apsorpciju zraka i sjenu glave. Cone koristi ugaonu težinu. Pokret izvora ne mijenja ID. | Nema izmjerenog HRTF-a. Parallel ostaje na trasiranju. Direktna vidljivost kroz prepreku daje nulu, energija kroz materijal dolazi iz trasiranih putanja. |
| 4.4 | Dvije banke po glasu. Potvrda preuzimanja tek nakon linearnog prelaza 20–50 ms. Ista istorija pokreće prethodni i novi filter. Direktna kašnjenja i pojačanja interpoliraju se tokom bloka. | Bez subjektivne ocjene klikova. Pri velikom skoku položaja promjena kašnjenja može promijeniti visinu tona. |
| 4.5 | Nezavisan direktni radnik i cilj 1–20 Hz za refleksije i transmisiju, 512–16384 zraka. Serial, SSE2, AVX2, opcioni OpenMP. | Rane i kasne refleksije trenutno se računaju zajedno. Veći broj zraka povećava starost rezultata. Offline ostaje dostupan sa 50.000 zraka i višim postavkama. |
| 4.6 | Shoebox, četiri puna WAV-a, oznake i dijagnostika. Model kešira ID mreže, podmrežu, matricu, materijal i reviziju biblioteke. | Po promjeni modela CPU ekstrakcija iz RenderItem objekata ostaje na glavnoj niti. BVH, trasiranje i sinteza rade van nje. |

### Model zvuka

Space::Submit forsira transmisiju i 2 s odziva. Settings::externalDirect (podrazumijevano false) u live režimu izostavlja deterministički direktni doprinos i prijem na prvom segmentu za Omni i Cone. Time se direktni put čuje samo jednom. Za svaki ID Simulator::Run koristi zaseban seed, isti BVH i najviše 50 odbijanja. Sferni prihvat od 7,5 cm poboljšava broj pogodaka pri malom broju zraka na račun prostorne preciznosti. Centri ušiju i radijus sjene glave se ne pomjeraju. Rijetki pogoci ipak mogu proizvesti šum ili nestabilnu boju odziva.

Synthesis::make pobuđuje jedinične oktavne Butterworth kernele od 2048 uzoraka sa ±√energija po binu, pojasu i uhu. Znak je ponovljiv za isti ID. Izostavlja se samo nulti kraj nakon posljednjeg kernela. Ova sinteza se razlikuje od offline šuma. Numerički paritet Faze 3 vrijedi za iste ulazne IR-ove. Direktni put koristi frakcijsko kašnjenje do približno 117 m i šest komplementarnih razdjelnika za sedam pojaseva. Zajednički faktor 16 za sve glasove prethodi kontrolama miksa. Nema pojedinačne normalizacije.

## Release i reprodukcija mjerenja

PowerShell, MinGW, postojeći build s već dostupnim zavisnostima. Za prvo preuzimanje izostaviti FETCHCONTENT_FULLY_DISCONNECTED.

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DACOUSTICS_ENABLE_OPENMP=OFF -DACOUSTICS_ENABLE_CUDA=OFF
cmake --build build --target LiveSpaceTests StreamingTests LiveAudioTests AcousticsStepTests AcousticsValidationTests ShoeboxSourceTests TestApp AcousticsSerialBench AuralizationDemo --parallel 4
ctest --test-dir build -C Release --output-on-failure
./build/src/AcousticsValidationTests.exe --backend all
./build/src/AcousticsSerialBench.exe --variant all --rays 50000 --warmup 1 --repeats 3 --no-audio --direct-sound
./build/src/LiveAudioTests.exe --device
./build/test-app/LiveSpaceTests.exe --geometry 600
./build/test-app/LiveSpaceTests.exe --device-geometry 600
./build/test-app/LiveSpaceTests.exe 600 | Tee-Object build/live600.log
./build/test-app/TestApp.exe
```

Za OpenMP u cijeloj aplikaciji ponoviti konfiguraciju s -DACOUSTICS_ENABLE_OPENMP=ON i build. Za izolovanu regresiju bez promjene postavki zajedničkog builda korišteni su MinGW response fajlovi.

```powershell
Push-Location build/src
$inc='@CMakeFiles/AcousticsStepTests.dir/includes_CXX.rsp'
$libs='@CMakeFiles/AcousticsStepTests.dir/linkLibs.rsp'
g++ -std=c++20 -O3 -DNDEBUG $inc ../../scripts/phase1-trace.cpp $libs -o ../tracecompare.exe
g++ -std=c++20 -O3 -DNDEBUG $inc ../../scripts/phase0-camera.cpp $libs -o ../live-camera.exe
g++ -std=c++20 -O3 -DNDEBUG -DACOUSTICS_HAS_OPENMP=1 -fopenmp $inc ../../src/opengl/acoustics/AcousticSimulation.cpp ../../src/opengl/acoustics/AcousticsStepTests.cpp $libs -o ../live-omp.exe
Pop-Location
./build/live-camera.exe
./build/live-omp.exe
./build/tracecompare.exe
```

## Izmjene u fazama 2–4

- src/include/acoustics i src/opengl/acoustics imaju nove parove LiveAudio, StreamingFFT i LiveSpace (.h/.cpp), te LiveAudioTests.cpp i StreamingTests.cpp. SoundSources.h dobija kontrole glasa, SourceResponses.h optimizuje TraceSources za jedan izvor. AcousticSimulation.h, AcousticSimulation.cpp i AcousticSimulationAVX2.cpp odvajaju direktni put.
- src/include/ui/RendererUI.h i src/opengl/ui/RendererUI.cpp uvode UpdateLive, StopLive, kontrole u DrawTabAcoustics i oznake u DrawViewport.
- test-app/src dodaje LiveSpaceTests.cpp i HeadlessGeometry u ShoeboxAcousticsScene i MaterialRoomsScene (.cpp/.h). src/CMakeLists.txt i test-app/CMakeLists.txt registruju ciljeve i testove. scripts/phase1-trace.cpp izoluje trošak struktura.
- docs/faza-2-audio-engine, docs/faza-3-streaming-fft i docs/faza-4-realtime imaju zaseban Markdown i CSV. Dodatni niz je docs/faza-4-trace.csv.

## Faze 5 i 6

CPU arhitektura ima mjesto za CUDA u traceLoop. Space::Submit zasad odbija CUDA. Na T4 provjeriti novi raspored Settings, izostavljanje prvog segmenta za Omni/Cone, transmisiju i debljinu kroz oba smjera, RNG po ID-u, per-source ehograme i paritet L/R svih sedam pojaseva. Prenijeti i keširati model prema reviziji, koristiti ograničen broj poslova u letu i GPU događaje za gotove rezultate. Tek zatim mjeriti GPU vrijeme po frameu uz renderer, uključujući transfere. Cilj 1 ms nije potvrđen.

## Rezultati validacije

Release MinGW, Intel Core i5-1035G1. TestApp, AuralizationDemo i svi navedeni ciljevi su izgrađeni. CTest je prošao 6/6 za 64,29 s u prvoj provjeri i 52,41 s nakon optimizacije.

| Provjera | Nalaz |
|---|---|
| 2.4 LiveAudioTests | Prošao za 0,29 s. Posebni --device u finalnoj verziji dva puta otvorio i zatvorio WinMM, 49.152 i 49.152 uzorka na četvrtom kursoru prije nastavka, 0 underruna i 0 kašnjenja. Utišani izlaz. |
| 3.4–3.5 StreamingTests | Prošao za 1,00 s, uključujući očuvanje istorije pri zamjeni filtera. Mjerenja i ograničenja statičkog DSP testa su u Fazi 3. |
| Regresija izvora | ShoeboxSourceTests 0,17 s. AcousticsStepTests 7,22 s. Dodatni izolovani OpenMP izvršni fajl prošao, uključujući energiju dva izvora kroz zid po uhu i pojasu za scalar, SSE2 i AVX2. OpenMP GUI nije zasebno testiran. |
| Regresija fizike | AcousticsValidationTests 39,03 s. Dodatno --backend all prošao za Serial, SSE2 i AVX2, uključujući paritet RT60 i energije na milion zraka. Na 128.000 zraka i osam ponavljanja srednji RT60 je 0,6690 / 0,6933 / 0,6929 s, jednako Fazi 0 na četiri decimale. |
| Kamera | phase0-camera prošao za F1, F2 i F3 s pomakom od 0,20 m, rotacijom i praćenjem odgovarajuće tačke. |
| A–D LiveSpaceTests | 4,65 s za kompletan kratki test. Jači direktni signal izbliza, zamjena bližeg uha i ITD-a pri okretanju, vidljivost kroz vrata i zaklon iza pregrade, suprotne promjene dva izvora pri prelasku. Rotacija Cone mijenja direktni signal. Četiri glasa imaju signal, nove revizije i kontinuirane kursore. |
| E materijali | Na istom volumenu zamjena potpuno reflektujućeg materijala propusnim uklanja refleksiju i daje energiju s druge strane, na sva tri CPU backenda. U MaterialRooms integrisana energija prvog pojasa lijevo 0 bez transmisije, 0 iz Default prema Concrete i 3,749e−6 obratno. Asimetrija je postojeće svojstvo ulazne plohe. Zamjena modela u kratkoj putanji izaziva tačno drugu izgradnju BVH-a. |
| Geometrija | --geometry 10 prošao u nevidljivom GLFW kontekstu. Iz 44 objekta izvučena su 49.944 trougla. Za svih 110 trouglova arhitekture i sofe nađen je odgovarajući materijal i sva tri vrha unutar 10⁻⁵ m. Dodatni uvezeni modeli su uključeni. Nije provjeren svaki piksel rendera. Prvi pokušaj je greškom mjerio rok inicijalizacije radnika od prije učitavanja scene. Sada taj rok počinje predajom prvog snapshota. |

### F. Kontinuirano kretanje

Prvi [desetominutni test](faza-4-realtime-initial.csv) koristio je proceduralnu scenu od 110 trouglova, prije završne integracije UI-a, s redom od tri bloka. Za 600,024 s i 27.969 callbacka izmjereno je 17 prekoračenja DSP perioda, maksimalno 155,912 ms. Između 570. i 580. sekunde red se dvaput ispraznio. Test je vratio kod 3. Izlazni callback je oba puta predao tišinu. Njegovo trajanje samo po sebi nije dovoljan pokazatelj stabilnosti.

Ponovljena provjera koristi povišeni prioritet DSP niti, period tajmera 1 ms i četiri mjesta u redu. Komanda za [finalni CSV](faza-4-realtime.csv) je `./build/test-app/LiveSpaceTests.exe --geometry 600`. Režim bez --geometry koristi samo proceduralni podskup. U finalnom testu otvoren je skriveni GL kontekst i učitana puna scena bez renderovanja svakog framea. Tokom dijela testa paralelno su se izvršavale CPU validacije. Test koristi Auto (AVX2), 4 × 2048 zraka, 8 Hz cilj, 35 ms prelaz i pune WAV-ove u petlji. Slušalac prati x = 3 sin(0,4t) kroz otvor i rotira se, prvi izvor prati z = 0,6 sin(1,2t).

Test poziva izlaz u stvarnom vremenu prema satu OS-a. Ako raspoređivanje zakasni, sat se usklađuje bez naknadnog rafala poziva. callback_late mjeri trajanje preuzimanja bloka. dsp_late broji sve prekoračene periode proizvodnje. U prva dva testa dsp_max_us je uzorkovani maksimum. Starost je vrijeme od snimanja poze do obrade u DSP-u, prije čekanja u izlaznom redu. trace_ms i ir_fft_ms su posljednji završeni poslovi u trenutku uzorkovanja svakih deset sekundi. updates broji serije s najmanje jednom objavom, direct broj obrađenih poza. Prvi nenulti blok uključuje ekstrakciju, sinhrono učitavanje četiri WAV-a, BVH i punjenje reda. GUI koristi asinhrono učitavanje. Mjerenje ne obuhvata hardverski izlaz, vrijeme do početka svakog pojedinog glasa ni subjektivni kvalitet na slušalicama.

### Dijagnoza konkurencije i izmjene

[Prvi test pune scene](faza-4-realtime-before.csv) završio je kodom 3. Uz četiri mjesta u redu, timer od 1 ms i obični povišeni prioritet došlo je do osam pražnjenja između 280. i 290. sekunde i još osam između 510. i 520. sekunde. Za 600,008 s bilo je 27.856 poziva, 10 prekoračenja DSP perioda i 0 prekoračenja trajanja izlaznog callbacka. Najduži zabilježeni DSP bio je 238,433 ms. To je 11,2 perioda, dok četiri spremna bloka pokrivaju do 85,33 ms. Drugi incident se vremenski poklopio sa zasebnom kompilacijom. To nije dokaz uzroka prvog incidenta. U starom testu maksimum DSP-a se čitao s posljednjeg bloka pa su propušteni pojedinačni skokovi. Starost IR-a je dostigla 1262 ms.

- Mixer nema zajednički mutex sa simulacijom. Radnici ipak dijele jezgre, RAM i memorijsku propusnost. Trace i priprema mogu raditi istovremeno, naročito kada trajanje prelazi ciljani period. Vremena uključuju zaustavljanja niti od strane OS-a. Bez sistemskog snimka raspoređivanja i page faultova ne možemo utvrditi koliki dio jednog skoka pripada preotimanju procesora, memoriji ili DSP instrukcijama.
- Za četiri izvora samo L/R ehogrami zauzimaju 4 × 2 × 96.000 × 32 = 24.576.000 bajtova po seriji. Pri osam serija u sekundi to je do 196,6 MB/s zahtjeva za novu memoriju prije sinteze. Sada se završeni Batch vraća radniku kao spare. Simulator::Run i dalje briše sadržaj prije upisa. Moguća je dodatna alokacija pri preklapanju poslova. Broj poslova je ograničen.
- Synthesis::make ponovo koristi stereo radni buffer. Plan::PrepareInto upisuje spektre direktno u slobodnu banku, zadržava alokacije do najvećeg broja particija i mijenja aktivni broj particija. Kada obje banke učestvuju u prelazu, taj glas preskače novu pripremu do oslobađanja banke. Nema dodjele niti uništavanja tih nizova u DSP niti. Snapshot i mali pomoćni objekti i dalje se alociraju izvan audio puta.
- AudioScheduling traži Windows MMCSS Pro Audio za proizvođača i nit uređaja, uz povrat na povišeni prioritet ako registracija nije dostupna. traceLoop i prepareLoop koriste BELOW_NORMAL. Direktna nit ostaje normalnog prioriteta. Red ostaje na četiri mjesta. Nisu skraćeni odzivi, promijenjen broj zraka ni isključene transmisije ili refleksije.
- Finalni dsp_max_us obuhvata svaki završeni DSP blok. producer_gap_max_us mjeri najveći razmak između predaja blokova, uključujući čekanje na pun red. consumer_gap_max_us obuhvata i čekanje na buđenje testne niti. Zato se ti razmaci moraju razlikovati od trajanja samog preuzimanja podataka. mmcss označava uspješnu registraciju DSP niti.

### Kontrola Faze 1

[Upareni test](faza-4-trace.csv) koristi istu sobu, seed, 50.000 zraka i direktni zvuk kao scripts/phase1.cpp, jedan krug zagrijavanja pa 12 mjerenih krugova s rotacijom redoslijeda. Svaki poziv mora emitovati 50.000 zraka i dati identične binove oba uha. Rezultati su u ms.

| mode | putanja | prosjek | medijan | standardna devijacija |
|---|---|---:|---:|---:|
| 0 | Simulator::Run bez razdvajanja | 1055,20 | 995,91 | 191,79 |
| 1 | Faza 1 sa Clear i MergeFrom | 1043,63 | 1016,53 | 133,73 |
| 2 | TraceSources s kopiranjem jedinog odgovora | 1040,74 | 994,26 | 146,47 |

U mode 1 direktno mjereni trošak struktura i spajanja je 3,52 ms u prosjeku, oko 0,34%. Nule za structure_ms drugih putanja znače da taj dio nije odvojeno mjeren. Rezultati ne potvrđuju sistematsku regresiju od 10–16% zbog novih struktura. Jedan izvor sada direktno predaje debug putanje i kopira ehogram bez prethodnog nuliranja i sabiranja. Razlika od oko 0,28% srednjih vremena između 1 i 2 je manja od varijabilnosti. Ne zaključujemo da je time ubrzano samo trasiranje.

Zasebni AcousticsSerialBench s jednim zagrijavanjem i tri mjerenja za 50.000 zraka, bez zvuka, dao je sljedeće sredine u ms.

| Backend | Faza 0 | Ponovljeno | Medijan sada |
|---|---:|---:|---:|
| Serial | 841,66 | 860,23 | 834,33 |
| SSE2 | 439,67 | 394,37 | 386,65 |
| AVX2 | 137,22 | 142,19 | 142,00 |

Brzina AVX2 je ovdje 6,05× prema serijskom izvršavanju. Razlike zasebnih pokretanja uključuju opterećenje računara i različite RNG putanje. Ove brojke ne mjere kašnjenje zvuka.

### Rezultat nakon optimizacije

| Ista puna geometrija, 4 × 2048 zraka, red 4 | Prije | Poslije |
|---|---:|---:|
| Vrijeme testa (s) | 600,008 | 600,001 |
| Broj simuliranih callbacka | 27.856 | 28.032 |
| Pražnjenja reda | 16 | 0 |
| Trajanje callbacka, prosjek / max (µs) | 4,198 / 10.731 | 3,013 / 2.423 |
| Prekoračenja trajanja callbacka | 0 | 0 |
| Prekoračenja DSP perioda | 10 | 0 |
| Najduži DSP (ms) | ≥238,433 | 5,677 |
| Prvi nenulti blok (ms) | 286,376 | 178,828 |
| Direktne obrade / s | 41,93 | 43,49 |
| IR objave / s | 7,44 | 7,44 |
| IR starost prosjek / maksimum (ms) | 208,25 / 1262 | 182,05 / 922 |
| Medijan uzorkovanih trace / IR + FFT (ms) | 42,83 / 51,01 | 27,17 / 36,99 |
| Najveći uzorkovani radni skup procesa (KiB) | 1.190.964 | 1.216.484 |
| Završni radni skup procesa (KiB) | 72.884 | 97.920 |
| Izgradnje BVH | 1 | 1 |

[Finalni test](faza-4-realtime.csv) vratio je 0. Sva četiri glasa imala su signal i ispravan kursor nakon prolaza kroz petlje. Registracija MMCSS za DSP uspjela je. Test nije ponovio paralelnu kompilaciju iz prethodnog mjerenja. Razlikama zato ne pripisujemo izolovani efekat pojedinačne izmjene. Zadržavanje ehograma može povećati radni skup za približno jednu seriju. Uzorkovani RSS uključuje i grafičke resurse, smanjio se tokom rada i ne pokazuje nekontrolisan rast. To nije dokaz odsustva svih curenja memorije.

Posebno ograničenje simuliranog sata je razmak između poziva. U intervalu 140–150 s maksimalni razmak proizvodnje dosegao je 387,942 ms, a razmak potrošnje 385,249 ms. Za 600 s pri 48 kHz nominalno treba 28.125 blokova. Simulacija je preuzela 93 bloka manje, odnosno oko 1,98 s zvuka. Prekoračenja mjerenog trajanja callbacka i prekidi ritma njegovog pozivanja su različite pojave. Zbog toga je dodat zaseban test s uređajem.

### Provjera s Windows uređajem

Komanda `./build/test-app/LiveSpaceTests.exe --device-geometry 600` koristi isti model, kretanje, sva četiri puna klipa, istoriju ulaza i akustičku obradu. WinMM određuje ritam. Master se postavlja na nulu prije pokretanja proizvođača. Test zahtijeva signal za svaki glas prije mastera, napredovanje svakog kursora, nove IR revizije i jednu izgradnju BVH-a. frames0 broji generisane uzorke prvog glasa uključujući inicijalno punjenje reda. callback_max_sampled_us uzorkuje trajanje posljednjeg preuzimanja bloka, a callback_late i dsp_late broje svako prekoračenje trajanja. Brojač underruns uključuje i prazan SPSC red i situaciju u kojoj su se vratila sva tri WinMM buffera prije dopune.

[Rezultat WinMM](faza-4-device.csv) za 600,020 s je **prolaz, kod 0**. Četiri glasa prošla su pojedinačne provjere. Prvi je generisao 28.806.144 uzoraka uključujući punjenje reda. Zabilježeno je 0 pražnjenja, 0 prekoračenja trajanja callbacka i 0 prekoračenja DSP perioda. Najveće uzorkovano trajanje callbacka bilo je 198 µs, a najduži DSP 5,103 ms prema periodu 21,333 ms. Direktni radnik obradio je 19.159 poza (31,93/s), objavljene su 4.462 serije IR-a (7,44/s), a BVH je izgrađen jednom. Završni radni skup iznosio je 100.944 KiB.

Maksimum starosti IR-a od 1019 ms i razmak predaja od 802,38 ms pojavili su se već u prvih deset sekundi. Proizvođač puni red prije otvaranja uređaja pa vrijeme čekanja na početak potrošnje ulazi u taj razmak. Nema izolovanog mjerenja uzroka tog maksimuma ni vremena od klika do DAC-a. Ovaj prolaz potvrđuje održiv tempo na testiranom uređaju. Ne garantuje tvrdo realno vrijeme pri svakom opterećenju Windowsa.

## Zaključak i preostale provjere

Faze 2–4 imaju funkcionalan CPU put i provjerenu isporuku na WinMM. Spremno za razvoj Faze 5. Za demonstraciju ostaje ručno provjeriti zvuk na slušalicama, klikove pri promjeni odziva, osjećaj kašnjenja pri brzim okretima i interakciju s vidljivim rendererom pod punim opterećenjem. Promjena scene je provjerena kroz zamjenu modela i zasebno zatvaranje sesije, bez automatizovanog klikanja kroz GUI. Ne postoji mjerenje od položaja kamere do uha. Posebno provjeriti duge repove distribucije starosti odziva, asimetrične materijale ploha i konkurenciju s grafičkom niti. Za Fazu 6 treba prvo potvrditi CUDA fiziku i trošak na T4. Nema lokalnih GPU rezultata.
