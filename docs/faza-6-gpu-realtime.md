# Faza 6 | GPU budžet — PENDING_GPU_VALIDATION

CPU referenca je u [Fazi 4](faza-4-realtime.md). Lokalno nema NVIDIA uređaja ni nvcc. Rezultati na T4 iz starijih faza ne potvrđuju ovaj kod. Cilj 1 ms po grafičkom frameu nije izmjeren.

```text
RendererUI / kamera / SourceId / revizija
          ↓
Space::Submit → directLoop → CPU BVH → ComputeDirect ──────────────────┐
                    ↓                                                │
                traceLoop → CPU Simulator ili CUDA Frames::Begin      │
                                                ↓                    │
                           jedan Frames::Step po raspoloživoj reviziji
                                                ↓                    │
                        GPU ehogrami → pinned D2H po završenom izvoru  │
                                                ↓                    │
                           prepareLoop → sedam pojaseva → FFT banke  │
                                                ↓                    ↓
WAV → nezavisni kursori → DSP s istorijom i crossfadeom → limiter → SPSC → WinMM
```

## Režimi

| Režim | Parametri i namjena |
|---|---|
| High Quality Offline | Offline Simulation, standardno 50.000 zraka po izvoru, postojeća puna auralizacija, grafovi i referentni ili optimizovani CUDA kernel. |
| Balanced Real-Time | Auto/Serial/SSE2/AVX2, opcioni OpenMP. CPU referenca 4 × 2048, 2 s, cilj 8 Hz, 35 ms, blok 1024. |
| Budgeted GPU Real-Time | Ista fizika i parametri interaktivne simulacije. CPU direktni zvuk radi nezavisno. Refleksije i transmisija dijele isti CUDA posao. |

U CPU-only buildu ili bez uređaja CUDA nije ponuđena kao dostupna. Eksplicitan CUDA zahtjev se odbija bez CPU zamjene. Kod greške radnika panel signalizira grešku, a korisnik za prelazak na CPU zaustavlja sesiju i bira CPU. Isključivanje audio uređaja i izlaz iz programa oslobađaju radnike i GPU resurse.

## Raspored

CudaFrames.cpp zadržava DeviceScene prema vlasniku i reviziji, vlastiti nonblocking stream, evente, pinned staging za jedan završen izvor, memoriju ehograma za svaki slot, stanje RNG unutar pojedinačne zrake i statistike. Učitava samo izmijenjene emitere. Listener i parametri su argumenti kernela. Alokacije su pri prvom korištenju, povećanju kapaciteta ili zamjeni scene. Nema cudaDeviceSynchronize u live putanji. Samo radnik čeka privatni event prije ponovne upotrebe pinned memorije. Istovremeno je aktivan jedan batch. To omogućava asinhronost prema rendereru i zvuku, bez paralelnog rada više GPU streamova.

Svaki grafički snapshot daje jednu neprenosivu priliku za pokretanje. Zakašnjeli frameovi ne stvaraju dug. Izvori se obilaze kružno. Početak 1024 zrake, kvant 128 do 8192, posljednji dio smije biti kraći. Cilj se računa prema vremenu kernela i preostalom dijelu od 0,75 ms nakon transfera i resetovanja. Promjena je najviše dvostruka po koraku. Ne postoji preotimanje dugog kernela. Dugi niz odbijanja ili posljednji transfer cijelog stereo ehograma (5.376.000 bajtova) može premašiti 1 ms i pri minimalnom batchu. Brojač registruje prekoračenje. Broj zraka ne umanjuje se radi prolaza.

Akumulacija je ograničena na jedan zamrznut snapshot. Seed je vezan za ID, rayIndex=offset+thread, emitovana energija podijeljena je punim N, a ne dužinom batcha. Zato nema duplih uzoraka, ponovnog trasiranja za reprodukciju ni prosljeđivanja djelimičnog odziva. Nepotpuna serija se napušta pri novom modelu, promjeni liste ID-eva ili backenda, otkazivanju ili starosti preko 2 s. Kontinuirano kretanje može završiti prethodnu pozu bez miješanja binova s novom. Visoko N i nizak FPS mogu uzrokovati odbacivanje cijele serije, što se prati preko discarded. Pri 60 FPS za 8 Hz ima prosječno 7,5 frameova po seriji. Za osam izvora uz jedan izvor po frameu gornja granica je 7,5 Hz čak i uz jedan batch po izvoru.

## Mjerenja

AcousticsFrameBench koristi simple (12 trouglova), coupled (prvih 110 iz izvoza, arhitektura i sofa) i full (49.944). Za svaku scenu mjeri 4 × 2048. Na punoj sceni varira broj izvora 1/2/4/8 i 512/1024/2048/4096/8192/16384/50000 zraka pri četiri izvora. Dodatna kontrola whole obrađuje jedan cijeli izvor po frameu. Rep −1 je hladna instanca, 0 zagrijavanje, 1–3 mjerenja s pet poza po ponavljanju, odnosno 64 za glavnu konfiguraciju. Hladna instanca ne resetuje CUDA kontekst. Za prvi posao svake serije poza radi se A/B prema neparticionisanom kernelu na istom snapshotu, L1 po uhu i pojasu do 1e−9 + 2e−4 referentne energije. Poređenje i RT60 nisu uključeni u e2e. NA je neodređen RT60 ili neizvršeno A/B poređenje.

- frames.csv daje sve aktivne korake, offset, zrake, kernel, H2D, reset, D2H, CUDA interval, prekoračenje, CPU submission i vrijeme radnika. gpu_ms pokriva interval između CUDA evenata s transferima i resetom. Kod hladne scene pridodaje se span uploada scene na default streamu koji može uključiti CPU praznine. Zasebni scene_upload_host_ms se ne sabira ponovo. bytes je procjena zadržanih device nizova bez konteksta, drivera i pinned RAM-a.
- updates.csv daje broj aktivnih frameova, sumu GPU rada, host vrijeme od početka posla do gotovih ehograma bez čekanja grafičkih frameova i modelirano trajanje na 60 Hz. To ne uključuje pripremu IR-a i audio izlaz. Sirova matrica se izvršava bez uspavljivanja između batch-eva.
- motion.csv prati 600 vremenski raspoređenih simuliranih grafičkih frameova, stvarni Space, radnike, revizije, aktivni IR i testni DSP ulaz bez WinMM-a. Zasebno mjeriti fizički izlaz i stvarno grafičko opterećenje. Prikaz GPU vremena u aplikaciji odnosi se na posljednji aktivni dodijeljeni frame. Dio GPU rada može preći granicu narednog grafičkog framea. Za konačnu potvrdu treba profil sa zajedničkom vremenskom osi rendera i CUDA streama.

Sačuvani su direktan obilazak za male scene, BVH, planarno slaganje L/R po pojasevima i atomicAdd. Svaka nit dovršava jednu zraku bez globalne pohrane stanja po odbijanju. Odluke o SoA, redukciji atomika, nastavku nakon odbijanja, CUDA Graphs ili promjeni registra i occupancyja čekaju stvarno profilisanje. Ne tvrdi se ubrzanje bez T4 mjerenja.

### Dodatno mjerenje oko granice

Nakon početnog pregleda devet dodatnih kombinacija na punoj sceni benchmark bira onu čiji je p95 najbliži 1 ms i ponavlja je kao near_limit, 32 poze u svakom od tri mjerena ponavljanja. Glavna 4 × 2048 već ima 64 poze po ponavljanju. Izbor se vrši na uređaju. Oznaka near_limit ne znači da je prag zaista dostignut. Za probu zamjene snapshota TestFrameOwnership prekida seriju poslije prvog batcha i provjerava novi odziv za 2051 zraku na nepovezanim slotovima 0 i 6 prema punom CUDA prolazu. Kontrolni test zahtijeva kontinuitet indeksa, isti kapacitet i nenulte energije oba uha.
