# Odbrana · Geometric Acoustics Ray Tracing

Četiri nezavisne pjesme zvuče u dvije povezane sobe. Slušalac prati kameru. Za svaki izvor računamo direktni doprinos i raspodjelu pristigle energije kroz vrijeme, posebno za svako uho i sedam frekvencijskih pojaseva. Od tih podataka pravimo impulsne odzive i koristimo ih dok reprodukcija neprekidno napreduje.

~~~mermaid
flowchart TD
    A[Scena, kamera, ID i položaji] --> B[Snapshot po reviziji]
    B --> C[BVH i biblioteka materijala]
    C --> D[Direktne putanje prema ušima]
    C --> E[CPU SIMD / OpenMP ili CUDA]
    E --> F[Ehogrami po izvoru i uhu]
    F --> G[Sinteza IR i FFT particije]
    H[Četiri WAV kursora] --> I[DSP nit]
    D --> I
    G --> I
    I --> J[Crossfade, miks, limiter]
    J --> K[SPSC red kompletnih blokova]
    K --> L[WinMM PCM16 stereo]
~~~

## Demonstracija

1. Pokrenuti TestApp iz korijena, odabrati povezanu Shoebox scenu, Real-Time Acoustics, CPU Auto i Start Real-Time. Koristiti slušalice i umjerenu glasnoću. Prikazati Live diagnostics.
2. Izdvojiti jedan izvor, okrenuti se, prići izvoru, proći vratima pa stati iza zida. Razlikovati brzu promjenu direktnog puta i sporije osvježavanje refleksija. Pokazati promjenu položaja izvora bez ponovnog učitavanja pjesme. Vratiti sva četiri.
3. Objasniti sekvencijalni, SIMD, OpenMP i CUDA put na istom fizičkom problemu. Za NVIDIA demonstraciju provjeriti uređaj i prikazati broj aktivnih koraka i prekoračenja. Na Intel UHD koristiti CPU i arhivirana mjerenja T4.
4. Otvoriti [završne T4 rezultate](final-performance-summary.md) i [prekoračenja](baseline-t4-final/overruns.csv). U RendererUI.cpp, UpdateLive i kontroli CUDA block pokazati izbor 64/128/256 i Scheduler target 0,60/0,70/0,75 ms. Početno je 64 i 0,75 ms. Interni cilj ostavlja prostor do budžeta 1 ms.

## Pitanja profesora

**Šta je ranije kočilo reprodukciju?** Offline obrada je za četiri snimka od 30 s trošila oko 134 s u konvoluciji. Uklonili smo redundantno trasiranje po audio grupama, razdvojili niti i uveli kontinuiranu konvoluciju. Simulacija i priprema IR-a ne blokiraju callback.

**Kako čuvamo fizičke odnose?** Za izvor snage P po pojasu emitujemo N zraka početne energije P/N. Uho akumulira energiju po vremenu dolaska. Pri sintezi koristimo korijen energije za amplitudu i normalizovane pojasne filtre. Posebna normalizacija svake pjesme bi izbrisala odnose intenziteta. Direktni doprinos u live režimu se računa zasebno, uz kašnjenje i pojasne dobitke za svako uho.

**Šta radi zid?** Na ulazu se bira refleksija ili transmisija s korekcijom težine prema vjerovatnoći. Unutar zida nema prijema u uhu. Na izlazu se energija množi sa exp(−μᵦ d) po pojasu b za pređeni put d. Prenos debljinom nije isto što i samo množenje konstantom na površini. Postojeći model koristi naredni presjek za izlaz. Ne tvrditi da rješava difrakciju ili talasnu interferenciju.

**Zašto mali batch može biti spor?** Blok od 128 niti za 128 zraka aktivira samo jedan SM. Najduže i divergentne putanje određuju završetak. Sa četiri izvora u jednom gridu dobijamo 8.192 niti. Wave čuva položaj, smjer, sedam energija, dužinu, stanje generatora slučajnih brojeva, materijal zida i broj odbijanja. Na nastavku ne emituje ponovo završene zrake. Jedan izlazak iz zida je segment bez dodatnog bouncea.

**Kako radi scheduler?** Svaka nova grafička revizija daje najviše jedan kredit. Vrijeme prethodnog koraka određuje limit segmenata između 1 i 16 uz ograničenje brzine rasta. Kasne rijetke putanje ne određuju početni korak sljedeće poze. Nakon završetka slijedi po jedan D2H po izvoru. Svi pripadaju istom snapshotu. Promjena vlasnika scene ili ID-a prekida stari posao. Postoji ograničenje starosti od dvije sekunde. Jedan segment i OS zastoji i dalje mogu probiti rok.

**Kako se mjeri 1 ms?** Događaji obuhvataju H2D, reset, kernel i D2H. Hladni upload ulazi jednom. CPU predaja se prati posebno. Prazan interval između događaja može trajati dok sistem čeka sljedeću komandu. Zbog toga trajanje oznake H2D ne dokazuje da je bilo prenosa. Strogi maksimum se ocjenjuje nad svim koracima. P99 opisuje distribuciju.

**Kako radi streaming FFT?** IR se dijeli u particije dužine B. Za svaki novi mono blok čuva se spektar prozora 2B u kružnoj istoriji. Za svako uho sabiraju se proizvodi odgovarajućih spektara ulaza i particija, zatim se računa jedna inverzna FFT i uzima validna polovina. Tokom prelaza stari i novi filter čitaju istu istoriju i izlazi se miješaju tokom 35 ms. Novi IR stiže u slobodnu banku. Po izvoru se čuvaju vlastiti ID, klip, pozicija, kursor i istorija.

**Kako sprječavamo prekide?** Posebna DSP nit puni ograničeni red. Uređaj preuzima samo kompletne blokove. MMCSS i kratko čekanje smanjuju rizik izgladnjivanja. Mjerimo i promašaj roka, nedostajuće blokove i stvarni napredak sva četiri kursora. Kapacitet reda nije izmjerena latencija do uha.

**Šta smo dokazali na T4?** Za jednaku glavnu konfiguraciju GPU vrijeme po završenom odzivu palo je sa 73,73 na 7,991 ms, približno 9,23×. Statički je 99,9768% koraka bilo unutar 1 ms, uz 13 prekoračenja i maksimum 3,3575 ms. Dva testa kretanja dala su 242 i 243 kompletna ažuriranja za po 60 s. Oba su prekoračila budžet na prvom učitavanju, potom 0/7.192. Hladni statički start dostigao je 5,71962 ms. L1 je 0 na poređenim uzorcima. Rezultat nije hard real-time garancija niti provjera zajedničkog NVIDIA renderinga i akustike.

## Datoteke

Putanje bez prefiksa su u src/opengl/acoustics. Brojevi su početne linije ili označeni pozivi u ovoj verziji.

| Tema | Lokacija |
|---|---|
| WAV, četiri izvora | test-app/src/ShoeboxAcousticsScene.cpp 342–347, addSource, SoundSources.cpp 10 Add |
| Kamera i UI | AcousticSimulation.cpp 579 Receiver::FollowCamera, src/opengl/ui/RendererUI.cpp 339, 1857 UpdateLive |
| Offline | RendererUI.cpp 1644 ExecuteAcousticSimulation i 1727 PlayAcousticResponse, AudioConvolution.cpp 59 ConvolveChannel |
| Geometrija | BVH.cpp 85 Build, cuda/CudaScene.cpp 195 DeviceScene::Update |
| Serial, SSE2 | AcousticSimulation.cpp 1127 TraceScalarRange, 1064 TraceRayRangeSse2, 1528 Simulator::Run |
| AVX2 | AcousticSimulationAVX2.cpp 1542 TraceRayRangeAvx2 |
| OpenMP | AcousticSimulation.cpp 1390 RunWithOpenMP, 1477 paralelna oblast |
| CUDA offline i zidovi | cuda/CudaBackend.cpp 62 RunTrace, cuda/CudaTrace.cu 192 Advance i 323 TraceKernel |
| Wavefront | cuda/CudaTrace.cu 283 WaveKernel i 369 LaunchWave, cuda/CudaTrace.h WaveState |
| Memorija i raspored | cuda/CudaFrames.cpp 70 Begin, 125 Wave, 246 Step |
| Direktni i reflektovani zvuk | LiveSpace.cpp 194 ComputeDirect, 286 traceCuda, 324 traceLoop, 382 prepareLoop |
| IR i fade | LiveSpace.cpp 160 Synthesis::make i 64 Voice::render |
| FFT | StreamingFFT.cpp 49 PrepareInto, 81 Push, 97 Read |
| Reprodukcija | LiveAudio.cpp 61 Render, 119 Playout, 160 Callback, 205 Device::Start, 299 Sync |
| Validacija | cuda/AcousticsCudaTests.cpp 420 TestWalls, 493 TestFrameOwnership, cuda/AcousticsFrameBench.cpp 175 liveTest, test-app/src/Integrated.cpp run |
