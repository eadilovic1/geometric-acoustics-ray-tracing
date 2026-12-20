# Faza 3 | Streaming FFT

StreamingFFT.h/cpp uvodi Plan::Prepare i DelayLine::Push/Read. Blok od B starih i B novih uzoraka ide u FFT dužine 2B. Čuvaju se samo B+1 kompleksne vrijednosti u kružnoj istoriji. Za svako uho Y[k] = Σ X[k−p] H[p]. Jedna IFFT po izlaznom kanalu i odbacivanje prve polovine daju overlap-save. Isti X se koristi za oba uha i obje banke tokom prelaza. Reset poništava broj važećih blokova. Plan, koeficijenti, radna memorija i spektri se alociraju izvan audio obrade. Odvojeni realni i imaginarni nizovi omogućuju vektorizaciju petlje množenja. Nije uvedena zavisnost od AVX2. Offline AudioEngine::Convolve je netaknut.

## Provjera

Unaprijed odabrani pragovi za testne amplitude do jedan su apsolutno 2e−5 (ispod jednog PCM16 koraka) i relativna L2/RMS greška 1e−4 (−80 dB). Za tišinu se koristi apsolutna norma. StreamingTests poredi kratki odziv s direktnim zbirom, ostale s double FFT referencom uključujući 96.000 uzoraka. Obrađuje se svih N+M−1 uzoraka i provjerava nulta dopuna. Overlap-save vraća uzorak s istim indeksom nakon prijema cijelog bloka. Testovi uključuju impuls, sinus, seed 17, tišinu, granice blokova, stereo, petlju četiri glasa i kašnjenje preko granice petlje. Najveća izmjerena apsolutna greška 4,7684e−7 i relativna RMS 2,4352e−7 odgovaraju FP32 zaokruživanju.

## Release mjerenje

[CSV](faza-3-streaming-fft.csv) ima zagrijavanje rep=0 i tri mjerenja po konfiguraciji. Prikazane su sredine, uključujući sredine pojedinačnih percentila. Max i KiB su najveće vrijednosti, kasni je zbir prekoračenja. Windows GetProcessTimes mjeri zbir kernel i user CPU vremena petlje, PeakWorkingSetSize je maksimum cijelog procesa za konfiguraciju uključujući zagrijavanje. RTF je vrijeme petlje / trajanje ulaza s dvije sekunde repa. Test se izvršava najbrže moguće bez uređaja. NA označava da se fizički underrun ne može mjeriti. Sva vremena su u ms.

| B | izvori | s | WAV | priprema | prvi blok | prosjek | p95 | p99 | max | petlja | CPU | KiB | RTF | kasni |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 4 | 5 | 5.898 | 81.287 | 87.277 | 1.031 | 1.844 | 2.306 | 4.8081 | 2705.67 | 2677.08 | 20168 | 0.3865 | 23 |
| 256 | 4 | 5 | 6.424 | 102.696 | 109.366 | 1.179 | 2.068 | 2.766 | 12.11 | 1548.16 | 1500.00 | 19556 | 0.2212 | 6 |
| 512 | 4 | 5 | 6.507 | 118.006 | 124.958 | 1.467 | 2.661 | 3.660 | 32.8369 | 963.96 | 937.50 | 19512 | 0.1377 | 1 |
| 1024 | 4 | 5 | 5.125 | 116.426 | 122.509 | 1.734 | 2.774 | 3.410 | 17.5985 | 570.43 | 562.50 | 19584 | 0.0815 | 0 |
| 1024 | 1 | 5 | 1.996 | 35.185 | 37.441 | 0.394 | 0.617 | 0.979 | 9.4141 | 129.49 | 125.00 | 9940 | 0.0185 | 0 |
| 1024 | 1 | 30 | 8.269 | 35.159 | 43.760 | 0.450 | 0.756 | 1.129 | 24.3311 | 675.72 | 645.83 | 18440 | 0.0211 | 1 |
| 1024 | 4 | 30 | 35.372 | 118.916 | 155.063 | 1.840 | 2.750 | 3.404 | 34.8385 | 2759.57 | 2687.50 | 38208 | 0.0862 | 1 |

Puni klipovi i 5 s verzije su isti kao u Fazi 1. Test koristi deterministički gusti stereo odziv od 2 s, bez simulacije prostora. Prvi blok uključuje čitanje WAV-a, FFT pripremu i prvi DSP poziv. Za 4 × 30 s offline referenca Faze 1 je trošila 134,36 s za konvoluciju i 139,25 s za cijelu pripremu. Nova petlja s repom traje 2,76 s i troši 2,69 CPU sekundi, oko 8,4% jednog jezgra raspoređeno na 32 s zvuka. Prvi blok je dostupan za 155 ms. To nisu uporedive mjere vremena do zvučnika. Stvarni dinamički put je mjeren u Fazi 4.

Za 128/256/512/1024 uzorka rokovi su 2,67/5,33/10,67/21,33 ms. Izabrano je 1024 zbog rezerve za četiri izvora i crossfade. Uniformni DSP je dovoljno brz u prosjeku i na p99. Izolovani skok 34,84 ms ipak prekoračuje rok. Zbog toga Playout drži red unaprijed izračunatih blokova i fizički callback samo kopira podatke. To povećava latenciju. Broje se i prekoračenja DSP-a i pražnjenja reda. Neuniformni rani blokovi bi smanjili latenciju, ali sami ne rješavaju prekide raspoređivanja OS-a.

### Poređenje sa Fazom 1 u milisekundama

| Trajanje × izvori | Offline konvolucija | Offline ukupno | Streaming petlja s repom | Prvi streaming blok |
|---|---:|---:|---:|---:|
| 5 × 1 | 5617,77 | 6756,52 | 129,49 | 37,44 |
| 5 × 4 | 23503,06 | 28179,65 | 570,43 | 122,51 |
| 30 × 1 | 35418,88 | 36608,89 | 675,72 | 43,76 |
| 30 × 4 | 134360,77 | 139253,27 | 2759,57 | 155,06 |

Faza 1 je koristila sintetizovani odziv simulirane sobe i uključivala proračune cijele scene u ukupnu pripremu. Vrijeme streaming petlje uključuje miks. Različiti IR i obuhvat mjerenja ograničavaju poređenje. Dodatni test promjene filtera provjerava da nakon čitanja starog filtera novi stereo filter može dohvatiti impuls iz dva bloka ranije.

```powershell
cmake --build build --target StreamingTests --parallel 4
./build/src/StreamingTests.exe
foreach ($b in 128,256,512,1024) { ./build/src/StreamingTests.exe $b 4 5 }
./build/src/StreamingTests.exe 1024 1 5
./build/src/StreamingTests.exe 1024 1 30
./build/src/StreamingTests.exe 1024 4 30
```
