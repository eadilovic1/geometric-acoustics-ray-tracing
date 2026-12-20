# Rezultati po vrsti opterećenja

Referenca za CPU i audio ove sesije je Windows Release MinGW na Core i5-1035G1 i Intel UHD. GPU akustika je mjerena na Tesla T4 u Colabu u prve dvije iteracije. Vrijeme kernela, vrijeme jednog koraka, ukupno vrijeme po odzivu i broj ažuriranja u aplikaciji opisuju različite poslove.

## CPU i offline put

[Historijska SIMD tabela](simd-vectorization.md) koristi shoebox 10 × 3 × 8 m, Uniform02, 50 odbijanja, 2 s, seed 42, jednu nit i 50.000 zraka. Stari serial je 1.698,80 ms, tadašnji serial sa BVH4 i SSE2 278,57 ms, SSE2 trace 269,27 ms, AVX2 154,33 ms. U tabeli nije identificiran procesor pa ne računamo novo ubrzanje prema toj seriji. Originalni pristup, optimizovani serijski obilazak, SSE2 i AVX2 treba razlikovati od kasnijeg testa s transmisijom.

[Prethodni lokalni test](faza-7-validacija.md) s uključenim direktnim zvukom i bez auralizacije ima sredine 807,22 / 332,26 / 140,47 ms za Serial / SSE2 / AVX2. OpenMP dijeli opsege po radnicima i spaja lokalne ehograme. Paritet Scalar, SSE2 i AVX2 provjerava zaseban OpenMP test. Nema novog kontrolisanog mjerenja paralelnog ubrzanja u GUI-u.

U [Fazi 0](faza-0-audio.csv) 30 s × 4 izvora zahtijevalo je 141.899 ms pripreme, uključujući 134.283 ms offline konvolucije i 3.444,8 ms ponovnog trasiranja. [Faza 1](faza-1-izvori.csv) odvaja izvore i zadržava njihov odziv. Offline režim ostaje referenca za poređenje korektnosti.

### Release regresija u ovoj sesiji

[CSV mjerenja](final-cpu-benchmark.csv), Intel Core i5-1035G1, Windows, MinGW CPU-only, 12 trouglova, 50.000 zraka, direktni zvuk, jedno zagrijavanje i tri ponavljanja bez audio obrade.

| Backend | Raniji mean ms | Novi mean ms | Medijan ms | SD ms | Odnos prema novom Serial |
|---|---:|---:|---:|---:|---:|
| Serial | 807,22 | 905,25 | 843,08 | 117,49 | 1,00 |
| SSE2 | 332,26 | 362,72 | 362,29 | 9,25 | 2,50 |
| AVX2 | 140,47 | 151,16 | 151,21 | 6,33 | 5,99 |

Sve tri sredine su veće nego ranije za oko 12,1%, 9,2% i 7,6%. Razlika između sredine i medijana kod Serial pokazuje osjetljivost na varijaciju. Ovaj mali uzorak ne identifikuje uzrok razlike. CPU jezgre za trasiranje nisu optimizovane u ovoj iteraciji.

## CUDA

[Prvobitni CUDA benchmark](cuda-acoustics.md) na T4 za 100.000 zraka mjeri medijan ukupnog trasiranja 7,946 ms referentno i 3,259 ms optimizovano, odnosno 2,44× unutar te serije. Profil trajanja kernela iz istog dokumenta za poseban profilisani slučaj iznosi 41,73 / 38,07 ms. Ne prenosimo to ubrzanje na novu scenu. Beer–Lambert, stereo i više izvora prošli su funkcionalne provjere na T4. Faza 5 pritom ne dokazuje vremenski rok.

[Uporedni detalji](faza-6-iteracija-3.md) za dvije povezane sobe, 49.944 trougla, 4 × 2.048 zraka i 50 odbijanja na T4.

| Varijanta | Srednji GPU korak ms | GPU ms/odziv | Promašaji |
|---|---:|---:|---:|
| Prva adaptive | 1,152 | 73,730 | 7.817/12.288 |
| Prva whole | 2,021 | 8,085 | 60/60 |
| Druga Wave 128 full | 0,551 | 8,345 | 2/2.910 |
| Druga Wave 64 quick | 0,536 | 7,461 | 0/501 |
| Završna Wave 64, 750 µs, statički zbir | 0,571 | 7,991 | 13/56.019 |

U odnosu na prvi adaptive prosjek ukupnog GPU vremena po završenom odzivu, druga full Wave 128 serija daje odnos 73,730 / 8,345 = 8,84×. Uzorci su odvojene T4 sesije. Whole je još malo jeftiniji po odzivu od Wave 128, ali svaki njegov korak probija 1 ms. Izmjereno kretanje je prešlo sa 0,901 na 3,706 Hz. Nema osnove za jedinstveno ubrzanje CPU naspram GPU niti za tvrdnju o ubrzanju pojedinačnog kernela kroz promjenu količine rada po pokretanju.

### Prihvaćena Wavefront konfiguracija

[T4 original](baseline-t4-final/PRS-CUDA-final-results.zip) · [Sažetak svih 12 serija](baseline-t4-final/summary.csv) · [Rangiranje](baseline-t4-final/ranking.csv) · [Faze mjerenja](baseline-t4-final/stages.csv) · [Svako prekoračenje](baseline-t4-final/overruns.csv).

Tesla T4 sm_75, CUDA 13.0.88. U oba finalna prolaza 49.944 trougla, 4 × 2.048 zraka, najviše 50 odbijanja, sedam pojaseva, stereo, transmisija. Iz devet kombinacija 64/128/256 × 600/700/750 µs najbolji zbirni rang dobio je 64/750. To je sada početna postavka Budgeted GPU Real-Time. U kratkom testu sve tri veličine bloka sa 750 µs postigle su 4 Hz. Sam prosjek nije bio jedini kriterij.

| Uzorak | Aktivni koraci | Mean ms | P95 | P99 | P99,9 | Max | >1 ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Statički 10 | 28.002 | 0,5700 | 0,7316 | 0,7443 | 0,7740 | 2,38051 | 4 |
| Statički 11 | 28.017 | 0,5718 | 0,7347 | 0,7457 | 0,7769 | 3,35750 | 9 |
| Kretanje 10 sa startom | 3.597 | 0,5729 | 0,7631 | 0,8113 | 0,8798 | 5,22000 | 1 |
| Kretanje 11 sa startom | 3.597 | 0,5793 | 0,7605 | 0,8063 | 0,9275 | 5,19066 | 1 |
| Kretanje poslije prvog koraka, zbir | 7.192 | 0,5748 | 0,7617 | 0,8081 | 0,8873 | 0,98957 | 0 |

**Statički zbir je 99,9768% unutar 1 ms.** Odvojeno 99,9857% i 99,9679%. Drugi prolaz samostalno je ispod 99,97%. Po 2.001 završen odziv u svakom prolazu, oko 14 koraka po odzivu. Sredine su 7,977142 i 8,005443 ms. U odnosu na prvu Adaptive verziju na istoj T4 konfiguraciji odnos ukupnog GPU vremena po odzivu je 73,730 / 7,991293 ≈ **9,23×**. Mjerenja su iz različitih sesija. Ne radi se o ubrzanju samog kernela ili ukupne audio aplikacije.

**Kretanje** je trajalo dva puta po 60 s sa 3.600 modeliranih frameova po testu. Zabilježene su 242 i 243 objave kompletno trasiranih odziva (4,033 i 4,050 Hz), potvrđene istim brojem različitih aktivnih revizija prvog izvora. Nula odbačenih poslova. Srednja starost prvog aktivnog IR-a bila je 403,34 i 400,67 ms, maksimalna 551 i 600 ms. Oba prekoračenja su na prvoj aktivnoj reviziji 4. Učitavanje scene zauzelo je 3,900 i 3,869 ms. Broj koraka dolazi iz active.csv nakon gašenja radnika. U drugoj seriji zadnje očitanje motion.csv prije gašenja ima jedan dovršen korak manje.

**Obuhvat budžeta.** Mjerena statika i kretanje s inicijalizacijom zajedno daju 15/63.213 prekoračenja, odnosno 99,9763% unutar budžeta. Zasebno je pri hladnom startu statike bilo 2/24 prekoračenja (maksimum 5,71962 ms), tokom zagrijavanja 0/24, pri hladnom testu keša 2/26, pri promjeni revizije materijala 0/28 i ponovnoj upotrebi 0/28. Sve finalne faze zajedno daju 19/63.343. Uključujući i A/B i devet kratkih testova u arhivi postoji ukupno 41 prekoračenje. Dva od 13 statičkih promašaja imaju kernel duži od 1 ms. Ostali uključuju intervale kopiranja ili reseta i moguće čekanje predaje. Interval ne dokazuje uzrok zastoja. Strogi maksimum nije ostvaren.

**Fizika.** AcousticsCudaTests, all, cuda i cuda-optimized prošli su na stvarnom GPU-u. Najveći prijavljeni relativni L1 prema monolitnoj referenci je 0 na provjerenim uzorcima, uključujući 12 provjera mjerene finalne statike i svih šest poređenja keša. Nije vršeno poređenje svakog pojedinačnog framea. Colab je headless, bez OpenGL opterećenja.

### Skaliranje druge iteracije

[Full CSV](baseline-t4-2/full.csv), T4, Wave 128, 50 odbijanja. Sve vrijednosti su srednje GPU ms po kompletnom odzivu, uključujući završne prenose.

| Promjenjivi parametar | Vrijednosti | Rezultati ms istim redom |
|---|---|---|
| Izvori pri 2.048 zraka, puna scena | 1 / 2 / 4 / 8 | 5,986 / 7,025 / 8,345 / 11,287 |
| Zraka po izvoru pri 4 izvora, puna scena | 512 / 1.024 / 2.048 / 4.096 / 8.192 / 16.384 / 50.000 | 7,741 / 7,806 / 8,345 / 9,425 / 12,773 / 19,906 / 31,444 |
| Geometrija pri 4 × 2.048 | jednostavna / 110 / 49.944 trougla | 3,348 / 4,031 / 8,345 |

Veća populacija može smanjiti šum procjene, povećava trošak i ne popravlja prostornu zastarjelost. Kraće putanje mogu izgubiti kasnu energiju. Referentni limit ostaje 50.

## Streaming i stvarni uređaj

[Streaming FFT](faza-3-streaming-fft.csv) za 4 × 30 s i B=1024 daje 2,534–2,982 s obrade cijelog signala bez tempiranja uređaja kroz tri ponavljanja. Prvo je imalo jedan prekoračen blok. To nije vrijeme od klika do uha. [WinMM](faza-7-audio-latency-final.md) je izmjeren uz stvarni sat i utišani master. Stabilni 1024 4+3 ima kapacitet 149,33 ms. Kandidat 512 3+3 ima 64 ms. Oba imaju po jedan dokumentovan desetominutni prolaz bez pražnjenja. [Integrisani Intel UHD test](faza-7-integrated-validation.md) uz 1024 mjeri 67,26 FPS i 7,436 Hz. Finalni 512 3+3 test na istom GPU-u ima 61,36 FPS i 7,451 Hz uz nula underruna. Obje serije koriste CPU akustiku. Mjerenje fizičke latencije zahtijeva loopback.
