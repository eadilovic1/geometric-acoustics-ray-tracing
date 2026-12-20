# WinMM · kapacitet i stabilnost

Intel Core i5-1035G1, Windows, MinGW Release. Četiri originalna WAV-a po 30 s, dvije sobe, 49.944 trougla, 4 × 2.048 zraka, CPU Auto, 8 Hz, 48 kHz stereo PCM16, 35 ms crossfade, MMCSS. Skriveni GL kontekst služi za učitavanje modela. Tokom testa nema render petlje. Stvarni izlaz je utišan tek na masteru. DSP, pozicije, uši i FFT rade. Provjerava se nenulti signal po izvoru prije mastera. Ne mjeri se akustička latencija zvučnika niti subjektivni kvalitet.

[Prvi screening](faza-7-audio-screen.csv) koristi izolovane Release probe sa istim testom, promijenjenim B i dubinama. Mjerenje je po 30 s nakon učitavanja. Mean, percentili i maksimum u ms su za obrađene DSP blokove. Računski kapacitet je B × (interni + WinMM) / 48000. Razmak proizvodnje uključuje početno punjenje i čekanje na uređaj, pa nije vrijeme računanja samog DSP-a.

| B i red | Period ms | Kapacitet ms | Mean | P95 | P99 | Max | Underrun | DSP / callback kasno | Napredak |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|1024 4+3|21,33|149,33|1,764|2,642|3,110|4,722|0|0 / 0|PASS|
|1024 3+3|21,33|128|1,709|2,520|3,082|3,683|0|0 / 0|PASS|
|1024 4+2|21,33|128|1,663|2,370|2,764|3,845|0|0 / 0|FAILED|
|512 4+3|10,67|74,67|1,026|1,638|1,961|2,549|0|0 / 0|PASS|
|512 3+3|10,67|64|0,931|1,474|1,769|2,710|0|0 / 0|PASS|
|256 4+3|5,33|37,33|0,644|1,165|1,545|2,162|145|0 / 0|FAILED|

Kod 4+2 izbrojano je 1.281.024 uzorka po kursoru umjesto očekivanih oko 1.440.000. Kod 256 izbrojano je samo 605.440. Oba testa pala su na provjeri napretka, signala i nove revizije. Najmanji rok DSP-a sam po sebi ne garantuje stabilnost pumpe. Detalji o CPU opterećenju procesa normalizovanom na logičke procesore, vršnom radnom skupu, najvećem razmaku, starosti odziva i četiri kursora su u CSV-u. Razmak do 979 ms uključuje i inicijalno čekanje između punjenja reda i prvog oslobađanja bloka. Iz agregata nije moguće odrediti uzrok pojedinačnog zastoja. Brojač callbacka mjeri kopiranje bloka iz reda, ne kompletan rad Windows drivera.

Za duži test izabran je 512 3+3. Ima najniži kapacitet među uspješnim kandidatima i maksimalno 2,710 ms naspram 10,667 ms perioda. Prethodni [Stable Audio 1024 4+3](faza-7-device.csv) ostaje referenca. Niža vrijednost kapaciteta za 85,33 ms ne znači da je fizička latencija manja za toliko.

## 600 s

[WinMM 512 3+3](faza-7-device-512.csv) je za 600,029 s ostvario 4.445 objava (7,408 Hz), 19.130 direktnih obrada, 28.802.048 uzoraka po svakom od četiri kursora i jedan BVH. DSP mean 0,974 ms, P95 1,576 ms, P99 1,926 ms i maksimum 2,925 ms. Nula underruna i nula DSP i callback propusta. Maksimalni uzorkovani callback je 85 us. CPU 6,99%, vrh 1.223.196 KiB, maksimalna starost IR 1.421 ms, maksimalni proizvodni razmak 979,766 ms. Prvi screening i 600 s su izolovani izvršni fajlovi sa fiksnim planom po kandidatu, prije prenosa parametara u zajednički konstruktor. Ne pripisivati zahtjevne početne razmake samo DSP-u.

RendererUI nudi Stable Audio i Low Latency Audio. Izbor je dostupan samo kada nema aktivne sesije ni procesa gašenja stare. Stop, sačekati završetak, odabrati režim, Start Real-Time. Nova sesija dobija usklađene planove, istorije, red i uređaj. Stable ostaje podrazumijevani.

[Finalna provjera konstruktora](faza-7-audio-repeat.csv) na 512 3+3 kroz 30 s dala je 222 objave, po 1.442.304 uzorka, DSP mean 1,183 ms, P95 1,893 ms, P99 2,254 ms, maksimum 3,160 ms, nula underruna i nula prekoračenja oba roka. Najveći razmak proizvedenih blokova 1.052,083 ms obuhvata i inicijalizaciju, uključujući punjenje prije otvaranja uređaja.

## Reprodukcija

Završni LiveSpaceTests omogućava direktno zadavanje veličine FFT bloka, dubine reda i broja WinMM zaglavlja. Parametri važe samo tokom jedne sesije. DSP uzorci su u prethodno alociranom nizu. Skripta čuva ponavljanja odvojeno od prvog CSV-a.

~~~powershell
python scripts/final-audio.py build
python scripts/final-audio.py 30
python scripts/final-audio.py 600 4
./build/test-app/LiveSpaceTests.exe --device-geometry 600 512 3 3
~~~

Posljednja komanda je direktna alternativa prethodnoj. Broj 4 u skripti je indeks od nule. Izvoditi uzastopno, bez paralelne kompilacije ili dodatne reprodukcije. Testovi mjere napredak preko petlji i dopuštaju početnu zalihu reda. Za potvrdu čujnog rezultata potrebne su slušalice i ručna provjera.
