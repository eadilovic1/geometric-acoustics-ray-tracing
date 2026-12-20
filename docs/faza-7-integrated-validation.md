# Integrisana CPU provjera

Lokalni Windows, Core i5-1035G1, Intel UHD Graphics prema GL_RENDERER, MinGW Release CPU-only, Auto bez OpenMP. Integrated koristi stvarni Renderer u skrivenom OpenGL 4.3 prozoru, 1280×720, bez VSync, sa glFinish. Svaki frame gradi submission, predaje objekte i završava GL crtanje u HDR framebuffer. Izostavljeni su ImGui i završna postprocesirana prezentacija. Rezultat ne mjeri kompletnu vidljivu aplikaciju ili CUDA uz NVIDIA prikaz.

Učitavanje renderera, Shoebox modela, priprema četiri izvorna WAV-a i pokretanje uređaja trajali su 4,097 s. Prve tri sekunde petlje služe zagrijavanju. Slijedi 60 s mjerenja. Geometrija se provjerava na 49.944 trougla. Kamera prolazi kroz otvor na z=0,15 m, x=3 sin(0,4t), y=1,5 m uz promjenu orijentacije. Slušalac dijeli poziciju i orijentaciju kamere. Prvi izvor mijenja z prema 0,6 sin(1,2t). Aktivni CPU backend koristi 4 × 2.048 zraka i 50 odbijanja. Uređaj dobija utišani master. Izlaz i FFT rade cijelo vrijeme.

## Referentni integrisani test

[Izvorni frameovi](faza-7-integrated-cpu.csv) i [sažetak](faza-7-integrated-summary.csv) sa stabilnim fiksnim blokom 1024 prije uvođenja podesivog konstruktora.

| Metrika | Rezultat |
|---|---:|
| Frameovi ukupno / poslije zagrijavanja | 4.177 / 4.035 |
| FPS | 67,259 |
| Mean / P95 / P99 / maksimum ms | 14,868 / 30,046 / 39,631 / 131,968 |
| Vrijeme direktne obrade / refleksija ms | 0,369 / 40,963 |
| Prosječna / maksimalna starost prvog IR-a ms | 170,60 / 472 |
| Kompletiranja pripreme IR-a po s | 7,436 |
| Odbačeni poslovi | 0 |
| Underrun / DSP / callback propusti | 0 / 0 / 0 |
| Napredak svakog kursora | 2.879.488 uzoraka |
| Koraci izvan višekratnika bloka | 0 za sva četiri |
| CPU procesa / vršni uzorkovani radni skup | 14,30% / 1.268.380 KiB |

Vrijednosti direktne obrade, trasiranja i starosti uzorkovane su po frameu iz zadnjeg rezultata radnika. Ponovljena vrijednost može poticati iz istog posla. Hz koristi promjenu broja objavljenih poslova kroz stvarno proteklo vrijeme. Kursor se računa modulo 1.440.000. Percentili koriste nearest rank. Srednji FPS ne garantuje da svaki grafički frame stane u 16,67 ms.

## Low Latency u finalnom buildu

[Finalni frameovi 512](faza-7-integrated-512.csv) i [rezime](faza-7-integrated-512-summary.csv), isti Intel UHD i putanja, 512 3+3, 5,935 s inicijalizacije i 3 s zagrijavanja. Program je završio sa kodom 0.

| Metrika | Rezultat |
|---|---:|
| Frameovi ukupno / steady state | 3.827 / 3.682 |
| FPS | 61,364 |
| Mean / P95 / P99 / maksimum ms | 16,296 / 33,403 / 41,283 / 162,783 |
| Direktna obrada / trasiranje ms | 0,561 / 54,427 |
| Starost prvog IR mean / max ms | 193,78 / 446 |
| Objave u sekundi | 7,451 |
| Underrun / DSP / callback / odbačeni poslovi | 0 / 0 / 0 / 0 |
| Napredak svakog kursora | 2.878.976 uzoraka |
| Koraci izvan višekratnika bloka | 0 za sva četiri |
| CPU / vrh radnog skupa | 21,25% / 1.267.836 KiB |

Rezultati dolaze iz zasebnih pokretanja i verzija konstruktora. Nije izolovan utjecaj samog audio bloka na FPS. Obje serije imaju rijetke duge grafičke frameove, uz uredno napredovanje zvuka. Za obradu nove serije korištene su komande Integrated.exe cpu 60 128 512 i python scripts/integrated-summary.py cpu 512.

~~~powershell
cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release -DACOUSTICS_ENABLE_CUDA=OFF -DACOUSTICS_ENABLE_OPENMP=OFF -DFETCHCONTENT_FULLY_DISCONNECTED=ON
cmake --build build --target Integrated TestApp --parallel 4
./build/test-app/Integrated.exe cpu 60 128 1024
python scripts/integrated-summary.py cpu 1024
~~~

Kod prvog builda bez lokalnih zavisnosti ukloniti FETCHCONTENT_FULLY_DISCONNECTED. Posljednji parametar je veličina audio bloka. Za Low Latency koristiti 512 u obje zadnje komande. Broj 128 označava CUDA blok i ne utiče na CPU. Izlazni CSV fajlovi u korijenu koriste ime režima pa ih treba sačuvati prije narednog mjerenja. Za čujnu demonstraciju pokrenuti ./build/test-app/TestApp.exe, izabrati povezanu Shoebox scenu i Real-Time Acoustics.
