# Završno stanje Faza 0–7

Aktuelna grana je feature/realtime-acoustics. GPU dokazi obuhvataju tri arhivirane T4 iteracije. Završna Wavefront implementacija je prihvaćena. Strogi maksimum ostaje zaseban kriterij.

| Faza | Status | Dokaz i granica |
|---|---|---|
| 0 audit i profil | VALIDATED_CPU | [Tok podataka i mjerenja](faza-0-audit.md) |
| 1 nezavisni izvori i odvojeni ehogrami | VALIDATED_CPU | [Broj zraka i odzivi](faza-1-izvori.md), ShoeboxSourceTests |
| 2 kontinuirani audio | VALIDATED_CPU | [Mixer i WinMM](faza-2-audio-engine.md), LiveAudioTests |
| 3 particionisana konvolucija | VALIDATED_CPU | [FFT](faza-3-streaming-fft.md), StreamingTests |
| 4 pokret, promjene IR i režim CPU | VALIDATED_CPU | [LiveSpace](faza-4-realtime.md), [stabilni WinMM](faza-7-device.csv) |
| 5 transmisija, više izvora i keš na T4 | VALIDATED_GPU | [Arhiva I](baseline-t4/PRS-CUDA-results.zip) i [II](baseline-t4-2/iteration2.zip), četiri funkcionalna prolaza po arhivi |
| 6 adaptive, whole, Wavefront II | VALIDATED_GPU | [Puna matrica](baseline-t4-2/full.csv) i [quick](baseline-t4-2/quick.csv) |
| 6 strogi maksimum ≤1 ms | FAILED | 13/56.019 statičkih prekoračenja, 2/7.194 u kretanju s inicijalizacijom |
| 6.3 optimizacija memorije i podešavanje | VALIDATED_GPU | [T4](baseline-t4-final/ranking.csv), 64 niti i 750 µs, ručni izbor očuvan |
| 7.1 audio 1024 4+3 i 512 3+3 | VALIDATED_CPU | [Screening i WinMM](faza-7-audio-latency-final.md) |
| 7.1 audio 1024 4+2 i 256 4+3 | FAILED | Oba imaju nedovoljan napredak kursora, 256 ima i 145 underruna |
| 7.1 promjena režima u UI-u | IMPLEMENTED | Stop pa nova sesija, ne mijenja se plan za vrijeme obrade |
| 7.1 fizička latencija | NOT_RUN | Potreban je loopback |
| 7.2 integrisani CPU i Intel UHD | VALIDATED_CPU | [Frameovi i provjera](faza-7-integrated-validation.md) |
| 7.3 završni notebook | IMPLEMENTED | [Colab](../notebooks/PRS_CUDA_Final_Validation.ipynb), lokalno provjeren Python i paket |
| 7.3 završno GPU mjerenje ≥4 Hz | VALIDATED_GPU | [Rezultati](final-performance-summary.md), 4,033 i 4,050 Hz, bez prekoračenja nakon prvog koraka kretanja |
| 7.4 NVIDIA OpenGL uz CUDA | PENDING_RENDER_VALIDATION | [Komande i protokol](faza-7-nvidia-rendering.md) |
| 7.5 izvještaj i priprema odbrane | IMPLEMENTED | [Performanse](final-performance-summary.md), [odbrana](final-defense-guide.md) |
| Ručno slušanje | PENDING_USER_AUDIO_TEST | Provjeriti oba režima sa slušalicama, rotaciju, zid, vrata, mute/solo i klikove pri promjenama |

## Paket

T4 je izvršio paket build/PRS-Realtime.zip sa SHA-256 61D0680B80F1DBFBFCCD500ACB91827A6F37A2EAEAFE3FB492FF1D5CF7787182 i eksplicitnim parametrima 64/750. Nakon toga su lokalno postavljeni isti zadani parametri. Izvorni Colab paket ostaje nepromijenjen. SHA-256 [arhive rezultata](baseline-t4-final/PRS-CUDA-final-results.zip) je 1ac65285a5701473a38c80ad4d351545fa614eca011f19c6f918a7a2c013e7e0.

## Lokalna regresija

Release bez CUDA, CTest 6/6, 73,03 s. Dodatni --backend all je prošao. Postojeći zasebni live-omp.exe je prošao sa Scalar, SSE2 i AVX2 uključujući dva izvora kroz zid. OpenMP nije omogućen u lokalnom glavnom GUI buildu. AuralizationDemo sa romanija.wav i --backend serial završio je sa kodom 0. U build/screen su output-dry.wav od 5.760.044 bajta i output-reverb.wav od 6.144.040 bajtova. Nakon uvođenja podesivih konstruktora ponovo su izgrađeni TestApp, Integrated i tri audio testa. Završni StreamingTests, LiveAudioTests i LiveSpaceTests prošli su 3/3 za 7,18 s. Host adapter CUDA logike je prošao lokalnu provjeru. To je CPU izvršavanje, bez NVCC i bez mjerenja GPU-a.

~~~powershell
cmake --build build --target TestApp Integrated LiveSpaceTests StreamingTests LiveAudioTests AcousticsStepTests AcousticsValidationTests ShoeboxSourceTests AcousticsSerialBench AuralizationDemo --parallel 4
ctest --test-dir build -C Release --output-on-failure
./build/src/AcousticsValidationTests.exe --backend all
./build/live-omp.exe
./build/src/AcousticsSerialBench.exe --variant all --rays 50000 --warmup 1 --repeats 3 --no-audio --direct-sound
./build/src/AuralizationDemo.exe assets/audio/romanija.wav --backend serial
python scripts/prepare-colab.py
./build/test-app/TestApp.exe
~~~

Za izgradnju izolovanog OpenMP testa vidjeti [MinGW komande](faza-7-validacija.md). Nakon promjene postavki izgrađeni su TestApp, Integrated i LiveSpaceTests u Release CPU-only konfiguraciji. LiveSpaceTests uključuje provjeru 64/750 i prošao je 1/1 za 5,01 s. Nije ponavljan Colab. Preostaju NVIDIA rendering i ručno slušanje.
