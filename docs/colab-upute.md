# Colab | CUDA validacija

## 1. Lokalni paket

Preporučeni ulaz je ZIP jer prihvata i lokalne izmjene koje git još ne prati. PowerShell iz korijena repozitorija, uz postojeće zavisnosti u build.

```powershell
cmake -S . -B build -G "MinGW Makefiles" -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DCMAKE_BUILD_TYPE=Release -DACOUSTICS_ENABLE_CUDA=OFF -DACOUSTICS_ENABLE_OPENMP=OFF
cmake --build build --target LiveSpaceTests --parallel 4
if ($LASTEXITCODE) { throw 'Neuspjesan build' }
./build/test-app/LiveSpaceTests.exe --export-geometry build/coupled.tri
if ($LASTEXITCODE) { throw 'Neuspjesan izvoz scene' }
python scripts/prepare-colab.py
if ($LASTEXITCODE) { throw 'Neuspjesno pakovanje' }
Get-FileHash build/PRS-Realtime.zip -Algorithm SHA256
```

Izvoz treba lokalni GL kontekst i originalne resurse. Otvara nevidljivi prozor, poredi arhitekturu i sofu s render objektima, provjerava prisustvo dodatnog namještaja i broj 49.944, zapisuje svjetske koordinate i ID materijala. Biblioteka koristi iste tvorničke ID-eve iz spakovanog izvornog koda. Ako mijenjate materijale u kodu, izvozite ponovo.

Skripta provjerava CRC i pakuje CMake, izvore sa diska, glad, Neon City glTF i binarne podatke za validaciju i coupled.tri. Ne uključuje git istoriju, tajne, velike teksture ni pjesme. Ovo je paket za headless akustiku. Za TestApp i audio testove koristi se puni lokalni projekat. Ne koristiti git archive HEAD za nesačuvane izmjene.

## 2. Pokretanje

1. Na Google Colabu otvoriti notebooks/PRS_CUDA_Realtime_Validation.ipynb. Odabrati GPU runtime, po mogućnosti T4, i pokrenuti sve ćelije redom.
2. Ostaviti REPO prazan i odabrati build/PRS-Realtime.zip kada se pojavi birač. Alternativno, za javno dostupnu ažuriranu granu unijeti javni HTTPS URL bez tajni. Grana je feature/realtime-acoustics. Ako nema coupled.tri u toj grani notebook traži zaseban upload tog fajla. Merge na dev nije potreban.
3. Prva ćelija zaustavlja rad bez GPU-a, nvcc ili podrške za odabrani SM. T4 koristi 75, ostali uređaji vlastiti SM. Pregledati nvidia-smi, toolkit i kompajler. Postojeća T4 referenca koristila je CUDA 13. Novi CMake dopušta i 12.x zbog Colab okruženja. Kompatibilnost te verzije još nije potvrđena. Linux build koristi Ninja, X11/GL razvojna zaglavlja za zajedničku biblioteku i nema WinMM. Nije potreban X server za pokretanje benchmarka. Zavisnosti FetchContent zahtijevaju internet.
4. Pregledati testove i preuzeti PRS-CUDA-results.zip. Ako preuzimanje ne počne, ponoviti download_results() ili preuzeti ZIP iz prikazane radne putanje. Kod greške konfiguracije ili builda notebook pakuje do tada prikupljene logove. Kod neuspjeha testa pokreće i ostale dijagnostike pa označava neuspjeh.

## 3. Šta vratiti

Vratiti cijeli PRS-CUDA-results.zip. Očekuju se nvidia-smi.log, device.log, nvcc.log, architectures.log, compiler.log, configure.log, build.log, source-sha256.txt ili commit.log, AcousticsCudaTests.log, all.log, cuda.log, cuda-optimized.log, scheduler.log, faza-5-cuda-transmission.csv, frames.csv, updates.csv, motion.csv, cold.csv, faza-6-gpu-realtime.csv, budget.png i summary.json. Ako izvršavanje stane ranije, vratiti dostupne logove i tekst zadnje greške.

Glavna konfiguracija zahtijeva najmanje 768 aktivnih uzoraka. Posebno pregledati maksimum i broj prekoračenja, hladni upload, broj frameova po ažuriranju, starost IR-a i RT60. Prolazak funkcionalnih testova ne potvrđuje 1 ms. Stvarni prikaz sa simultanim renderingom i slušni test se izvode zasebno.
