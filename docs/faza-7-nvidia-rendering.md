# NVIDIA · zajednički rendering i akustika

Status PENDING_RENDER_VALIDATION. Koristiti cijeli lokalni radni direktorij sa assets i WAV snimcima. Colab ZIP je namjerno manji i ne sadrži sve resurse za grafičku aplikaciju. Potrebni su Windows s aktivnim desktopom, OpenGL 4.3, podržani MSVC i CUDA Toolkit, WinMM uređaj za 48 kHz i CMake. U Developer PowerShell iz korijena projekta pokrenuti sljedeće komande. native bira arhitekturu lokalnog NVIDIA GPU-a. Za T4 može se zadati 75.

~~~powershell
cmake -S . -B build-nvidia -G "Visual Studio 17 2022" -A x64 -DACOUSTICS_ENABLE_CUDA=ON -DACOUSTICS_ENABLE_OPENMP=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-nvidia --config Release --target Integrated TestApp AcousticsCudaTests AcousticsValidationTests --parallel 4
./build-nvidia/src/Release/AcousticsCudaTests.exe
./build-nvidia/src/Release/AcousticsValidationTests.exe --backend cuda-optimized
./build-nvidia/test-app/Release/Integrated.exe render 60 128
./build-nvidia/test-app/Release/Integrated.exe cpu 60 128
./build-nvidia/test-app/Release/Integrated.exe cuda 60 128
./build-nvidia/test-app/Release/Integrated.exe budget 60 64
python scripts/integrated-summary.py render cpu cuda budget
./build-nvidia/test-app/Release/TestApp.exe
~~~

Provjeriti da GL_RENDERER u ispisu navodi isti NVIDIA adapter kao CUDA device 0. Na hibridnom laptopu dodijeliti programu odgovarajući GPU u Windows Graphics settings. Izlaz 7 znači da CUDA nije dostupna. Sačuvati rezultate prije svakog ponavljanja jer imena zavise od režima. Za završni test odabrati do 600 s i iste parametre u sva četiri poziva. Blok može biti 64, 128 ili 256. Pokazna aplikacija nudi ručni izbor CUDA block.

Integrated renderuje u skrivenom 1280×720 GL prozoru. Isti Renderer obrađuje stvarne objekte, HDR framebuffer i osvjetljenje. glFinish čeka završetak GL rada i ograničava dubinu reda. Režim nema ImGui, prikaz završne postprocesirane slike ni VSync. Ovaj test služi za poređenje opterećenja. Posebno provjeriti interaktivni TestApp. Render koristi istu scenu bez pokretanja zvuka. CPU koristi Auto. CUDA poziva monolitni Step po izvoru i kreditu. Budget poziva Wave. Oba GPU režima koriste jedan kredit po novoj reviziji. Izvori zadržavaju originalni raspored pri inicijalizaciji. U aktivnim akustičkim režimima prvi izvor prati istu sinusoidu.

integrated-MODE.csv sadrži svaki grafički frame, credits-MODE.csv završene GPU poslove sa revizijom dodijeljenog framea. Skripta sabira sve radove po reviziji, uključuje nule za neaktivne frameove u budget-MODE.csv i odvaja aktivne korake u summary-MODE.csv. GPU vrijeme je raspon događaja plus hladni upload. CPU submit nije dodatno GPU vrijeme. Hladni frameovi imaju negativni time_s. Broj all_over uključuje zagrijavanje. Prijaviti i maksimalni interval i broj prekoračenja.

Atribucija kreditu nije fizička vremenska intersekcija intervala na dva GPU reda. Za dokaz istovremenosti provjeriti vremensku liniju CUDA i OpenGL u NVIDIA Nsight Systems uz isti scenarij. Headless T4 i Intel UHD podaci ne zamjenjuju tu provjeru.
