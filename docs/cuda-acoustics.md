# CUDA akustičko trasiranje

## Arhitektura

`Simulator::Run` s eksplicitnim `ExecutionBackend::Cuda` pokreće jedan kernel po aktivnom izvoru. Jedna CUDA nit emituje i prati jednu zraku do njenog završetka. RNG je deterministički po seedu, originalnom indeksu izvora i indeksu zrake. Omni koristi preciznu Fibonacci sferu, Cone uzorkuje prostorni ugao s težinom usmjerenosti, a Parallel koristi Vogelov disk.

CPU gradi binarni SAH BVH i pakuje čvorove, trouglove i materijale za uređaj. Kernel traži najbližu površinu, obrađuje presjek segmenta s oba uha, zasjenjenje glavom, apsorpciju zraka i raspodjelu energije tetive u vremenske binove. Svih sedam oktavnih opsega ostaje u FP32. Pri odbijanju koristi reflektovani udio iz `ReflectedEnergy()`, nakon apsorpcije i transmisije na površini. Scattering bira spekularni ili kosinusno difuzni smjer. Russian roulette skalira energiju preživjele putanje. Postojeća CPU funkcija može dodati deterministički direktni Omni zvuk jednom po aktivnom izvoru. Tada kernel preskače doprinos Omni segmenta prije prvog odbijanja u ehogramu.

Kernel vraća binauralni ehogram i brojače u postojeće host strukture. Kad ga aplikacija traži, debug izlaz uzorkuje do 200 putanja kroz aktivne izvore. Benchmark koristi specijalizaciju kernela bez debug zapisa. Sinteza impulsnog odziva, konvolucija i upis WAV-a koriste isti CPU pipeline kao kod ostalih backenda.

## Četiri optimizacije

| Optimizacija | Ponašanje |
|---|---|
| Cache scene | Isti `Simulator` zadržava GPU geometriju i materijale. `BVH::Build` i `Clear` invalidiraju geometriju. Promjena biblioteke materijala, uključujući dodjelu biblioteke iste veličine, invalidira materijale. Izvore pakuje svaki prolaz, a prijemnik i postavke šalje po vrijednosti pri pokretanju kernela. |
| Ponovno korištenje buffera | Zadržava radne GPU i host buffere. Aktivni dio određuje reset i transfer. Veći prolaz proširuje kapacitet, a manji ga ponovo koristi. `Simulator::ResetCudaResources()` oslobađa zadržane resurse. |
| Direct traversal | Na malim scenama direktno testira trouglove. Za jednako udaljene pogotke koristi referentni BVH radi istog redoslijeda izbora površine. Veće scene u automatskom režimu prolaze kroz binarni BVH. |
| Skraćeni prijenos ehograma | GPU prati konzervativni interval binova po uhu i CPU preuzima odgovarajuće raspone za svih sedam opsega. Ehogram zadržava punu dužinu i rezoluciju, uključujući CPU direktni zvuk izvan prenesenih raspona. Puni izlaz od 2 s na 48 kHz nosi 5.376.000 bajtova energije, plus statistike i status. Dobitak zavisi od vremenske raspodjele pogodaka. |

`Settings::UseOptimizedCuda()` postavlja **128 niti po bloku**, uključuje cache, ponovno korištenje buffera i skraćeni prijenos te bira **Direct do 48 trouglova uključivo, BVH iznad 48**. Grafička aplikacija koristi ovaj preset pri eksplicitnom odabiru CUDA-e. Referentni `Settings` i dosadašnje pojedinačne benchmark opcije ostaju dostupni.

## Eksperimentalni izbor na Tesla T4

Za T4 je odabrano 128 niti po bloku. Opcija `--cuda-block` omogućava ponavljanje mjerenja sa 64, 128, 256 i 512 niti. Izabrana konfiguracija daje sljedeće medijane ukupnog vremena trasiranja. Referentne i optimizovane brojke su izmjerene na Colabu.

| Zraka | Referentni CUDA, ms | Optimizovani CUDA, ms |
|---:|---:|---:|
| 50.000 | 7,208 | 2,296 |
| 100.000 | 7,946 | 3,259 |
| 250.000 | 12,362 | 5,352 |
| 500.000 | 20,676 | 9,854 |
| 1.000.000 | 23,188 | 19,056 |

Kombinovani režim za milion zraka je približno **1,22×** brži od početne CUDA implementacije. Ponovljena mjerenja Neon Cityja s 49.304 trougla daju približno **1,38×** dodatno ubrzanje.

| Trouglova pri 100.000 zraka | BVH, ms | Direct, ms |
|---:|---:|---:|
| 12 | 4,183 | 3,774 |
| 48 | 11,215 | 6,650 |
| 192 | 15,420 | 18,202 |
| 768 | 20,770 | 67,108 |

Prag 48 je najveća izmjerena tačka na kojoj je Direct bio brži, a BVH je već pobijedio na 192 trougla. Prag je konzervativan izbor za ispitane scene i T4.

| Nsight Compute | Prije | Poslije |
|---|---:|---:|
| Compute throughput | 80,12% | 80,98% |
| Memory throughput | 60,77% | 43,91% |
| L1/TEX throughput | 65,44% | 47,26% |
| L2 throughput | 10,86% | 2,72% |
| Achieved occupancy | 85,61% | 85,53% |
| Registri po niti | 72 | 72 |
| Profilirano trajanje kernela | 41,73 ms | 38,07 ms |

Nsight Systems za četiri prolaza uključujući warmup bilježi `cudaMalloc` 32 → 9, `cudaFree` 32 → 9, H2D približno 5,74 KB → 1,66 KB i D2H približno 21,50 MB → 9,10 MB. Profilirano trajanje kernela i medijan zidnog vremena dolaze iz odvojenih mjerenja.

## Build i validacija

CPU-only build sa `ACOUSTICS_ENABLE_CUDA=OFF` ne traži CUDA Toolkit. CUDA konfiguracija traži Toolkit 13.0 ili noviji i NVIDIA uređaj za izvršavanje. Arhitektura 75 je zadana za T4. Za drugi uređaj odaberi odgovarajući `CMAKE_CUDA_ARCHITECTURES`. Trenutno se koristi uređaj 0. Eksperimentalna platforma bila je T4, nvcc 13.0.88, GCC 13.3, CMake 3.31 i Ninja. CUDA zahtjev na nedostupnom uređaju ili u CPU-only buildu daje grešku. Kernel koristi standardnu CUDA matematiku, a BVH priprema i obrada zvuka ostaju na CPU-u.

```bash
b=build/colab-cuda-final
cmake -S . -B "$b" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DACOUSTICS_ENABLE_CUDA=ON -DACOUSTICS_ENABLE_OPENMP=ON \
  -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DCMAKE_CUDA_HOST_COMPILER="$(command -v g++)"
cmake --build "$b" --parallel 2 --target \
  AcousticsCudaTests AcousticsValidationTests AcousticsStepTests AcousticsSerialBench AuralizationDemo
"$b/src/AcousticsCudaTests"
"$b/src/AcousticsValidationTests" --backend cuda
"$b/src/AcousticsValidationTests" --backend cuda-optimized
```

Testovi provjeravaju RNG, pojedinačne putanje, promjenu scene i materijala, veličinu buffera, energiju po uhu i opsegu, debug putanje i izbor strategije na 48 i 49 trouglova. Fizička validacija obuhvata ITD, ILD, RT60 i poređenje brojača i energije oba GPU režima na Neon Cityju. Na kontrolisanim CPU/GPU scenama vrijedi prethodna tolerancija integrisane energije `1e-9 + 2e-4 × referentna energija`. Za poređenje CUDA konfiguracija vrijedi `1e-9 + 1e-5 × referentna energija`. Red FP32 atomskih sabiranja može promijeniti posljednje bitove. Na geometrijskim ivicama promjena zaokruživanja može promijeniti presjek ili ulazni bin. Poznati Linux WAV playback slučaj u `AcousticsStepTests` ostaje odvojen od CUDA validacije.

## Benchmark i kontrolisano poređenje

`--variant cuda` i eksplicitni `--cuda-preset reference` zadržavaju prvobitne podrazumijevane vrijednosti. Za reprodukciju pojedinačnih eksperimenata i dalje se mogu neovisno uključiti `--cuda-scene-cache`, `--cuda-reuse-buffers`, `--cuda-trim-output` i `--cuda-traversal bvh|direct|auto`. Referentni `auto` koristi prag 12. Preset `optimized` koristi 48. Eksplicitni `--cuda-block`, `--cuda-direct-limit` i `--cuda-traversal` imaju prednost nad presetom bez obzira na redoslijed argumenata.

```bash
bench="$b/src/AcousticsSerialBench"
mkdir -p "$b/results"
common=(--seed 42 --warmup 1 --repeats 5 --no-audio)
"$bench" "${common[@]}" --suite --variant cuda --cuda-preset optimized \
  --cuda-run warm --csv "$b/results/cuda-optimized.csv"
"$bench" "${common[@]}" --suite --variant cuda --cuda-preset reference \
  --csv "$b/results/cuda-reference.csv"
neon=assets/models/gltf/dragon_gate_inn_with_neon/scene.gltf
for preset in reference optimized; do
  "$bench" "${common[@]}" --rays 100000 --variant cuda --cuda-preset "$preset" \
    --neon "$neon" --csv "$b/results/neon-$preset.csv"
done
```

`--cuda-run cold` uključuje novu alokaciju, upload i oslobađanje resursa u svaki uzorak; CUDA kontekst ostaje aktivan. `warm` predgrijava uključene cacheove. Dodatni `.cuda-v3.csv` čuva fazna vremena, zidno vrijeme, bajtove, alokacije radnih buffera i stvarni traversal. `--direct-sound` uključuje deterministički Omni doprinos, dok `--direct-only` postavlja broj odbijanja na nulu.

Za upareno poređenje koristi identičan seed, geometriju i broj zraka. Serial koristi obje zastavice u nastavku uz isključen OpenMP. SSE2, AVX2 i CUDA već koriste isti cjelobrojni RNG po zraci i usklađeni redoslijed izvlačenja pri odbijanju. SSE2, AVX2 i CUDA koriste preciznu Fibonacci emisiju, uz moguće numeričke razlike između skalarne i vektorske matematike. OpenMP preko AVX2 koristi isti AVX2 worker. Skalarni OpenMP koristi drugačiji redoslijed RNG uzoraka od uparenog Serial režima.

```bash
paired=(--rays 1000000 --seed 42 --warmup 1 --repeats 5 --no-audio)
"$bench" "${paired[@]}" --variant serial --matched-rng --matched-emission
"$bench" "${paired[@]}" --variant sse2
"$bench" "${paired[@]}" --variant avx2
"$bench" "${paired[@]}" --variant avx2 --openmp --threads 2 --schedule static
"$bench" "${paired[@]}" --variant cuda --cuda-preset optimized
```

## Grafička aplikacija i headless WAV

U kartici **Acoustics** odaberi **CUDA** i pokreni **Run Simulation**. Aplikacija zadržava simulator između prolaza. Promjene svjetla, kamere i prijemnika ulaze u sljedeći poziv bez ponovne izgradnje BVH-a. Promjena sastava geometrije, transformacije ili ID-ja akustičkog materijala obnavlja BVH. Promjena biblioteke akustičkih materijala osvježava GPU tablicu materijala. Promjena scene oslobađa njen simulator i GPU resurse. Privremeni prelazak na CPU zadržava resurse iste scene za naredni CUDA prolaz.

**Show ray paths** prikazuje vraćene debug segmente. **Simulate & Play** ponovo izvodi simulaciju i koristi njen odziv za stereo konvoluciju. Za praktičnu provjeru na NVIDIA računaru ponovi prolaz nakon pomjeranja izvora i prijemnika, izmijeni transformaciju ili akustički materijal objekta, pa prebaci backend CPU → CUDA. CPU-only aplikacija pri eksplicitnom izboru CUDA-e prikazuje grešku. Za build grafičke aplikacije s CUDA podrškom koristi `cmake --build "$b" --parallel 2 --target TestApp` u istoj konfiguraciji. Pokretanje aplikacije traži grafičko okruženje s OpenGL podrškom; headless WAV demonstracija se pokreće iz komandne linije.

Headless demonstracija simulira shoebox, sintetizira odziv i zapisuje stereo `output-reverb.wav` i suhi komparator `output-dry.wav` u radni direktorij. Reprodukcija je opcionalna. Optimizovani CUDA režim zahtijeva uspješan launch prije sinteze.

```bash
root="$PWD"
mkdir -p "$b/wav-demo"
(
  cd "$b/wav-demo"
  "$root/$b/src/AuralizationDemo" "$root/assets/audio/PhoneSound_mono.wav" --backend cuda
)
```
