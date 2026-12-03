# SIMD vektorizacija akustičnog ray tracinga — Tehnička dokumentacija

Ovaj dokument pruža detaljan tehnički opis cjelokupne SIMD vektorizacije implementirane u modulu akustičnog ray tracinga (`src/include/acoustics/` i `src/opengl/acoustics/`), uključujući arhitekturne odluke, strukture podataka i poravnanje u memoriji, matematičke aproksimacije, algoritme za prolazak BVH stabla i praćenje paketa zraka, prenosivost između procesora, testove i izmjerene benchmark rezultate, te ugovor za nadolazeću multi-core paralelizaciju.

---

## 1. Pregled arhitekture (Hibridni dvonivovski SIMD)

Kod Monte Carlo praćenja zvuka (`maxBounces = 50`), poslije svega 2–3 difuzna odbijanja zrake iz istog snopa raspršuju se u potpuno različite dijelove prostorije (*ray divergence*). Zbog toga se u ovom projektu koristi **dvonivovski hibridni SIMD model**:

1. **Nivo A — "1 zraka protiv 4 geometrijska elementa" (SSE2, 128-bitni `XMM` registri):**
   - **Listovi BVH-a (`TrianglePacket4`):** jedna zraka istovremeno testira do 4 trougla bez grananja (*branchless* Möller–Trumbore).
   - **Široko stablo (`BVH4Node`):** jedna zraka istovremeno testira 4 podređene AABB kutije (*slab test*), sortira pogotke od najbližeg ka najdaljem i odbacuje udaljene čvorove sa steka (*stack culling*).
   - Pošto je SSE2 obavezan dio x86-64 ISA od 2003. godine, Nivo A radi na **100% x86-64 procesora**, čak i bez AVX2 podrške, i potpuno je otporan na difuznu divergenciju.

2. **Nivo B — "8 zraka odjednom" + "8 oktavnih opsega odjednom" (AVX2 + FMA, 256-bitni `YMM` registri):**
   - **Spektralna širina (`OctaveBands`):** prošireno sa 7 na 8 `float`-ova (`alignas(32)`), pa energetska aritmetika i ISO 9613-1 apsorpcija vazduha (`Exp8`) obrađuju svih 7 opsega u jednoj AVX2 operaciji.
   - **Paket zraka (`RayBatch8`):** SoA (*Structure of Arrays*) na steku radničke funkcije (`608` bajtova), paralelni RNG (`SimdRng8`), paralelna emisija za sva 3 tipa izvora, paralelna detekcija sfera ušiju i glave (`CheckReceiver8` sa *fast-path* preskokom), paralelna refleksija / difuzno rasipanje, Ruski rulet i lokalni *Ray Regeneration*.

```
Simulator::Run(...)
  ├── ExecutionBackend::Serial ──▶ Skalarna referenca (std::mt19937, 1 zraka, binarni/BVH4)
  ├── ExecutionBackend::Sse2   ──▶ TraceRayRangeSse2 (SimdRngScalar, BVH4 + TrianglePacket4, SSE2 OctaveBands)
  └── ExecutionBackend::Avx2   ──▶ TraceRayRangeAvx2 (RayBatch8, SimdRng8, AVX2/FMA, Ray Regeneration, BVH4)
```

---

## 2. Hardverska prenosivost i Runtime CPU Dispatch

Da bi isti izvršni fajl radio na svim računarima (uključujući starije CPU-e bez AVX2 i non-x86/ARM64 sisteme) bez `SIGILL` / `0xC000001D` rušenja:

### 2.1 Per-file CMake kompajliranje ([src/CMakeLists.txt](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/CMakeLists.txt#L69-L79))
Zastavice za AVX2 i FMA **nikada** se ne primjenjuju globalno na `RendererLib`. Isključivo jedna translacijska jedinica — `opengl/acoustics/AcousticSimulationAVX2.cpp` — dobija `/arch:AVX2` (MSVC) ili `-mavx2;-mfma` (GCC/Clang), i to isključivo kada je ciljna arhitektura `x86_64|AMD64|amd64|i686|x86`. Ostatak biblioteke, OpenGL renderer i `Simulator::Run` dispečer koriste bazni ISA skup instrukcija.

### 2.2 Detekcija u vremenu izvršavanja ([CpuCapabilities.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/CpuCapabilities.h), [CpuCapabilities.cpp](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/opengl/acoustics/CpuCapabilities.cpp))
- `CpuSupportsSse2()`: na `x86_64` / `_M_X64` uvijek vraća `true`; na 32-bitnom `x86` provjerava CPUID leaf 1 bit 26 (`SSE2`); na ostalim arhitekturama vraća `false`.
- `CpuSupportsAvx2AndFma()`:
  - **GCC / Clang (`x86`/`x86_64`):** poziva `__builtin_cpu_init()` i provjerava `__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")`.
  - **MSVC:** preko `<intrin.h>` provjerava CPUID leaf 1 (`AVX` bit 28, `FMA` bit 12, `OSXSAVE` bit 27), zatim preko `_xgetbv(0)` verifikuje da OS čuva i `XMM` i `YMM` registre (`(xcr0 & 0x6) == 0x6`), i na kraju u CPUID leaf 7 subleaf 0 provjerava `AVX2` bit 5.
  - **Non-x86 (npr. ARM64):** uvijek vraća `false`.
- `ResolveExecutionBackend(ExecutionBackend requested)`: ako je zatražen `Auto` ili `Avx2` na procesoru bez AVX2+FMA, bezbjedno pada na `Sse2` (ili `Serial` ako nema SSE2). `Settings::backend` podrazumijevano je `ExecutionBackend::Auto`.

### 2.3 Arhitekturni `#ifdef` oklop i ODR izolacija
- Svi vektorski intrinzici u zaglavljima zaštićeni su makroima `ACOUSTICS_HAS_SSE2` i `ACOUSTICS_HAS_AVX2` u [SimdMath.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/SimdMath.h#L6-L17).
- Zajednički šabloni za prolazak BVH4 stabla u [BVHTraversal.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/BVHTraversal.h#L13-L17) smješteni su u `inline namespace avx2_isa` (kada je `ACOUSTICS_HAS_AVX2 == 1`) odnosno `inline namespace baseline_isa` (kada je `0`). Time se garantuje različit *mangled name* između `BVH.cpp` i `AcousticSimulationAVX2.cpp` i sprječava bilo kakvo ODR miješanje instrukcija.

---

## 3. Osnovna SIMD matematika i MXCSR kontrola ([SimdMath.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/SimdMath.h))

### 3.1 Tipovi `Float4` / `Int4` (SSE2) i `Float8` / `Int8` (AVX2)
- `alignas(16)` omotači oko `__m128` / `__m128i` i `alignas(32)` omotači oko `__m256` / `__m256i`.
- Jedinstven interfejs za poravnate/neporavnate učitavanja i upise (`Load`, `LoadU`, `Store`, `StoreU`), aritmetiku, poređenja, maskiranje (`MoveMask`), grananje bez `if`-a (`Blend(mask, a, b)` koje vraća `a` tamo gdje je MSB maske postavljen, a `b` inače) i `Fma(a, b, c)`.
- Napomena za `Blend` kod `Float4`: na starijem SSE2 bez SSE4.1 koristi `_mm_or_ps(_mm_and_ps(mask, a), _mm_andnot_ps(mask, b))`, dok sa `__SSE4_1__` koristi `_mm_blendv_ps`; za `Float8` koristi `_mm256_blendv_ps`.

### 3.2 Brze transcendentne funkcije (`ExpImpl`, `SinCosImpl`, `AcosImpl`)
Implementirane šablonski preko `FloatVec` i `IntVec` za 4 i 8 traka istovremeno:

1. **`Exp4` / `Exp8` ($e^x$):**
   - Ulaz se ograničava na $[-87.0, 88.0]$ čime se izbjegavaju denormali i prelijevanje eksponenta.
   - Koristi identitet $e^x = 2^{n} \cdot 2^{f}$ gdje je $n = \text{round}(x \cdot \log_2 e)$, a ostatak $r = x - n \ln(2)$ se računa pomoću **Cody–Waite** podjele ($\text{kLn2Hi} = 0.693145751953125$, $\text{kLn2Lo} = 1.428606765330187045 \times 10^{-6}$) radi očuvanja preciznosti za velike negativne ulaze.
   - Za $2^f$ na $[-0.5, 0.5]$ koristi se **Remez minimax polinom 5. stepena** sa $c_0 = 1.0$ (tako da $\exp(0) = 1.0$ bude egzaktno).
   - Faktor $2^n$ konstruiše se direktno bit-shiftom IEEE-754 eksponenta: `(ni + 127) << 23`.
   - Izmjerena maksimalna relativna greška na $[-80, 0]$ u odnosu na `std::exp`: `2.95e-7` za `Exp4` i `2.79e-7` za `Exp8` (prag plana $< 10^{-5}$).

2. **`SinCos4` / `SinCos8` ($\sin x, \cos x$ istovremeno):**
   - Cephes / `sse_mathfun` trostepena Cody–Waite redukcija opsega po $\pi/4$ sa predznakom kvadranta i zamjenom minimax polinoma sinusa i kosinusa na $[-\pi/4, \pi/4]$.
   - Izmjerena maksimalna apsolutna greška na $[-200, 200]$: `5.96e-8` (prag $< 2 \times 10^{-5}$).

3. **`Acos4` / `Acos8` ($\arccos x$):**
   - Korištena pri izračunavanju kardioidnog opadanja kod `SpotLight` (`Cone`) izvora. Koristi simetriju $|\cdot|$, Horner polinom i $\sqrt{1 - |x|}$.
   - Izmjerena maksimalna apsolutna greška na $[-1, 1]$: `6.76e-5` (prag $< 10^{-4}$).

### 3.3 `ScopedDenormalsOff` (FTZ / DAZ RAII čuvar)
U konstruktoru spašava `MXCSR` registar tekuće niti i uključuje `_MM_FLUSH_ZERO_ON` (FTZ) i `_MM_DENORMALS_ZERO_ON` (DAZ, ili bit `0x0040` ako makro nije definisan), a u destruktoru vraća prethodni `MXCSR`. Time eksponencijalno slabe zrake (`energy` blizu $10^{-38}$) nikada ne upadaju u sporu mikro-kod obradu subnormalnih brojeva. Poziva se **unutar** `TraceRayRangeAvx2`, `TraceRayRangeSse2` i batch evaluatora.

---

## 4. Vektorizovani spektralni opsezi i redukcija ([AcousticMaterial.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/AcousticMaterial.h), [AcousticSimulation.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/AcousticSimulation.h))

1. **`OctaveBands` (`alignas(32)`, 32 bajta):**
   - 7 ISO 3382-1 frekvencijskih opsega (125 Hz – 8 kHz) + 8. padding element `values[7]` koji svi konstruktori, skalarni operatori (`*`, `*=`), `Clamped`, `ReflectedEnergy()` i `AttenuateAtDistance()` drže strogo na `0.0f` pomoću maske `(-1,-1,-1,-1,-1,-1,-1, 0)`.
   - `Average()` i `MaxEnergy()` posmatraju isključivo prvih `Count = 7` elemenata.
   - `static_assert(sizeof(OctaveBands) == 32 && alignof(OctaveBands) == 32)`.

2. **`AttenuateAtDistance` i `AcousticMaterial::ReflectedEnergy()`:**
   - Računaju $E_b = E_{0,b} \exp(-\max(0, \text{air}_b) \cdot \max(0, d))$ odnosno $\max(0, 1 - \alpha_b - \tau_b)$ vektorizovano (`Exp8` na AVX2 ili `2 × Exp4` na SSE2).

3. **Priprema za redukciju i čišćenje konstanti:**
   - `Echogram::MergeFrom(const Echogram& other)` provjerava dimenzije i `sampleRate`, te sabira `left` i `right` kanale preko AVX2 funkcije `AddAlignedFloat8ArraysAvx2` (ako CPU podržava AVX2+FMA) ili SSE2 `OctaveBands::operator+=`. Podržava i self-merge.
   - `TraceStats::operator+=` sabira svih 9 brojača (`emitted`, `segments`, `surfaceHits`, `earHits`, `leftEarHits`, `rightEarHits`, `headOcclusions`, `escaped`, `russianRouletteKills`).
   - `detail::BuildReceiverCache` unaprijed izvan petlje računa `leftEar`, `rightEar`, `earRadiusSq`, `headRadiusSq`, $V_d = \frac{4}{3}\pi r_d^3$, `invSpeedOfSound`, `invSpeedVd = 1 / (c * Vd)` i `headTransmittance`.

---

## 5. Vektorizacija BVH listova i široko BVH4 stablo ([BVH.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/BVH.h), [BVH.cpp](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/opengl/acoustics/BVH.cpp), [BVHTraversal.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/BVHTraversal.h))

### 5.1 `TrianglePacket4` (Faza 2)
- Struktura `alignas(16)` veličine tačno **224 bajta** koja pakuje do 4 trougla u SoA rasporedu: `v0x/y/z[4]`, prekomputirane ivice `e1x/y/z[4] = v1 - v0` i `e2x/y/z[4] = v2 - v0`, normale `nx/y/z[4]`, `materialId[4]` i `originalTriIndex[4]`.
- Prazni slotovi u listu sa $< 4$ trougla popunjeni su nulama (`e1 = e2 = 0` $\Rightarrow \det = 0$).
- `IntersectTrianglePacket4Impl<AnyHit>`:
  - Potpuno bez grananja (*branchless*): testira $|det| \ge 10^{-8}$, baricentrične testove **bez dijeljenja** pomoću XOR znaka determinante (`uNum` $\in [0, |det|]$, `vNum` $\ge 0$, `uNum + vNum <= |det|`) i opseg `t` (`tMin * |det| <= tNum <= closestDistance * |det|`).
  - Za `AnyHit == true` završava sa **nula dijeljenja**.
  - Za najbliži presjek računa `1 / |det|` tek kada je bar jedan bit u `hitMask` aktivan, pronalazi minimum po 4 trake horizontalnim SSE2 shuffle-min redukcijama (`_mm_shuffle_ps` + `_mm_min_ps`) i upisuje podatke samo za pobjedničku traku (`std::countr_zero(eqMask & hitMask)`).

### 5.2 Široko `BVH4Node` stablo (Faza 3)
- Binned SAH binarni graditelj (`kNumBins = 16`, `kMaxLeafPrimitives = 4`) ostaje sačuvan, a u post-passu `ConvertBinaryToBVH4()` kolapsira stablo u 4-arno stablo pohlepnim širenjem unutrašnjeg djeteta sa najvećom površinom AABB-a (`ComputeAABBSurfaceArea`).
- `BVH4Node` (`alignas(32)`, tačno **128 bajtova** = 2 cache linije):
  - `minX[4], maxX[4], minY[4], maxY[4], minZ[4], maxZ[4]`
  - `childRef[4]` kodiranje:
    - Bit 31 == 0 $\Rightarrow$ indeks unutrašnjeg `BVH4Node`
    - Bit 31 == 1, Bit 30 == 1 (`0xC0000000u | idx`) $\Rightarrow$ list sa 1 paketom u `m_trianglePackets`
    - Bit 31 == 1, Bit 30 == 0 (`0x80000000u | spanIdx`) $\Rightarrow$ višepaketni list u `m_multiPacketLeaves` (`BVHLeafSpan`)
    - `0xFFFFFFFFu` $\Rightarrow$ prazan slot (uz obrnuti AABB `[1.0f, -1.0f]` i eksplicitno maskiranje `_mm_cmpeq_epi32(refs, -1)` u `IntersectAABB4` tako da ekstremni `invDirection` nikad ne proizvodi lažne pogotke).
- **Prolazak (`IntersectBVH4Core`):**
  - `IntersectAABB4` u ~12 SSE2 instrukcija testira 4 AABB-a istovremeno i vraća 4-bitni `hitMask` + `tNearArr[4]`.
  - Ako je pogođeno 1 dijete: ako je unutrašnji čvor, nastavlja direktno (`continue`) bez diranja steka; ako je list, odmah poziva `TestBVH4LeafRef`.
  - Ako je pogođeno više djece: sortira ih `SortStackDescending4` (najdalje prvo na stek, najbliže odmah obrađuje), a pri skidanju sa steka primjenjuje **stack culling** (`if (item.tNear > closestDistance) continue;`).

---

## 6. Paralelni SIMD RNG (`SimdRng.h`)

U [SimdRng.h](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/include/acoustics/SimdRng.h) sekvencijalni `std::mt19937` zamijenjen je potpuno nezavisnim generatorom po zraci:
- **Determinističko inicijaliziranje:** `SeedRayRng(baseSeed, sourceIndex, globalRayIndex)` koristi `SplitMix32(baseSeed ^ (sourceIndex * 0x85EBCA6Bu) ^ (globalRayIndex * 0x9E3779B9u))` (sa zaštitom od nultog stanja fallbackom `0x6D2B79F5u`).
- **`SimdRng8` (`alignas(32)` oko jednog `__m256i`):**
  - 8 nezavisnih Xorshift32 stanja (`x ^= x << 13; x ^= x >> 17; x ^= x << 5;`) sa odd Weyl output scramblerom (`x * 0x9E3779B1u`).
  - `NextFloat()` koristi gornja 24 bita (`>> 8`, `_mm256_cvtepi32_ps`, `* 0x1.0p-24f`) za uniformni opseg $[0, 1)$.
  - Metode za dopunu traka i paralelizaciju: `SeedBatch`, `SeedIndices`, `SeedSelected` (hashuje samo bitove zadate u `laneMask`), `BlendFrom` (`_mm256_blendv_epi8` u jednom taktu), `SeedLane`, `StoreStates`, `LoadStates`.
- **`SimdRngScalar`:** bit-po-bit identičan jednolančani ekvivalent za `TraceRayRangeSse2`, verifikovan u `VerifySimdRng8()` kroz 32 uzastopna koraka.

---

## 7. AVX2 worker `TraceRayRangeAvx2`, `RayBatch8`, `CheckReceiver8` i *Ray Regeneration* ([AcousticSimulationAVX2.cpp](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/opengl/acoustics/AcousticSimulationAVX2.cpp))

### 7.1 `RayBatch8` (SoA na steku, L1 keš)
Struktura `alignas(32)` od **608 bajtova** na steku radničke funkcije (bez ijedne heap alokacije u petlji):
- `ox[8], oy[8], oz[8]`, `dx[8], dy[8], dz[8]`, `ix[8], iy[8], iz[8]`
- `energy[7][8]` (svaki opseg je jedan 32-bajtni `__m256` vektor za 8 zraka)
- `distanceTraveled[8]`, `bounceCount[8]`, `activeMask` (donjih 8 bitova = žive trake).

### 7.2 Lokalna kompakcija aktivnih zraka (*Ray Regeneration*, Faza 5)
Umjesto fiksne petlje po 8 zraka (gdje bi 1 dugotrajna zraka držala 7 mrtvih traka neiskorištenim do 50. odbijanja) i bez ikakvih globalnih redova koji bi tražili lockove:
1. Radnička funkcija drži lokalni kursor `nextRay = beginRay` i jedan `RayBatch8` na steku.
2. Kada su sve trake prazne (`emptyMask == 0xFFu && remainingRays >= 8u`), brzo puni svih 8 traka sa `SeedBatch` i `EmitRays8`.
3. Kada se tokom praćenja ugase neke trake (zbog bijega `~hitMask`, `bounceCount >= maxBounces`, Ruskog ruleta ili `maxDuration`), a `nextRay < endRay`:
   - `rayIndices[lane] = nextRay++` upisuje nove indekse **direktno u odgovarajuće prazne slotove** (`refillBits`).
   - `emitRng.SeedSelected(...)` seeduje samo nove slotove.
   - `EmitRays8` generiše nove zrake (za `Omni` i `Parallel`, `ComputeGoldenIndicesAndAngles8` vektorizuje `uint32_t -> double -> _mm256_floor_pd -> float` u AVX2 double registrima bez skalarnog `std::floor`!).
   - Od 8-bitne maske `refillBits` u 3 instrukcije (`vpbroadcastd` + `vpand` + `vpcmpeqd`) formira se 256-bitna maska `refillMaskI` / `refillMask`, te se `RayBatch8` i `SimdRng8` ažuriraju **isključivo registarskim `Blend` / `_mm256_andnot_si256` / `BlendFrom` operacijama** (nula privremenih scatter nizova na steku!).
4. Petlja završava tek kada važi `nextRay == endRay && batch.activeMask == 0u`.

### 7.3 `CheckReceiver8` i fizika odbijanja
- **Prije presjeka:** `skipDirectOnBounce0` maskira trake na `bounceCount == 0` po-traki (`_mm256_cmpgt_epi32`), što radi ispravno i kada su u istom batchu pomiješane svježe regenerisane zrake (`bounce 0`) i stare zrake (`bounce > 0`).
- **`CheckReceiver8`:** `IntersectSphere8` testira svih 8 zraka istovremeno protiv sfera lijevog i desnog uha. Ako je `leftMask | rightMask == 0` (>99% segmenata), funkcija se odmah vraća jednim `if`-om (**Fast-Path Skip**). Samo za pogođene bitove provjerava sferu glave (`headShadow`) i upisuje energiju u `outEchogram.DepositChordSpan(...)`.
- **Odbijanje i Ruski rulet:** Na svakom odbijanju povlače se fiksna 4 vektora slučajnih brojeva (`xiScatter, xi1, xi2, xiRR`) za sve trake kako bi napredovanje RNG stanja svake trake ostalo 100% nezavisno. Nakon množenja reflektovanom energijom materijala iz pre-keširanog `matReflCache`, trake ispod `initialMaxEnergy * minEnergyFraction` ulaze u Ruski rulet (gašenje sa `russianRouletteProb`, preživjele skalarno pojačane sa `1 / (1 - p)`), zatim se računaju `Reflect8` / `SampleCosineHemisphere8`, pomak za `rayOffset` i `UpdateInvDirection8` bez dijeljenja nulom.

---

## 8. Verifikacija: testovi i benchmark rezultati

### 8.1 Testovi ([AcousticsStepTests.cpp](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/opengl/acoustics/AcousticsStepTests.cpp), [AcousticsValidationTests.cpp](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/src/opengl/acoustics/AcousticsValidationTests.cpp))
- `AcousticsStepTests.exe`: svi testovi prošli, uključujući `Exp4`/`Exp8`/`SinCos8`/`Acos8` preciznost, `OctaveBands`, `MergeFrom`, `TrianglePacket4`, `BVH4` paritet na 660 trouglova, `SimdRng8` paritet, `TestAvx2RayRegeneration` za `N ∈ {1, 7, 9, 503}` (staggered bijegovi + RR), i **obavezni test paralelne spremnosti** (`TraceRayRangeAvx2` na `[0, N)` vs 4 chunka + `MergeFrom` za `N = 1003` i `N = 20000`, sa identičnim `TraceStats` i per-bin tolerancijom `<= 1e-6f`).
- `AcousticsValidationTests.exe` (podrazumijevani `AVX2` + `TestSimdPhysicalParity`) i `AcousticsValidationTests.exe --backend sse2`: svi testovi prošli:
  - **1M zraka difuzni shoebox (`Eyring = 0.6461 s`, `Sabine = 0.7209 s`):**
    - `Serial`: `RT60 = 0.681074 s`, `E = 0.010804`
    - `SSE2`: `RT60 = 0.678778 s` ($\Delta\text{RT60} = 0.34\%$), `E = 0.0104685`
    - `AVX2`: `RT60 = 0.680270 s` ($\Delta\text{RT60} = 0.12\%$), `E = 0.0104798` ($\Delta E_{\text{sse2}} = 0.11\%$)
  - **ITD / ILD:** bočni ITD `24.4900` uzoraka (očekivano `24.4898`), frontalni ITD `-0.0006` uzoraka, ILD zasjenjenje glavom `-6.988 dB` @ 4 kHz i `-8.237 dB` @ 8 kHz.

### 8.2 Benchmark ([baseline_serial.csv](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/baseline_serial.csv) vs [simd_benchmark.csv](file:///c:/Users/KORISNIK/Desktop/geometric-acoustics-ray-tracing/simd_benchmark.csv))
Mjerenja na shoebox sobi (`10 × 3 × 8 m`, `Uniform02`, `maxBounces = 50`, `duration = 2.0 s`, `seed = 42`, `Release` build, 1 nit):

| Zraka | Faza 0 baseline (`serial` stari) | Trenutni `serial` (sa BVH4+SSE2) | `sse2` trace | `avx2` trace | $S_{\text{simd}}$ (vs trenutni `serial`) | Ubrzanje vs Faza 0 baseline | `avx2` `rays/s` | `avx2` `segments/s` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50,000 | 1,698.80 ms | 278.57 ms | 269.27 ms | **154.33 ms** | **1.81x** | **11.01x** | 323,987.2 | 16,470,062.6 |
| 100,000 | 3,162.02 ms | 549.55 ms | 539.40 ms | **315.55 ms** | **1.74x** | **10.02x** | 316,906.5 | 16,116,536.0 |
| 250,000 | 24,386.47 ms | 1,388.09 ms | 1,369.20 ms | **786.24 ms** | **1.77x** | **31.02x** | 317,970.8 | 16,169,522.7 |
| 500,000 | 56,393.30 ms | 2,726.64 ms | 2,755.77 ms | **1,566.79 ms** | **1.74x** | **35.99x** | 319,124.0 | 16,227,622.2 |
| 1,000,000 | 85,959.78 ms | 5,449.13 ms | 5,484.79 ms | **3,084.47 ms** | **1.77x** | **27.87x** | 324,204.9 | 16,484,667.3 |

**Amdahlov udio faza za `avx2` (`bvh_build` / `trace` / `rir` / `convolve`):**
- `50k` zraka: `0.00%` / `13.27%` / `14.19%` / `72.54%`
- `100k` zraka: `0.00%` / `23.79%` / `12.29%` / `63.92%`
- `250k` zraka: `0.00%` / `43.27%` / `9.44%` / `47.29%`
- `500k` zraka: `0.00%` / `60.07%` / `7.18%` / `32.76%`
- `1M` zraka: `0.00%` / `75.17%` / `3.92%` / `20.91%`

---

## 9. Ugovor za sljedeću fazu: Multi-core CPU paralelizacija

Arhitektura je dizajnirana tako da se OpenMP ili `std::thread` / Thread Pool ugradi u `Simulator::Run` bez izmjena u radničkim funkcijama:
1. Podijeliti `[0, cfg.raysPerSource)` na $T$ disjunktnih raspona `[beginRay, endRay)`.
2. Svaka nit drži svoj privatni `Echogram`, privatni `TraceStats` i (ako je uključeno snimanje debug putanja) privatni `std::vector<RayDebugSegment>`.
3. Svaka nit poziva `TraceRayRangeAvx2` (ili `TraceRayRangeSse2`) direktno nad istim read-only `source`, `receiver`, `bvh_` i `materials_`.
4. Nakon završetka niti, rezultati se deterministički spajaju pomoću `echogram.MergeFrom(localEchogram)` i `stats += localStats`.
