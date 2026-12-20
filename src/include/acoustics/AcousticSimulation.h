#pragma once

#include "acoustics/BVH.h"
#include "acoustics/AcousticMaterial.h"
#include "acoustics/AcousticRay.h"
#include "acoustics/CpuCapabilities.h"
#include "scene/Light.h"

#include <glm/glm.hpp>
#include <array>
#include <cstdint>
#include <random>
#include <memory>
#include <vector>

class Camera;
class LightEnvironment;

namespace acoustics {

// ===========================================================================
// DIO 3.1: Akustički izvori zvuka (preslikavanje svjetala u akustičke izvore)
// ===========================================================================

struct Source {
    enum class Pattern {
        Omni,      ///< PointLight -> Svesmjerni emiter (Fibonaccijeva sferna spirala)
        Cone,      ///< SpotLight -> Usmjereni konusni emiter sa kardioidnim opadanjem
        Parallel   ///< DirectionalLight -> Ravni talas (paralelne zrake preko diska aperture)
    };

    Pattern pattern = Pattern::Omni;

    glm::vec3 position{0.0f};

    glm::vec3 direction{0.0f, 0.0f, -1.0f};

    /// Parametri konusa za SpotLight (u stepenima)
    float coneInnerAngleDeg = 12.5f; ///< Puni intenzitet unutar ovog ugla
    float coneOuterAngleDeg = 20.0f; ///< Opadanje do nule prema rubu konusa

    /// Radijus diska aperture za paralelne zrake ravnog talasa (u metrima)
    float emitterRadius = 5.0f;

    /// Akustička snaga po oktavnim opsezima (W ili relativna energija)
    OctaveBands power{1.0f};
};

/// Pretvaranje PointLight u svesmjerni tačkasti akustički izvor
Source FromLight(const PointLight& light);

/// Pretvaranje SpotLight u usmjereni konusni akustički izvor
Source FromLight(const SpotLight& light);

/// Pretvaranje DirectionalLight u ravni talas (paralelne zrake) sa aperturom
Source FromLight(
    const DirectionalLight& light,
    const glm::vec3& emitterPosition,
    float beamRadius = 5.0f
);

/// Pretvaranje svih aktivnih svjetala iz okruženja u akustičke izvore
std::vector<Source> FromLights(
    const LightEnvironment& lights,
    const glm::vec3& directionalOrigin,
    float directionalBeamRadius = 5.0f
);


// ===========================================================================
// DIO 4.1 & 4.2: Binauralni prijemnik (Dvije sfere ušiju + centralna sfera glave)
// ===========================================================================

struct Receiver {
    glm::vec3 headCenter{0.0f};

    glm::vec3 right{1.0f, 0.0f, 0.0f};

    glm::vec3 forward{0.0f, 0.0f, -1.0f};

    glm::vec3 up{0.0f, 1.0f, 0.0f};

    /// Antropometrijski polurazmak glave a = 8.75 cm -> razmak ušiju 2a = 17.5 cm (0.175 m).
    float earSpacing = 0.175f;

    /// Radijus sfere uha rd = 2.5 cm (0.025 m).
    /// Zadovoljava rd < a i rd <= a / 2: sfere ušiju se NIKADA ne preklapaju (razmak je 12.5 cm).
    /// Vremenski razmaz unutar sfere 2*rd/c ≈ 0.14 ms << ITD_max (0.51 ms).
    float earRadius = 0.025f;

    /// Sfera glave u centru za ILD: Rh = a - rd = 6.25 cm (0.0625 m).
    float headRadius = 0.0625f;

    /// Prekidač za fizikalno ILD zasjenjenje glavom
    bool headShadow = true;

    /// Koeficijenti apsorpcije materijala glave (koža i kosa) po ISO oktavnim opsezima
    OctaveBands headMaterialAbsorption{0.10f, 0.15f, 0.25f, 0.40f, 0.65f, 0.80f, 0.85f};

    [[nodiscard]] glm::vec3 LeftEar() const;

    [[nodiscard]] glm::vec3 RightEar() const;

    /// Postavlja centar i orijentaciju slušaoca prema kameri:
    /// - FreeFly i FirstPerson: headCenter = camera.GetPosition()
    /// - ThirdPerson: headCenter = camera.GetOrbitTarget() + up * eyeHeightOffset
    void FollowCamera(const Camera& camera, float eyeHeightOffset = 1.65f);
};


// ===========================================================================
// DIO 4.4: Dvokanalni Ehogram (L & R energetski histogram odziva)
// ===========================================================================

struct Echogram {
    /// Frekvencija odabiranja ehograma.
    /// Po planu i ISO standardu fs = 48 kHz -> Δt = 20.83 μs
    /// Neophodna rezolucija za očuvanje sub-milisekundnog ITD-a (24-25 uzoraka na 90°).
    float sampleRate = 48000.0f;

    std::vector<OctaveBands> left;

    std::vector<OctaveBands> right;

    explicit Echogram(
        float durationSec = 2.0f,
        float binsPerSecond = 48000.0f
    );

    void Clear();

    [[nodiscard]] size_t BinCount() const { return left.size(); }
    [[nodiscard]] float DurationSec() const { return sampleRate > 0.0f ? static_cast<float>(left.size()) / sampleRate : 0.0f; }
    [[nodiscard]] float BinDurationSec() const { return sampleRate > 0.0f ? 1.0f / sampleRate : 0.0f; }

    /// Direktni upis energije u pojedinačni vremenski trenutak
    void Deposit(
        bool isLeft,
        float arrivalTime,
        const OctaveBands& energy
    );

    /// Upis energije po indeksu vremenskog bina
    void DepositByIndex(
        bool isLeft,
        size_t binIndex,
        const OctaveBands& energy
    );

    /// Kontinuirani raspodijeljeni upis energije tetive kroz vremenske binove
    void DepositChordSpan(
        bool isLeft,
        float tStart,
        float tEnd,
        const OctaveBands& totalEnergy
    );

    /// Accumulates bins from another echogram of matching sample rate and bin count.
    void MergeFrom(const Echogram& other);
};


// ===========================================================================
// DIO 3: Postavke simulacije
// ===========================================================================

struct AirConditions {
    static constexpr float MinTemperatureC = -20.0f;
    static constexpr float MaxTemperatureC = 50.0f;
    static constexpr float MinRelativeHumidityPercent = 10.0f;
    static constexpr float MaxRelativeHumidityPercent = 100.0f;

    float temperatureC = 20.0f;
    float relativeHumidityPercent = 50.0f;
};

/// How independent ray blocks are handed to OpenMP workers.
/// Static is one contiguous range per thread when parallelChunkSize is 0.
/// Dynamic and guided schedule fixed-size blocks (default 256 rays).
enum class Sse2TraceMode { Original, Acoustic, Geometry, Optimized, Packet };

enum class CudaTraversal { Bvh, Direct, Auto };
namespace cuda { struct Resources; }

enum class WorkSchedule {
    Static,
    Dynamic,
    Guided
};

struct Settings {
    uint32_t raysPerSource = 50000;

    uint32_t maxBounces = 50;

    float speedOfSound = 343.0f;

    float maxDuration = 2.0f;

    float maxSegmentDistance = 1000.0f;

    /// Prag za Ruski rulet: -60 dB (10^-6 E0)
    float minEnergyFraction = 1e-6f;

    /// Vjerovatnoća gašenja ispod -60 dB (p = 0.1)
    float russianRouletteProb = 0.1f;

    float rayOffset = 0.001f;

    /// Default energy attenuation coefficients [1/m] at the octave center frequencies.
    OctaveBands airAbsorption{
        0.00003f,
        0.00009f,
        0.00023f,
        0.00044f,
        0.00085f,
        0.00223f,
        0.00755f
    };

    uint32_t randomSeed = 42;

    /// Set sound speed and octave-band energy attenuation at 101.325 kPa.
    void SetAirConditions(const AirConditions& air);

    // Omogucava posebno racunanje direktnog zvuka.
    bool enableDirectSound = false;
    // Live CPU only. Direct Omni/Cone paths are delivered separately to the mixer.
    bool externalDirect = false;

    /// Allow rays to transmit through materials with non-zero transmission
    /// (attenuated by wall thickness via Beer-Lambert law).
    bool enableTransmission = true;

    using ExecutionBackend = acoustics::ExecutionBackend;
    ExecutionBackend backend = ExecutionBackend::Serial;

    /// When true and OpenMP is compiled in, rays are distributed across workers.
    /// The original Serial, SSE2 and AVX2 paths stay in place while this is false.
    bool enableOpenMP = false;

    uint32_t cudaBlockSize = 128;
    CudaTraversal cudaTraversal = CudaTraversal::Bvh;
    uint32_t cudaDirectTriangleLimit = 12;
    bool cudaCacheScene = false;
    bool cudaReuseBuffers = false;
    bool cudaTrimOutput = false;

    static constexpr uint32_t OptimizedCudaBlockSize = 128;
    static constexpr uint32_t OptimizedCudaDirectTriangleLimit = 48;

    /// Apply the measured CUDA preset without changing the selected backend.
    void UseOptimizedCuda() noexcept {
        cudaBlockSize = OptimizedCudaBlockSize;
        cudaDirectTriangleLimit = OptimizedCudaDirectTriangleLimit;
        cudaTraversal = CudaTraversal::Auto;
        cudaCacheScene = cudaReuseBuffers = cudaTrimOutput = true;
    }

    /// Worker count for enableOpenMP. 0 uses omp_get_max_threads().
    int numThreads = 0;

    WorkSchedule workSchedule = WorkSchedule::Static;

    /// Rays per scheduled block. 0 selects an automatic size for workSchedule.
    uint32_t parallelChunkSize = 0;

    /// Use the direct AVX2 ray-packet kernel for small scenes.
    /// Disable to measure or reproduce the BVH4 trace on the same inputs.
    bool enableSmallScenePacketGeometry = true;

    // Optional modes for comparative geometry experiments.
    bool enablePacketBvh = false;
    bool packetBvhFastSlabs = false;
    uint32_t packetBvhMinLanes = 1;
    static constexpr uint32_t DefaultDirectPacketTriangleLimit = 24;
    uint32_t directPacketTriangleLimit = DefaultDirectPacketTriangleLimit;
    bool enableLeanBvh4 = false;
    // Direct four-ray packets for small scenes, with the original BVH4
    // worker for larger scenes and ordered debug paths.
    static constexpr Sse2TraceMode DefaultSse2TraceMode = Sse2TraceMode::Packet;
    Sse2TraceMode sse2TraceMode = DefaultSse2TraceMode;

    // Diagnostic Serial mode using the SIMD per-ray RNG and bounce draw order.
    bool matchSimdRandomDraws = false;
    bool matchSimdOmniEmission = false;
};


// Statistika izvrsavanja simulacije
struct TraceStats {
    uint64_t emitted = 0;

    uint64_t segments = 0;

    uint64_t surfaceHits = 0;

    uint64_t earHits = 0;

    uint64_t leftEarHits = 0;

    uint64_t rightEarHits = 0;

    uint64_t headOcclusions = 0;

    uint64_t escaped = 0;

    uint64_t russianRouletteKills = 0;

    uint64_t transmissions = 0;

    TraceStats& operator+=(const TraceStats& other) noexcept {
        emitted += other.emitted;
        segments += other.segments;
        surfaceHits += other.surfaceHits;
        earHits += other.earHits;
        leftEarHits += other.leftEarHits;
        rightEarHits += other.rightEarHits;
        headOcclusions += other.headOcclusions;
        escaped += other.escaped;
        russianRouletteKills += other.russianRouletteKills;
        transmissions += other.transmissions;
        return *this;
    }
};

/// One world-space segment of a captured ray path.
struct RayDebugSegment {
    glm::vec3 start{0.0f};
    glm::vec3 end{0.0f};
    uint32_t bounceCount = 0;
};


struct CudaTraceTimings {
    double preparationMs = 0.0;
    double h2dMs = 0.0;
    double kernelMs = 0.0;
    double d2hMs = 0.0;
    double conversionMs = 0.0;
    double directSoundMs = 0.0;
    uint32_t kernelLaunches = 0;
    uint32_t runAllocations = 0;
    uint64_t h2dBytes = 0;
    uint64_t d2hBytes = 0;
    bool uploadedGeometry = false;
    bool uploadedMaterials = false;
    bool usedDirect = false;
};

// Glavna klasa akusticke simulacije
class Simulator {
public:
    Simulator(
        const BVH& bvh,
        const AcousticMaterialLibrary& materials
    )
        : bvh_(bvh),
          materials_(materials) {}

    /// Replaces debugSegments, when supplied, with paths from up to 200 evenly spaced emitted rays.
    TraceStats Run(
        const std::vector<Source>& sources,
        const Receiver& receiver,
        Echogram& echogram,
        const Settings& settings = {},
        std::vector<RayDebugSegment>* debugSegments = nullptr
    ) const;

    /// Team size observed by the most recent Run. Always 1 when OpenMP is off.
    [[nodiscard]] int LastActiveThreads() const noexcept { return lastActiveThreads_; }

    [[nodiscard]] CudaTraceTimings LastCudaTimings() const noexcept { return lastCudaTimings_; }
    /// Drop resident resources between benchmark runs or when retiring a scene.
    void ResetCudaResources() const noexcept { cudaResources_.reset(); }

private:
    const BVH& bvh_;

    const AcousticMaterialLibrary& materials_;

    mutable int lastActiveThreads_ = 1;
    mutable CudaTraceTimings lastCudaTimings_{};
    mutable std::shared_ptr<cuda::Resources> cudaResources_;
};

/// Stateless, thread-safe SSE2 worker tracing rays [beginRay, endRay) for one source.
/// Caller must clear outEchogram before tracing; results accumulate into outEchogram and outStats.
void TraceRayRangeSse2(
    uint32_t sourceIndex,
    uint32_t beginRay,
    uint32_t endRay,
    const Source& source,
    const Receiver& receiver,
    const BVH& bvh,
    const AcousticMaterialLibrary& materials,
    const Settings& settings,
    Echogram& outEchogram,
    TraceStats& outStats,
    std::vector<RayDebugSegment>* outDebugSegments = nullptr
);

/// Stateless, thread-safe AVX2 8-ray-batch worker tracing rays [beginRay, endRay) for one source.
/// Caller must verify CpuSupportsAvx2AndFma() before invoking.
void TraceRayRangeAvx2(
    uint32_t sourceIndex,
    uint32_t beginRay,
    uint32_t endRay,
    const Source& source,
    const Receiver& receiver,
    const BVH& bvh,
    const AcousticMaterialLibrary& materials,
    const Settings& settings,
    Echogram& outEchogram,
    TraceStats& outStats,
    std::vector<RayDebugSegment>* outDebugSegments = nullptr
);

namespace detail {

struct ReceiverCache {
    glm::vec3 leftEar{0.0f};
    glm::vec3 rightEar{0.0f};
    glm::vec3 headCenter{0.0f};
    float earRadius = 0.025f;
    float earRadiusSq = 0.000625f;
    float headRadius = 0.0625f;
    float headRadiusSq = 0.00390625f;
    float Vd = 0.0f;
    float invSpeedVd = 0.0f;
    float invSpeedOfSound = 0.0f;
    bool headShadow = true;
    OctaveBands headTransmittance = OctaveBands::One();
};

[[nodiscard]] ReceiverCache BuildReceiverCache(const Receiver& receiver, const Settings& settings);

[[nodiscard]] inline bool ShouldCaptureDebugRay(
    uint32_t globalRayIndex,
    uint32_t raysPerSource,
    uint32_t maxPaths = 200u
) noexcept {
    if (raysPerSource == 0 || maxPaths == 0) {
        return false;
    }
    const uint64_t target = std::min<uint64_t>(raysPerSource, maxPaths);
    if (globalRayIndex == 0) {
        return true;
    }
    const uint64_t cur = (static_cast<uint64_t>(globalRayIndex) * target) / raysPerSource;
    const uint64_t prev = (static_cast<uint64_t>(globalRayIndex - 1u) * target) / raysPerSource;
    return cur != prev;
}

} // namespace detail

} // namespace acoustics
