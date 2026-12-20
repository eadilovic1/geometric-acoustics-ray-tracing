#include "acoustics/SimdProfile.h"
#include "acoustics/AcousticSimulation.h"

#if defined(ACOUSTICS_HAS_CUDA)
#include "cuda/CudaBackend.h"
#endif
#include "acoustics/BVHTraversal.h"
#include "acoustics/PacketGeometry4.h"
#include "acoustics/SimdMath.h"
#include "acoustics/SimdRng.h"
#include "core/Camera.h"
#include "scene/LightEnvironment.h"
#include "acoustics/DirectSound.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

#if defined(ACOUSTICS_HAS_OPENMP)
#include <omp.h>
#endif

namespace acoustics {

namespace {

// ===========================================================================
// POMOĆNE MATEMATIČKE FUNKCIJE I UZORKOVANJE
// ===========================================================================

/// Generisanje pseudo-slučajnog broja u intervalu [0, 1)
float Rand(std::mt19937& rng) {
    return std::generate_canonical<float, 24>(rng);
}

/// Normalizacija vektora uz siguran fallback u slučaju nula-vektora
glm::vec3 SafeUnit(glm::vec3 v, glm::vec3 fallback = {0, 0, -1}) {
    const float len2 = glm::dot(v, v);
    return len2 > 1e-12f ? v * (1.0f / std::sqrt(len2)) : fallback;
}

/// Konstrukcija desnog ortonormiranog koordinatnog sistema (t, b, n) oko zadatog jediničnog vektora n
void Basis(const glm::vec3& n, glm::vec3& t, glm::vec3& b) {
    const glm::vec3 helper = (std::abs(n.z) < 0.999f) ? glm::vec3(0, 0, 1) : glm::vec3(1, 0, 0);
    t = glm::normalize(glm::cross(n, helper));
    b = glm::cross(n, t);
}

// ===========================================================================
// DIO 3.1 - EMISIJA ZRAKA (PointLight, SpotLight, DirectionalLight)
// ===========================================================================

/// Fibonaccijeva sferna spirala za tačkasti svesmjerni izvor (PointLight).
/// Garantuje egzaktno uniformnu, determinističku i nisko-diskrepantnu raspodjelu smjerova po sferi
/// bez polarnog grupisanja (prema formuli iz plana 3.1 i odjeljka 8.3 u PRS_Projekat.pdf).
glm::vec3 SampleFibonacciSphereAccurate(uint32_t i, uint32_t N) {
    constexpr double kGoldenRatioHalf = 1.6180339887498948482045868343656;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const float z = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f)) / static_cast<float>(N);
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - z * z));
    double turns = static_cast<double>(i) * kGoldenRatioHalf;
    turns -= std::floor(turns);
    const float phi = static_cast<float>(turns * kTwoPi);
    return glm::vec3(sinTheta * std::cos(phi), sinTheta * std::sin(phi), z);
}

/// Usmjerena konusna emisija za SpotLight sa kardioidnim / glatkim opadanjem.
/// Zrake se emituju unutar konusa [0, outerAngle], a intenzitet glatko opada između innerAngle i outerAngle.
template <typename NextFloatFn>
glm::vec3 SampleSpotConeWithRng(
    const Source& s,
    NextFloatFn&& nextFloat,
    float& outFalloffFactor
) {
    const glm::vec3 axis = SafeUnit(s.direction, {0, -1, 0});
    glm::vec3 t, b;
    Basis(axis, t, b);

    const float outerDeg = std::clamp(s.coneOuterAngleDeg, 0.1f, 180.0f);
    const float innerDeg = std::clamp(s.coneInnerAngleDeg, 0.0f, outerDeg);
    const float outerRad = glm::radians(outerDeg);
    const float innerRad = glm::radians(innerDeg);

    const float cosOuter = std::cos(outerRad);
    const float xi1 = nextFloat();
    const float xi2 = nextFloat();

    // Uniformno uzorkovanje prostornog ugla unutar konusa
    const float z = cosOuter + (1.0f - cosOuter) * xi1;
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = 2.0f * glm::pi<float>() * xi2;

    const glm::vec3 dir = SafeUnit(t * (sinTheta * std::cos(phi)) + b * (sinTheta * std::sin(phi)) + axis * z);

    // Ugao od ose i kardioidni profil opadanja prema rubu konusa
    const float theta = std::acos(std::clamp(z, -1.0f, 1.0f));
    if (theta <= innerRad) {
        outFalloffFactor = 1.0f;
    } else if (theta < outerRad && outerRad > innerRad) {
        const float u = (theta - innerRad) / (outerRad - innerRad);
        // Glatko kosinusno/kardioidno opadanje
        outFalloffFactor = 0.5f * (1.0f + std::cos(glm::pi<float>() * u));
    } else {
        outFalloffFactor = 0.0f;
    }

    return dir;
}

/// Emisija paralelnih zraka ravnog talasa (DirectionalLight) sa površine diska aperture.
/// Sve zrake imaju identičan smjer, a ishodišta su ravnomjerno raspoređena po disku.
void SampleParallelRay(
    const Source& s,
    uint32_t i,
    uint32_t N,
    glm::vec3& outOrigin,
    glm::vec3& outDirection
) {
    outDirection = SafeUnit(s.direction, {0, -1, 0});
    glm::vec3 t, b;
    Basis(outDirection, t, b);

    // Vogel / Fibonacci raspodjela tačaka po disku aperture
    constexpr double kGoldenRatioHalf = 1.6180339887498948482045868343656;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const float r = s.emitterRadius * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(N));
    double turns = static_cast<double>(i) * kGoldenRatioHalf;
    turns -= std::floor(turns);
    const float phi = static_cast<float>(turns * kTwoPi);

    outOrigin = s.position + t * (r * std::cos(phi)) + b * (r * std::sin(phi));
}

// ===========================================================================
// DIO 3.3 - DIFUZNO RASIPANJE (Lambertov kosinusni zakon)
// ===========================================================================

/// Kosinusno ponderisano uzorkovanje polusfere prema Lambertovom kosinusnom zakonu.
/// Vjerovatnoća smjera je proporcionalna sa cos(theta) (odjeljak 6.3 i stavka 3.3).
glm::vec3 SampleCosineHemisphere(const glm::vec3& normal, float xi1, float xi2) {
    glm::vec3 t, b;
    Basis(normal, t, b);

    // Lambertov kosinusni zakon: z = cos(theta) = sqrt(xi1)
    const float r = std::sqrt(xi1);
    const float phi = 2.0f * glm::pi<float>() * xi2;
    const float z = std::sqrt(std::max(0.0f, 1.0f - xi1));

    return SafeUnit(t * (r * std::cos(phi)) + b * (r * std::sin(phi)) + normal * z);
}

glm::vec3 SampleCosineHemisphere(const glm::vec3& normal, std::mt19937& rng) {
    const float xi1 = Rand(rng);
    const float xi2 = Rand(rng);
    return SampleCosineHemisphere(normal, xi1, xi2);
}

// ===========================================================================
// DIO 3.2 - SLABLJENJE ENERGIJE U ZRAKU (ISO 9613-1)
// ===========================================================================

/// Eksponencijalno slabljenje energije u zraku: E = E0 * exp(-m_b * dist)
/// `clampedAir` is std::max(0, m_b), computed once per run.
OctaveBands AtDistance(
    const OctaveBands& energy,
    float dist,
    const OctaveBands& clampedAir
) {
    OctaveBands result;
    const float d = std::max(0.0f, dist);
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        result[i] = energy[i] * std::exp(-clampedAir[i] * d);
    }
    return result;
}

/// Najveća energija među frekvencijskim opsezima
float MaxEnergy(const OctaveBands& e) {
    return *std::max_element(e.values.begin(), e.values.begin() + OctaveBands::Count);
}

// ===========================================================================
// DIO 4.3 - BINAURALNA DETEKCIJA TETIVE I ENERGIJSKI UPIS
// ===========================================================================

/// Values that do not change during one Simulator::Run.
/// Expressions match the previous in-loop calculations; only their position moved.
struct SimulationPrep {
    glm::vec3 earCenter[2];
    glm::vec3 headCenter{0.0f};
    float earRadius = 0.0f;
    float headRadius = 0.0f;
    bool headShadow = false;
    float speedOfSound = 0.0f;
    /// c * Vd, with Vd = (4/3) * pi * rd^3. The chord is still divided by this product.
    float depositDenominator = 0.0f;
    /// c * maxDuration. Remaining distance is still this product minus distance traveled.
    float maxPathLength = 0.0f;
    OctaveBands headTransmission = OctaveBands::One();
    OctaveBands clampedAir = OctaveBands::Zero();
    std::vector<OctaveBands> reflectedEnergy;
    std::vector<OctaveBands> transmissionEnergy;
    std::vector<OctaveBands> attenuationPerMeter;
    std::vector<float> transmissionProb;
    std::vector<float> clampedScattering;
    OctaveBands fallbackReflected = OctaveBands::Zero();
    OctaveBands fallbackTransmission = OctaveBands::Zero();
    OctaveBands fallbackAttenuation = OctaveBands::Zero();
    float fallbackTransProb = 0.0f;
    float fallbackScattering = 0.0f;
};

namespace {
float ComputeTransmissionProb(bool enableTransmission, const OctaveBands& refl, const OctaveBands& trans) {
    if (!enableTransmission) return 0.0f;
    const float maxTrans = *std::max_element(trans.values.begin(), trans.values.begin() + OctaveBands::Count);
    if (maxTrans <= 0.0f) return 0.0f;
    const float maxRefl = *std::max_element(refl.values.begin(), refl.values.begin() + OctaveBands::Count);
    if (maxRefl <= 0.0f) return 1.0f;
    return std::clamp(maxTrans / (maxRefl + maxTrans), 0.05f, 0.50f);
}
} // namespace

SimulationPrep PrepareSimulation(
    const Receiver& receiver,
    const Settings& cfg,
    const AcousticMaterialLibrary& materials
) {
    SimulationPrep prep;
    prep.earCenter[0] = receiver.LeftEar();
    prep.earCenter[1] = receiver.RightEar();
    prep.headCenter = receiver.headCenter;
    prep.earRadius = receiver.earRadius;
    prep.headRadius = receiver.headRadius;
    prep.headShadow = receiver.headShadow;
    prep.speedOfSound = cfg.speedOfSound;

    for (size_t band = 0; band < OctaveBands::Count; ++band) {
        const float transmission = 1.0f - receiver.headMaterialAbsorption[band];
        prep.headTransmission[band] = std::clamp(transmission, 0.0f, 1.0f);
        prep.clampedAir[band] = std::max(0.0f, cfg.airAbsorption[band]);
    }

    const float earVolume = (4.0f / 3.0f) * glm::pi<float>() * std::pow(receiver.earRadius, 3.0f);
    prep.depositDenominator = cfg.speedOfSound * earVolume;
    prep.maxPathLength = cfg.speedOfSound * cfg.maxDuration;

    const size_t materialCount = materials.Count();
    prep.reflectedEnergy.resize(materialCount);
    prep.transmissionEnergy.resize(materialCount);
    prep.attenuationPerMeter.resize(materialCount);
    prep.transmissionProb.resize(materialCount);
    prep.clampedScattering.resize(materialCount);
    for (size_t id = 0; id < materialCount; ++id) {
        const AcousticMaterial& material = materials.GetMaterial(static_cast<uint32_t>(id));
        prep.reflectedEnergy[id] = material.ReflectedEnergy();
        for (size_t b = 0; b < OctaveBands::Count; ++b) {
            prep.transmissionEnergy[id][b] = std::max(0.0f, material.transmission[b]);
            prep.attenuationPerMeter[id][b] = std::max(0.0f, material.attenuationPerMeter[b]);
        }
        prep.transmissionProb[id] = ComputeTransmissionProb(
            cfg.enableTransmission, prep.reflectedEnergy[id], prep.transmissionEnergy[id]);
        prep.clampedScattering[id] = std::clamp(material.scattering, 0.0f, 1.0f);
    }

    // Same out-of-range object as AcousticMaterialLibrary::GetMaterial.
    const AcousticMaterial& fallback = materials.GetMaterial(static_cast<uint32_t>(materialCount));
    prep.fallbackReflected = fallback.ReflectedEnergy();
    for (size_t b = 0; b < OctaveBands::Count; ++b) {
        prep.fallbackTransmission[b] = std::max(0.0f, fallback.transmission[b]);
        prep.fallbackAttenuation[b] = std::max(0.0f, fallback.attenuationPerMeter[b]);
    }
    prep.fallbackTransProb = ComputeTransmissionProb(
        cfg.enableTransmission, prep.fallbackReflected, prep.fallbackTransmission);
    prep.fallbackScattering = std::clamp(fallback.scattering, 0.0f, 1.0f);
    return prep;
}

void CheckReceiver(
    const AcousticRay& ray,
    float segmentLength,
    const SimulationPrep& prep,
    Echogram& out,
    TraceStats& stats
) {
    for (int side = 0; side < 2; ++side) {
        const bool isLeft = (side == 0);
        const glm::vec3& ear = prep.earCenter[side];

        float nearT = 0.0f;
        float farT  = 0.0f;

        // Analitički presjek segmenta zrake sa sferom uha
        if (!IntersectSphere(
                ray,
                ear,
                prep.earRadius,
                0.0f,
                segmentLength,
                nearT,
                farT
            )) {
            continue;
        }

        // Dužina tetive kroz sferu uha: l = farT - nearT
        const float chord = farT - nearT;
        if (chord <= 1e-7f) {
            continue;
        }

        ++stats.earHits;
        if (isLeft) {
            ++stats.leftEarHits;
        } else {
            ++stats.rightEarHits;
        }

        // Sredina tetive duž segmenta
        const float midT = (nearT + farT) * 0.5f;

        // Provjera fizikalnog ILD zasjenjenja sferom glave (koža/kosa)
        OctaveBands shadowFactor = OctaveBands::One();
        if (prep.headShadow) {
            float headNear = 0.0f;
            float headFar  = 0.0f;

            if (IntersectSphere(
                    ray,
                    prep.headCenter,
                    prep.headRadius,
                    0.0f,
                    segmentLength,
                    headNear,
                    headFar
                ) && headNear + 1e-4f < nearT) {
                ++stats.headOcclusions;
                // Frekvencijski zavisna apsorpcija tkiva glave (koža i kosa):
                // Niske frekvencije prolaze (difrakcija), visoke se guše
                for (size_t b = 0; b < OctaveBands::Count; ++b) {
                    shadowFactor[b] = prep.headTransmission[b];
                }
            }
        }

        // Energija na sredini tetive nakon prolaska kroz zrak
        const OctaveBands attenuated = AtDistance(
            ray.energy,
            midT,
            prep.clampedAir
        ) * shadowFactor;

        // Fizikalna gustina energije prema teoretskoj osnovi:
        // Delta E_b = (E_b * l) / (c * Vd)
        const float depositScale = chord / prep.depositDenominator;
        const OctaveBands depositedEnergy = attenuated * depositScale;

        // Vremenski interval boravka unutar sfere uha: [tStart, tEnd]
        const float tStart = (ray.distanceTraveled + nearT) / prep.speedOfSound;
        const float tEnd   = (ray.distanceTraveled + farT)  / prep.speedOfSound;

        // Kontinuirani raspodijeljeni upis tetive u vremenske binove ehograma (48 kHz)
        out.DepositChordSpan(isLeft, tStart, tEnd, depositedEnergy);
    }
}


// SSE2 worker attenuation. Serial AtDistance stays on std::exp.
// This helper is local to this translation unit so its body cannot collide
// with the scalar AttenuateAtDistance definition.
OctaveBands AttenuateSse2(
    const OctaveBands& energy,
    float dist,
    const OctaveBands& air
) {
    ACOUSTICS_PROFILE_PHASE(attenuation);
    OctaveBands res;
    const float d = std::max(0.0f, dist);
#if ACOUSTICS_HAS_SSE2
    using acoustics::simd::Float4;
    using acoustics::simd::Int4;
    const Float4 negD = Float4::Set1(-d);
    const Float4 zero = Float4::Zero();
    const Float4 mLo = Float4::Max(zero, Float4::Load(air.values.data()));
    const Float4 mHi = Float4::Max(zero, Float4::Load(air.values.data() + 4));
    const Float4 attenLo = acoustics::simd::Exp4(mLo * negD);
    const Float4 attenHi = acoustics::simd::Exp4(mHi * negD);
    const Float4 hiMask = acoustics::simd::BitCastToFloat(Int4::Set(-1, -1, -1, 0));
    (Float4::Load(energy.values.data()) * attenLo).Store(res.values.data());
    ((Float4::Load(energy.values.data() + 4) * attenHi) & hiMask).Store(res.values.data() + 4);
#else
    for (size_t i = 0; i < OctaveBands::Count; ++i) {
        res.values[i] = energy.values[i] * std::exp(-std::max(0.0f, air.values[i]) * d);
    }
    res.values[7] = 0.0f;
#endif
    return res;
}

void CheckReceiver(
    const AcousticRay& ray,
    float segmentLength,
    const detail::ReceiverCache& cache,
    const Settings& settings,
    Echogram& out,
    TraceStats& stats
) {
    for (int side = 0; side < 2; ++side) {
        const bool isLeft = (side == 0);
        const glm::vec3& ear = isLeft ? cache.leftEar : cache.rightEar;

        float nearT = 0.0f;
        float farT  = 0.0f;

        if (!IntersectSphere(
                ray,
                ear,
                cache.earRadius,
                0.0f,
                segmentLength,
                nearT,
                farT
            )) {
            continue;
        }

        const float chord = farT - nearT;
        if (chord <= 1e-7f) {
            continue;
        }

        ++stats.earHits;
        if (isLeft) {
            ++stats.leftEarHits;
        } else {
            ++stats.rightEarHits;
        }

        const float midT = (nearT + farT) * 0.5f;

        bool occluded = false;
        if (cache.headShadow) {
            float headNear = 0.0f;
            float headFar  = 0.0f;

            if (IntersectSphere(
                    ray,
                    cache.headCenter,
                    cache.headRadius,
                    0.0f,
                    segmentLength,
                    headNear,
                    headFar
                ) && headNear + 1e-4f < nearT) {
                ++stats.headOcclusions;
                occluded = true;
            }
        }

        const OctaveBands attenuated = AttenuateSse2(ray.energy, midT, settings.airAbsorption);
        const OctaveBands arrivingEnergy = occluded ? (attenuated * cache.headTransmittance) : attenuated;
        const float depositScale = chord * cache.invSpeedVd;
        const OctaveBands depositedEnergy = arrivingEnergy * depositScale;
        const float tStart = (ray.distanceTraveled + nearT) * cache.invSpeedOfSound;
        const float tEnd   = (ray.distanceTraveled + farT)  * cache.invSpeedOfSound;

        out.DepositChordSpan(isLeft, tStart, tEnd, depositedEnergy);
    }
}

} // anonymous namespace

namespace detail {

ReceiverCache BuildReceiverCache(const Receiver& receiver, const Settings& settings) {
    ReceiverCache cache;
    cache.leftEar = receiver.LeftEar();
    cache.rightEar = receiver.RightEar();
    cache.headCenter = receiver.headCenter;
    cache.earRadius = receiver.earRadius;
    cache.earRadiusSq = receiver.earRadius * receiver.earRadius;
    cache.headRadius = receiver.headRadius;
    cache.headRadiusSq = receiver.headRadius * receiver.headRadius;
    cache.Vd = (4.0f / 3.0f) * glm::pi<float>()
        * receiver.earRadius * receiver.earRadius * receiver.earRadius;
    cache.invSpeedOfSound = 1.0f / settings.speedOfSound;
    cache.invSpeedVd = 1.0f / (settings.speedOfSound * cache.Vd);
    cache.headShadow = receiver.headShadow;
    cache.headTransmittance = (OctaveBands::One() - receiver.headMaterialAbsorption).Clamped(0.0f, 1.0f);
    return cache;
}

} // namespace detail


// ===========================================================================
// DIO 3.1 - PRETVARANJE SVJETALA U AKUSTIČKE IZVORE
// ===========================================================================

Source FromLight(const PointLight& l) {
    Source s;
    s.pattern = Source::Pattern::Omni;
    s.position = l.position;
    s.power = OctaveBands(l.enabled ? std::max(0.0f, l.intensity) : 0.0f);
    return s;
}

Source FromLight(const SpotLight& l) {
    Source s;
    s.pattern = Source::Pattern::Cone;
    s.position = l.position;
    s.direction = SafeUnit(l.direction, {0, -1, 0});
    s.coneInnerAngleDeg = std::max(0.0f, l.cone.innerDeg);
    s.coneOuterAngleDeg = std::max(s.coneInnerAngleDeg, l.cone.outerDeg);
    s.power = OctaveBands(l.enabled ? std::max(0.0f, l.intensity) : 0.0f);
    return s;
}

Source FromLight(
    const DirectionalLight& l,
    const glm::vec3& emitterPosition,
    float beamRadius
) {
    Source s;
    s.pattern = Source::Pattern::Parallel;
    s.position = emitterPosition;
    s.direction = SafeUnit(l.direction, {0, -1, 0});
    s.emitterRadius = std::max(0.1f, beamRadius);
    s.power = OctaveBands(l.enabled ? std::max(0.0f, l.intensity) : 0.0f);
    return s;
}

std::vector<Source> FromLights(
    const LightEnvironment& lights,
    const glm::vec3& directionalOrigin,
    float directionalBeamRadius
) {
    std::vector<Source> result;

    if (lights.HasDirectionalLight()) {
        const auto& directional = lights.GetDirectionalLight();
        if (directional.enabled) {
            result.push_back(FromLight(directional, directionalOrigin, directionalBeamRadius));
        }
    }

    for (const auto& light : lights.GetPointLights()) {
        if (light.enabled) {
            result.push_back(FromLight(light));
        }
    }

    for (const auto& light : lights.GetSpotLights()) {
        if (light.enabled) {
            result.push_back(FromLight(light));
        }
    }

    return result;
}


// ===========================================================================
// DIO 4.1 & 4.2 - BINAURALNI PRIJEMNIK
// ===========================================================================

glm::vec3 Receiver::LeftEar() const {
    return headCenter - SafeUnit(right, {1, 0, 0}) * (earSpacing * 0.5f);
}

glm::vec3 Receiver::RightEar() const {
    return headCenter + SafeUnit(right, {1, 0, 0}) * (earSpacing * 0.5f);
}

void Receiver::FollowCamera(const Camera& camera, float eyeHeightOffset) {
    if (camera.GetMode() == CameraMode::ThirdPerson) {
        // U ThirdPerson modu uši su vezane za glavu lika (centar orbite + visina očiju)
        headCenter = camera.GetOrbitTarget();
        if (eyeHeightOffset > 0.0f && std::abs(camera.GetOrbitTarget().y) < 0.3f) {
            headCenter += SafeUnit(camera.GetUp(), {0, 1, 0}) * eyeHeightOffset;
        }
    } else {
        // U FreeFly i FirstPerson modu uši prate stvarnu poziciju kamere
        headCenter = camera.GetPosition();
    }

    right   = SafeUnit(camera.GetRight(),   {1, 0, 0});
    forward = SafeUnit(camera.GetForward(), {0, 0, -1});
    up      = SafeUnit(camera.GetUp(),      {0, 1, 0});
}


// ===========================================================================
// DIO 4.4 - DVOKANALNI EHOGRAM
// ===========================================================================

Echogram::Echogram(
    float durationSec,
    float binsPerSecond
)
    : sampleRate(binsPerSecond) {

    if (!(durationSec > 0.0f && binsPerSecond > 0.0f)) {
        throw std::invalid_argument("Echogram duration and sample rate must be strictly positive");
    }

    const size_t count = static_cast<size_t>(std::ceil(durationSec * binsPerSecond));
    left.resize(count, OctaveBands::Zero());
    right.resize(count, OctaveBands::Zero());
}

void Echogram::Clear() {
    std::fill(left.begin(), left.end(), OctaveBands::Zero());
    std::fill(right.begin(), right.end(), OctaveBands::Zero());
}

void Echogram::Deposit(
    bool isLeft,
    float arrivalTime,
    const OctaveBands& energy
) {
    if (!std::isfinite(arrivalTime) || arrivalTime < 0.0f) {
        return;
    }

    const size_t index = static_cast<size_t>(arrivalTime * sampleRate);
    auto& bins = isLeft ? left : right;

    if (index < bins.size()) {
        bins[index] += energy;
    }
}

void Echogram::DepositByIndex(
    bool isLeft,
    size_t binIndex,
    const OctaveBands& energy
) {
    auto& bins = isLeft ? left : right;
    if (binIndex < bins.size()) {
        bins[binIndex] += energy;
    }
}

void Echogram::DepositChordSpan(
    bool isLeft,
    float tStart,
    float tEnd,
    const OctaveBands& totalEnergy
) {
    if (!std::isfinite(tStart) || !std::isfinite(tEnd) || tEnd <= tStart || tStart < 0.0f) {
        return;
    }

    auto& bins = isLeft ? left : right;
    if (bins.empty()) return;

    const float duration = tEnd - tStart;
    if (duration <= 1e-9f) {
        Deposit(isLeft, (tStart + tEnd) * 0.5f, totalEnergy);
        return;
    }

    const int64_t kStart = static_cast<int64_t>(std::floor(tStart * sampleRate));
    const int64_t kEnd   = static_cast<int64_t>(std::floor(tEnd * sampleRate));

    // Ako čitava tetiva upada u jedan bin
    if (kStart == kEnd) {
        if (kStart >= 0 && static_cast<size_t>(kStart) < bins.size()) {
            bins[static_cast<size_t>(kStart)] += totalEnergy;
        }
        return;
    }

    // Ako tetiva presijeca granice više binova, energija se raspodjeljuje
    // proporcionalno vremenu provedenom u svakom binu (potpuno anti-aliasing)
    const float invDuration = 1.0f / duration;
    const float invSampleRate = 1.0f / sampleRate;

    const int64_t clampedStart = std::max<int64_t>(0, kStart);
    const int64_t clampedEnd = std::min<int64_t>(static_cast<int64_t>(bins.size() - 1), kEnd);

    for (int64_t k = clampedStart; k <= clampedEnd; ++k) {
        const float binT0 = static_cast<float>(k) * invSampleRate;
        const float binT1 = static_cast<float>(k + 1) * invSampleRate;

        const float overlap0 = std::max(tStart, binT0);
        const float overlap1 = std::min(tEnd, binT1);

        if (overlap1 > overlap0) {
            const float weight = (overlap1 - overlap0) * invDuration;
            bins[static_cast<size_t>(k)] += totalEnergy * weight;
        }
    }
}

void Echogram::MergeFrom(const Echogram& other) {
    if (this == &other) {
        for (OctaveBands& bin : left) {
            bin += bin;
        }
        for (OctaveBands& bin : right) {
            bin += bin;
        }
        return;
    }

    if (left.size() != other.left.size() || right.size() != other.right.size() ||
        std::abs(sampleRate - other.sampleRate) > 1e-3f) {
        throw std::invalid_argument("Echogram dimensions or sample rate mismatch in MergeFrom");
    }

    if (CpuSupportsAvx2AndFma()) {
        if (!left.empty()) {
            simd::AddAlignedFloat8ArraysAvx2(
                left.front().values.data(),
                other.left.front().values.data(),
                left.size()
            );
        }
        if (!right.empty()) {
            simd::AddAlignedFloat8ArraysAvx2(
                right.front().values.data(),
                other.right.front().values.data(),
                right.size()
            );
        }
        return;
    }

    for (size_t i = 0; i < left.size(); ++i) {
        left[i] += other.left[i];
    }
    for (size_t i = 0; i < right.size(); ++i) {
        right[i] += other.right[i];
    }
}


void Settings::SetAirConditions(const AirConditions& air) {
    const AirConditions defaults;
    const double temperatureK = 273.15 + std::clamp(
        std::isfinite(air.temperatureC) ? air.temperatureC : defaults.temperatureC,
        AirConditions::MinTemperatureC, AirConditions::MaxTemperatureC
    );
    const double humidityPercent = std::clamp(
        std::isfinite(air.relativeHumidityPercent) ? air.relativeHumidityPercent : defaults.relativeHumidityPercent,
        AirConditions::MinRelativeHumidityPercent, AirConditions::MaxRelativeHumidityPercent
    );

    // ECMA-108 Annex A, based on ISO 9613-1, at the reference pressure of 101.325 kPa.
    const double temperatureRatio = temperatureK / 293.15;
    const double waterMolePercent = humidityPercent *
        std::pow(10.0, 4.6151 - 6.8346 * std::pow(273.16 / temperatureK, 1.261));
    const double oxygenRelaxation = 24.0 +
        40400.0 * waterMolePercent * (0.02 + waterMolePercent) / (0.391 + waterMolePercent);
    const double nitrogenRelaxation = (9.0 + 280.0 * waterMolePercent *
        std::exp(-4.17 * (std::pow(temperatureRatio, -1.0 / 3.0) - 1.0))) / std::sqrt(temperatureRatio);
    const double classicalLoss = 1.84e-11 * std::sqrt(temperatureRatio);
    const double relaxationScale = std::pow(temperatureRatio, -2.5);
    const double oxygenLoss = 0.01275 * std::exp(-2239.1 / temperatureK);
    const double nitrogenLoss = 0.1068 * std::exp(-3352.0 / temperatureK);

    for (size_t band = 0; band < OctaveBands::Count; ++band) {
        const double frequency = OctaveBands::Frequencies[band];
        const double frequencySquared = frequency * frequency;
        const double amplitudeLoss = frequencySquared * (classicalLoss + relaxationScale * (
            oxygenLoss / (oxygenRelaxation + frequencySquared / oxygenRelaxation) +
            nitrogenLoss / (nitrogenRelaxation + frequencySquared / nitrogenRelaxation)
        ));
        // The simulator attenuates energy, which is proportional to pressure squared.
        airAbsorption[band] = static_cast<float>(2.0 * amplitudeLoss);
    }

    // Schotanus et al. (1983), Eq. 3, using specific humidity (mass fraction).
    const double waterMoleFraction = waterMolePercent / 100.0;
    const double specificHumidity = 0.622 * waterMoleFraction / (1.0 - 0.378 * waterMoleFraction);
    speedOfSound = static_cast<float>(std::sqrt(1.4 * 287.04 * temperatureK * (1.0 + 0.51 * specificHumidity)));
}

// ===========================================================================
// DIO 3 - GLAVNI ALGORITAM SIMULACIJE (Simulator::Run + TraceRayRangeSse2)
// ===========================================================================

template <bool CacheAcoustics, bool LeanGeometry, bool Packet>
static void TraceRayRangeSse2Impl(
    uint32_t sourceIndex,
    uint32_t beginRay,
    uint32_t endRay,
    const Source& source,
    const Receiver& receiver,
    const BVH& bvh,
    const AcousticMaterialLibrary& materials,
    const Settings& cfg,
    Echogram& outEchogram,
    TraceStats& outStats,
    std::vector<RayDebugSegment>* outDebugSegments
) {
    ACOUSTICS_PROFILE_RANGE("sse2");
    simd::ScopedDenormalsOff denormGuard;

    if (beginRay >= endRay || cfg.raysPerSource == 0u) {
        return;
    }

    const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
    const float initialMaxEnergy = MaxEnergy(rayInitialEnergy);
    if (initialMaxEnergy <= 0.0f) {
        return;
    }

    const detail::ReceiverCache receiverCache = detail::BuildReceiverCache(receiver, cfg);
    const float rrThreshold = initialMaxEnergy * cfg.minEnergyFraction;
    const float rrSurviveScale = (cfg.russianRouletteProb < 1.0f)
        ? (1.0f / (1.0f - cfg.russianRouletteProb))
        : 0.0f;
    const bool hasAirAbsorption = cfg.airAbsorption.MaxEnergy() > 0.0f;
    const bool skipDirectOnBounce0 = cfg.enableDirectSound && (source.pattern == Source::Pattern::Omni ||
        (cfg.externalDirect && source.pattern == Source::Pattern::Cone));

    SimulationPrep prep = PrepareSimulation(receiver, cfg, materials);
    if constexpr (CacheAcoustics) {
#if ACOUSTICS_HAS_SSE2
        using simd::Float4;
        for (int band : {0, 4})
            Float4::Max(Float4::Zero(), Float4::Load(cfg.airAbsorption.values.data() + band))
                .Store(prep.clampedAir.values.data() + band);
#endif
    }

    const auto emit = [&](uint32_t i, simd::SimdRngScalar& rng) {
        ++outStats.emitted;

        rng.Seed(cfg.randomSeed, sourceIndex, i);

        glm::vec3 rayOrigin = source.position;
        glm::vec3 rayDirection{0.0f, 0.0f, -1.0f};
        OctaveBands rayEnergy = rayInitialEnergy;

        if (source.pattern == Source::Pattern::Omni) {
            rayDirection = SampleFibonacciSphereAccurate(i, cfg.raysPerSource);
        } else if (source.pattern == Source::Pattern::Cone) {
            float falloff = 1.0f;
            rayDirection = SampleSpotConeWithRng(source, [&]() { return rng.NextFloat(); }, falloff);
            rayEnergy = rayEnergy * falloff;
        } else if (source.pattern == Source::Pattern::Parallel) {
            SampleParallelRay(source, i, cfg.raysPerSource, rayOrigin, rayDirection);
        }

        return AcousticRay(rayOrigin, rayDirection, rayEnergy);
    };


    const auto step = [&](AcousticRay& ray, simd::SimdRngScalar& rng, bool capturePath,
                          bool hasHit, float segment, const glm::vec3& hitNormal,
                          uint32_t hitMaterialId) {
        if (capturePath) {
            outDebugSegments->push_back({ray.origin, ray.PointAt(segment), ray.bounceCount});
        }

        ++outStats.segments;

        if (!ray.inWall && (!skipDirectOnBounce0 || ray.bounceCount > 0)) {
            ACOUSTICS_PROFILE_PHASE(receiver);
            CheckReceiver(ray, segment, receiverCache, cfg, outEchogram, outStats);
        }

        ray.Advance(segment);
        if (ray.inWall) {
            const OctaveBands& wallAtten = (ray.wallMaterialId < prep.attenuationPerMeter.size())
                ? prep.attenuationPerMeter[ray.wallMaterialId]
                : prep.fallbackAttenuation;
            ray.energy = AttenuateSse2(ray.energy, segment, wallAtten);
        } else if constexpr (!CacheAcoustics) {
            if (hasAirAbsorption)
                ray.energy = AttenuateSse2(ray.energy, segment, cfg.airAbsorption);
        }

        if (!hasHit) {
            ++outStats.escaped;
            return false;
        }

        const bool wasInWall = ray.inWall;
        if (ray.inWall) {
            ray.inWall = false;
            ray.origin += ray.direction * cfg.rayOffset;
            return true;
        }

        ++outStats.surfaceHits;

        if (ray.bounceCount >= cfg.maxBounces) {
            return false;
        }

        // Draw fixed 5 random values per bounce to match SimdRng8 stream parity.
        const float xiScatter = rng.NextFloat();
        const float xi1 = rng.NextFloat();
        const float xi2 = rng.NextFloat();
        const float xiRR = rng.NextFloat();
        const float xiTrans = rng.NextFloat();

        const bool known = hitMaterialId < prep.reflectedEnergy.size();
        const OctaveBands& reflection = known ? prep.reflectedEnergy[hitMaterialId] : prep.fallbackReflected;
        const OctaveBands& transmission = known ? prep.transmissionEnergy[hitMaterialId] : prep.fallbackTransmission;
        const float pTrans = known ? prep.transmissionProb[hitMaterialId] : prep.fallbackTransProb;
        const float scattering = known ? prep.clampedScattering[hitMaterialId] : prep.fallbackScattering;

        if constexpr (CacheAcoustics) {
            if (hasAirAbsorption && !wasInWall) {
#if ACOUSTICS_HAS_SSE2
                using simd::Float4;
                ACOUSTICS_PROFILE_PHASE(attenuation);
                Float4 lo = Float4::Load(ray.energy.values.data());
                Float4 hi = Float4::Load(ray.energy.values.data() + 4);
                const Float4 distance = Float4::Set1(-std::max(0.0f, segment));
                (lo * simd::Exp4(Float4::Load(prep.clampedAir.values.data()) * distance)).Store(ray.energy.values.data());
                const Float4 mask = simd::BitCastToFloat(simd::Int4::Set(-1, -1, -1, 0));
                ((hi * simd::Exp4(Float4::Load(prep.clampedAir.values.data() + 4) * distance)) & mask).Store(ray.energy.values.data() + 4);
#else
                ray.energy = AttenuateSse2(ray.energy, segment, cfg.airAbsorption);
#endif
            }
        }

        if (pTrans > 0.0f && xiTrans < pTrans) {
            ++outStats.transmissions;
            ray.energy *= (transmission / pTrans);
            const float currentMax = MaxEnergy(ray.energy);
            if (currentMax < rrThreshold) {
                if (xiRR < cfg.russianRouletteProb) {
                    ++outStats.russianRouletteKills;
                    return false;
                }
                ray.energy *= rrSurviveScale;
            }
            ray.inWall = true;
            ray.wallMaterialId = hitMaterialId;
            ray.origin += ray.direction * cfg.rayOffset;
            ++ray.bounceCount;
            return true;
        }

        const float reflScale = (pTrans > 0.0f) ? (1.0f / (1.0f - pTrans)) : 1.0f;
        ray.energy *= (reflection * reflScale);

        const glm::vec3 normal = SafeUnit(
            glm::dot(hitNormal, ray.direction) < 0.0f ? hitNormal : -hitNormal,
            {0.0f, 1.0f, 0.0f}
        );
        const glm::vec3 specularDir = glm::reflect(ray.direction, normal);
        const bool isDiffuse = xiScatter < scattering;
        const glm::vec3 nextDirection = isDiffuse
            ? SampleCosineHemisphere(normal, xi1, xi2)
            : specularDir;

        const float currentMax = MaxEnergy(ray.energy);
        if (currentMax < rrThreshold) {
            if (xiRR < cfg.russianRouletteProb) {
                ++outStats.russianRouletteKills;
                return false;
            }
            ray.energy *= rrSurviveScale;
        }

        ray.origin += normal * cfg.rayOffset;
        ray.SetDirection(nextDirection);
        ++ray.bounceCount;
        return true;
    };

    const float maxPathLength = cfg.speedOfSound * cfg.maxDuration;
    const auto intersectSingle = [&](const AcousticRay& ray, float maxT, AcousticHit& hit) {
        if constexpr (LeanGeometry) {
#if ACOUSTICS_HAS_SSE2
            return bvh_detail::IntersectBVH4Core<false, false>(
                bvh.GetBVH4Nodes(), bvh.GetTrianglePackets(), bvh.GetMultiPacketLeaves(),
                ray.origin, ray.direction, ray.invDirection, cfg.rayOffset, maxT, hit);
#endif
        }
        return bvh.IntersectBVH4(ray.origin, ray.direction, ray.invDirection, cfg.rayOffset,
                                 maxT, hit.distance, hit.normal, hit.materialId);
    };

#if ACOUSTICS_HAS_SSE2
    if constexpr (Packet) {
        const auto& triangles = bvh.GetTriangles();
        if (!outDebugSegments && triangles.size() <= 12) {
            std::vector<packet_geometry::DirectTriangle4> geometry;
            geometry.reserve(triangles.size());
            for (const AcousticTriangle& triangle : triangles)
                geometry.emplace_back(triangle);

            for (uint32_t next = beginRay; next < endRay;) {
                AcousticRay rays[4];
                simd::SimdRngScalar states[4];
                const uint32_t count = std::min<uint32_t>(4, endRay - next);
                unsigned active = (1u << count) - 1;
                for (uint32_t lane = 0; lane < count; ++lane)
                    rays[lane] = emit(next++, states[lane]);

                while (active != 0) {
                    alignas(16) float limit[4]{};
                    for (uint32_t lane = 0; lane < count; ++lane) {
                        const float remaining = maxPathLength - rays[lane].distanceTraveled;
                        if (remaining <= 0.0f || rays[lane].bounceCount > cfg.maxBounces)
                            active &= ~(1u << lane);
                        limit[lane] = std::min(remaining, cfg.maxSegmentDistance);
                    }
                    if (!active)
                        break;

                    ACOUSTICS_PROFILE_ADD(packets, 1);
                    ACOUSTICS_PROFILE_ADD(fullPackets, active == 0xFu);
                    ACOUSTICS_PROFILE_ADD(activeLanes, std::popcount(active));
                    AcousticHit hits[4];
                    unsigned ties;
                    {
                        ACOUSTICS_PROFILE_PHASE(geometry);
                        ties = packet_geometry::IntersectDirect4(triangles, geometry, rays, limit, cfg.rayOffset, active, hits);
                    }
                    for (unsigned pending = active; pending != 0; pending &= pending - 1) {
                        const unsigned lane = std::countr_zero(pending);
                        AcousticHit& hit = hits[lane];
                        const bool found = (ties & (1u << lane)) != 0
                            ? intersectSingle(rays[lane], limit[lane], hit) : hit.HasHit();
                        if (!step(rays[lane], states[lane], false, found,
                                  found ? hit.distance : limit[lane], hit.normal, hit.materialId))
                            active &= ~(1u << lane);
                    }
                }
            }
            return;
        }
    }
#endif

    for (uint32_t i = beginRay; i < endRay; ++i) {
        const bool capturePath = outDebugSegments && detail::ShouldCaptureDebugRay(i, cfg.raysPerSource);
        simd::SimdRngScalar rng;
        AcousticRay ray = emit(i, rng);
        for (;;) {
            const float remaining = maxPathLength - ray.distanceTraveled;
            if (remaining <= 0.0f || ray.bounceCount > cfg.maxBounces)
                break;
            const float maxT = std::min(remaining, cfg.maxSegmentDistance);
            AcousticHit hit;
            bool found;
            {
                ACOUSTICS_PROFILE_PHASE(geometry);
                found = intersectSingle(ray, maxT, hit);
            }
            if (!step(ray, rng, capturePath, found, found ? hit.distance : maxT, hit.normal, hit.materialId))
                break;
        }
    }
}

void TraceRayRangeSse2(
    uint32_t sourceIndex, uint32_t beginRay, uint32_t endRay, const Source& source,
    const Receiver& receiver, const BVH& bvh, const AcousticMaterialLibrary& materials,
    const Settings& cfg, Echogram& outEchogram, TraceStats& outStats,
    std::vector<RayDebugSegment>* outDebugSegments
) {
    const auto run = [&]<bool Cache, bool Lean, bool Packet>() {
        TraceRayRangeSse2Impl<Cache, Lean, Packet>(sourceIndex, beginRay, endRay, source, receiver,
            bvh, materials, cfg, outEchogram, outStats, outDebugSegments);
    };
    switch (cfg.sse2TraceMode) {
        case Sse2TraceMode::Original: run.operator()<false, false, false>(); break;
        case Sse2TraceMode::Acoustic: run.operator()<true, false, false>(); break;
        case Sse2TraceMode::Geometry: run.operator()<false, true, false>(); break;
        case Sse2TraceMode::Optimized: run.operator()<true, true, false>(); break;
        case Sse2TraceMode::Packet:
#if ACOUSTICS_HAS_SSE2
            if (!outDebugSegments && bvh.GetTriangleCount() <= 12) {
                run.operator()<true, true, true>();
                break;
            }
#endif
            run.operator()<false, false, false>();
            break;
    }
}

namespace {

struct SequentialMt19937 {
    std::mt19937& rng;

    void BeginRay(uint32_t) noexcept {}

    float NextFloat() { return std::generate_canonical<float, 24>(rng); }
};

/// Cheap per-ray Xorshift32. The seed is (baseSeed, source, global ray index),
/// so the stream does not depend on thread count, schedule, or chunk size.
/// It is not the sequential mt19937 stream used by the non-OpenMP Serial path.
struct PerRayXorshift {
    simd::SimdRngScalar rng{};
    uint32_t seed = 0;
    uint32_t sourceIndex = 0;

    void BeginRay(uint32_t rayIndex) noexcept { rng.Seed(seed, sourceIndex, rayIndex); }

    float NextFloat() noexcept { return rng.NextFloat(); }
};

struct NoRayCapture {
    bool operator()(uint32_t, uint64_t) const noexcept { return false; }
};

struct IndexRayCapture {
    uint32_t raysPerSource = 0;

    bool operator()(uint32_t rayIndex, uint64_t) const noexcept {
        return detail::ShouldCaptureDebugRay(rayIndex, raysPerSource);
    }
};

template <bool MatchedDraws = false, typename Rng, typename CaptureFn>
void TraceScalarRange(
    const Source& source,
    uint32_t beginRay,
    uint32_t endRay,
    const SimulationPrep& prep,
    const Settings& cfg,
    const BVH& bvh,
    Rng& rng,
    CaptureFn captureFn,
    Echogram& echogram,
    TraceStats& stats,
    std::vector<RayDebugSegment>* debugSegments
) {
    if (beginRay >= endRay || cfg.raysPerSource == 0u) {
        return;
    }

    const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
    const float initialMaxEnergy = MaxEnergy(rayInitialEnergy);
    const float energyCutoff = initialMaxEnergy * cfg.minEnergyFraction;
    if (initialMaxEnergy <= 0.0f) {
        return;
    }

    for (uint32_t i = beginRay; i < endRay; ++i) {
        rng.BeginRay(i);
        const bool capturePath = captureFn(i, stats.emitted);
        ++stats.emitted;

        glm::vec3 rayOrigin = source.position;
        glm::vec3 rayDirection{0.0f, 0.0f, -1.0f};
        OctaveBands rayEnergy = rayInitialEnergy;

        if (source.pattern == Source::Pattern::Omni) {
            rayDirection = SampleFibonacciSphereAccurate(i, cfg.raysPerSource);
        } else if (source.pattern == Source::Pattern::Cone) {
            float falloff = 1.0f;
            rayDirection = SampleSpotConeWithRng(source, [&]() { return rng.NextFloat(); }, falloff);
            rayEnergy = rayEnergy * falloff;
        } else if (source.pattern == Source::Pattern::Parallel) {
            SampleParallelRay(source, i, cfg.raysPerSource, rayOrigin, rayDirection);
        }

        AcousticRay ray(rayOrigin, rayDirection, rayEnergy);

        for (;;) {
            if (ray.bounceCount > cfg.maxBounces) {
                break;
            }

            const float remainingDistance = prep.maxPathLength - ray.distanceTraveled;
            if (remainingDistance <= 0.0f) {
                break;
            }

            const float maxT = std::min(remainingDistance, cfg.maxSegmentDistance);
            const AcousticHit hit = bvh.Intersect(ray, cfg.rayOffset, maxT);
            const float segment = hit.HasHit() ? hit.distance : maxT;

            if (capturePath && debugSegments) {
                debugSegments->push_back({ray.origin, ray.PointAt(segment), ray.bounceCount});
            }

            ++stats.segments;

            if (!ray.inWall && (!cfg.enableDirectSound ||
                (source.pattern != Source::Pattern::Omni &&
                 !(cfg.externalDirect && source.pattern == Source::Pattern::Cone)) ||
                ray.bounceCount > 0)) {
                CheckReceiver(ray, segment, prep, echogram, stats);
            }

            ray.Advance(segment);
            if (ray.inWall) {
                const OctaveBands& wallAtten = (ray.wallMaterialId < prep.attenuationPerMeter.size())
                    ? prep.attenuationPerMeter[ray.wallMaterialId]
                    : prep.fallbackAttenuation;
                ray.energy = AtDistance(ray.energy, segment, wallAtten);
            } else {
                ray.energy = AtDistance(ray.energy, segment, prep.clampedAir);
            }

            if (!hit.HasHit()) {
                ++stats.escaped;
                break;
            }

            if (ray.inWall) {
                ray.inWall = false;
                ray.origin += ray.direction * cfg.rayOffset;
                continue;
            }

            ++stats.surfaceHits;

            if (ray.bounceCount >= cfg.maxBounces) {
                break;
            }

            const bool knownMaterial = hit.materialId < prep.reflectedEnergy.size();
            const OctaveBands& reflected = knownMaterial
                ? prep.reflectedEnergy[hit.materialId]
                : prep.fallbackReflected;
            const OctaveBands& transmission = knownMaterial
                ? prep.transmissionEnergy[hit.materialId]
                : prep.fallbackTransmission;
            const float pTrans = knownMaterial
                ? prep.transmissionProb[hit.materialId]
                : prep.fallbackTransProb;
            const float scattering = knownMaterial
                ? prep.clampedScattering[hit.materialId]
                : prep.fallbackScattering;

            const float xiScatter = rng.NextFloat();
            const float xi1 = rng.NextFloat();
            const float xi2 = rng.NextFloat();
            const float xiRR = rng.NextFloat();
            const float xiTrans = rng.NextFloat();

            if (pTrans > 0.0f && xiTrans < pTrans) {
                ++stats.transmissions;
                ray.energy *= (transmission / pTrans);
                const float currentMax = MaxEnergy(ray.energy);
                if (currentMax < energyCutoff) {
                    if (xiRR < cfg.russianRouletteProb) {
                        ++stats.russianRouletteKills;
                        break;
                    }
                    ray.energy *= (1.0f / (1.0f - cfg.russianRouletteProb));
                }
                ray.inWall = true;
                ray.wallMaterialId = hit.materialId;
                ray.origin += ray.direction * cfg.rayOffset;
                ++ray.bounceCount;
                continue;
            }

            const float reflScale = (pTrans > 0.0f) ? (1.0f / (1.0f - pTrans)) : 1.0f;
            ray.energy *= (reflected * reflScale);

            const glm::vec3 normal = SafeUnit(
                glm::dot(hit.normal, ray.direction) < 0.0f ? hit.normal : -hit.normal,
                {0, 1, 0}
            );
            const glm::vec3 specularDir = glm::reflect(ray.direction, normal);
            const bool isDiffuse = xiScatter < scattering;
            const glm::vec3 nextDirection = isDiffuse
                ? SampleCosineHemisphere(normal, xi1, xi2)
                : specularDir;

            const float currentMax = MaxEnergy(ray.energy);
            if (currentMax < energyCutoff) {
                if (xiRR < cfg.russianRouletteProb) {
                    ++stats.russianRouletteKills;
                    break;
                }
                ray.energy *= (1.0f / (1.0f - cfg.russianRouletteProb));
            }

            ray.origin += normal * cfg.rayOffset;
            ray.SetDirection(nextDirection);
            ++ray.bounceCount;
        }
    }
}

struct DebugBatch {
    uint32_t beginRay = 0;
    std::vector<RayDebugSegment> segments;
};

struct ParallelTraceJob {
    uint32_t sourceIndex = 0;
    const Source* source = nullptr;
    const Receiver* receiver = nullptr;
    const BVH* bvh = nullptr;
    const AcousticMaterialLibrary* materials = nullptr;
    const Settings* settings = nullptr;
    const SimulationPrep* prep = nullptr;
    Echogram* localEchograms = nullptr;
    TraceStats* localStats = nullptr;
    std::vector<DebugBatch>* localDebug = nullptr;
    uint32_t chunkSize = 1;
    uint32_t rayCount = 0;
    ExecutionBackend backend = ExecutionBackend::Serial;
    bool wantDebug = false;
    int slotCount = 0;
};

void TraceScheduledChunk(const ParallelTraceJob& job, int chunk, int slot) {
    if (slot < 0 || slot >= job.slotCount || job.source == nullptr || job.settings == nullptr) {
        return;
    }

    const uint64_t begin64 = static_cast<uint64_t>(chunk) * job.chunkSize;
    if (begin64 >= job.rayCount) {
        return;
    }
    const uint32_t begin = static_cast<uint32_t>(begin64);
    const uint32_t end = static_cast<uint32_t>(
        std::min<uint64_t>(job.rayCount, begin64 + job.chunkSize)
    );

    std::vector<RayDebugSegment> chunkDebug;
    std::vector<RayDebugSegment>* debugPtr = job.wantDebug ? &chunkDebug : nullptr;

    if (job.backend == ExecutionBackend::Avx2) {
        TraceRayRangeAvx2(
            job.sourceIndex, begin, end, *job.source, *job.receiver, *job.bvh, *job.materials,
            *job.settings, job.localEchograms[slot], job.localStats[slot], debugPtr
        );
    } else if (job.backend == ExecutionBackend::Sse2) {
        TraceRayRangeSse2(
            job.sourceIndex, begin, end, *job.source, *job.receiver, *job.bvh, *job.materials,
            *job.settings, job.localEchograms[slot], job.localStats[slot], debugPtr
        );
    } else {
        PerRayXorshift rng;
        rng.seed = job.settings->randomSeed;
        rng.sourceIndex = job.sourceIndex;
        if (job.wantDebug) {
            IndexRayCapture capture{job.settings->raysPerSource};
            TraceScalarRange(
                *job.source, begin, end, *job.prep, *job.settings, *job.bvh, rng, capture,
                job.localEchograms[slot], job.localStats[slot], debugPtr
            );
        } else {
            TraceScalarRange(
                *job.source, begin, end, *job.prep, *job.settings, *job.bvh, rng, NoRayCapture{},
                job.localEchograms[slot], job.localStats[slot], nullptr
            );
        }
    }

    if (job.wantDebug && !chunkDebug.empty()) {
        job.localDebug[slot].push_back(DebugBatch{begin, std::move(chunkDebug)});
    }
}

uint32_t AutomaticChunkRays(WorkSchedule schedule, int threads, uint32_t rayCount, uint32_t requested) {
    if (requested > 0u) {
        return requested;
    }
    if (schedule == WorkSchedule::Static) {
        const uint32_t workers = static_cast<uint32_t>(std::max(threads, 1));
        return std::max(1u, static_cast<uint32_t>((static_cast<uint64_t>(rayCount) + workers - 1u) / workers));
    }
    return 256u;
}

int ResolveOpenMpThreads(const Settings& cfg) {
#if defined(ACOUSTICS_HAS_OPENMP)
    if (cfg.numThreads > 0) {
        return cfg.numThreads;
    }
    const int available = omp_get_max_threads();
    return available > 0 ? available : 1;
#else
    (void)cfg;
    return 1;
#endif
}

TraceStats RunWithOpenMP(
    const BVH& bvh,
    const AcousticMaterialLibrary& materials,
    const std::vector<Source>& sources,
    const Receiver& receiver,
    Echogram& echogram,
    const Settings& cfg,
    ExecutionBackend activeBackend,
    std::vector<RayDebugSegment>* debugSegments,
    int& activeThreads
) {
    TraceStats stats;
    activeThreads = 1;
#if !defined(ACOUSTICS_HAS_OPENMP)
    (void)bvh;
    (void)materials;
    (void)sources;
    (void)receiver;
    (void)echogram;
    (void)cfg;
    (void)activeBackend;
    (void)debugSegments;
    return stats;
#else
    const int threads = std::max(1, ResolveOpenMpThreads(cfg));
    activeThreads = threads;

    std::vector<Echogram> localEchos;
    localEchos.reserve(static_cast<size_t>(threads));
    for (int slot = 0; slot < threads; ++slot) {
        localEchos.push_back(echogram);
        localEchos.back().Clear();
    }
    std::vector<TraceStats> localStats(static_cast<size_t>(threads));
    std::vector<std::vector<DebugBatch>> localDebug(static_cast<size_t>(threads));

    const SimulationPrep prep = PrepareSimulation(receiver, cfg, materials);
    const bool wantDebug = debugSegments != nullptr;

    for (uint32_t sourceIndex = 0; sourceIndex < static_cast<uint32_t>(sources.size()); ++sourceIndex) {
        const Source& source = sources[sourceIndex];
        const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
        if (MaxEnergy(rayInitialEnergy) <= 0.0f) {
            continue;
        }

        if (cfg.enableDirectSound && !cfg.externalDirect) {
            DepositDirectSound(source, receiver, bvh, cfg, echogram);
        }

        for (auto& local : localEchos) {
            local.Clear();
        }
        std::fill(localStats.begin(), localStats.end(), TraceStats{});
        for (auto& batches : localDebug) {
            batches.clear();
        }

        const uint32_t chunkSize = AutomaticChunkRays(
            cfg.workSchedule, threads, cfg.raysPerSource, cfg.parallelChunkSize
        );
        const uint64_t chunkCount64 =
            (static_cast<uint64_t>(cfg.raysPerSource) + chunkSize - 1u) / chunkSize;
        if (chunkCount64 > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("OpenMP chunk count exceeds the signed loop range");
        }
        const int chunkCount = static_cast<int>(chunkCount64);

        ParallelTraceJob job;
        job.sourceIndex = sourceIndex;
        job.source = &source;
        job.receiver = &receiver;
        job.bvh = &bvh;
        job.materials = &materials;
        job.settings = &cfg;
        job.prep = &prep;
        job.localEchograms = localEchos.data();
        job.localStats = localStats.data();
        job.localDebug = localDebug.data();
        job.chunkSize = chunkSize;
        job.rayCount = cfg.raysPerSource;
        job.backend = activeBackend;
        job.wantDebug = wantDebug;
        job.slotCount = threads;

        int observed = threads;
        const WorkSchedule selectedSchedule = cfg.workSchedule;
#pragma omp parallel default(none) shared(job, chunkCount, observed, threads, selectedSchedule) num_threads(threads)
        {
#pragma omp single
            observed = omp_get_num_threads();

            if (selectedSchedule == WorkSchedule::Dynamic) {
#pragma omp for schedule(dynamic, 1)
                for (int chunk = 0; chunk < chunkCount; ++chunk) {
                    TraceScheduledChunk(job, chunk, omp_get_thread_num());
                }
            } else if (selectedSchedule == WorkSchedule::Guided) {
#pragma omp for schedule(guided, 1)
                for (int chunk = 0; chunk < chunkCount; ++chunk) {
                    TraceScheduledChunk(job, chunk, omp_get_thread_num());
                }
            } else {
#pragma omp for schedule(static)
                for (int chunk = 0; chunk < chunkCount; ++chunk) {
                    TraceScheduledChunk(job, chunk, omp_get_thread_num());
                }
            }
        }
        activeThreads = observed;

        for (int slot = 0; slot < threads; ++slot) {
            echogram.MergeFrom(localEchos[static_cast<size_t>(slot)]);
            stats += localStats[static_cast<size_t>(slot)];
        }

        if (wantDebug) {
            std::vector<DebugBatch> ordered;
            for (auto& batches : localDebug) {
                for (auto& batch : batches) {
                    ordered.push_back(std::move(batch));
                }
            }
            std::sort(ordered.begin(), ordered.end(), [](const DebugBatch& a, const DebugBatch& b) {
                return a.beginRay < b.beginRay;
            });
            for (const DebugBatch& batch : ordered) {
                debugSegments->insert(debugSegments->end(), batch.segments.begin(), batch.segments.end());
            }
        }
    }

    return stats;
#endif
}

} // namespace

TraceStats Simulator::Run(
    const std::vector<Source>& sources,
    const Receiver& receiver,
    Echogram& echogram,
    const Settings& cfg,
    std::vector<RayDebugSegment>* debugSegments
) const {
    if (cfg.raysPerSource == 0
        || cfg.speedOfSound <= 0.0f
        || cfg.maxDuration <= 0.0f
        || cfg.maxSegmentDistance <= 0.0f
        || receiver.earRadius <= 0.0f) {
        throw std::invalid_argument("Invalid acoustic simulation settings");
    }

    echogram.Clear();
    if (debugSegments) {
        debugSegments->clear();
    }

    const ExecutionBackend activeBackend = ResolveExecutionBackend(cfg.backend);
    TraceStats stats;
    lastActiveThreads_ = 1;
    lastCudaTimings_ = {};
    if (activeBackend == ExecutionBackend::Cuda) {
#if defined(ACOUSTICS_HAS_CUDA)
        try {
            return cuda::RunTrace(bvh_, materials_, sources, receiver, cfg, echogram, debugSegments,
                                  lastCudaTimings_, cudaResources_);
        } catch (...) {
            ResetCudaResources();
            throw;
        }
#else
        throw std::runtime_error("CUDA acoustic backend requires a build with ACOUSTICS_ENABLE_CUDA=ON");
#endif
    }

#if defined(ACOUSTICS_HAS_OPENMP)
    if (cfg.enableOpenMP) {
        return RunWithOpenMP(
            bvh_, materials_, sources, receiver, echogram, cfg, activeBackend, debugSegments, lastActiveThreads_
        );
    }
#endif

    if (activeBackend != ExecutionBackend::Serial) {
        for (uint32_t sourceIdx = 0; sourceIdx < static_cast<uint32_t>(sources.size()); ++sourceIdx) {
            const Source& source = sources[sourceIdx];
            const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
            if (MaxEnergy(rayInitialEnergy) <= 0.0f) {
                continue;
            }

            if (cfg.enableDirectSound && !cfg.externalDirect) {
                DepositDirectSound(source, receiver, bvh_, cfg, echogram);
            }

            if (activeBackend == ExecutionBackend::Avx2) {
                TraceRayRangeAvx2(
                    sourceIdx, 0u, cfg.raysPerSource,
                    source, receiver, bvh_, materials_, cfg,
                    echogram, stats, debugSegments
                );
            } else {
                TraceRayRangeSse2(
                    sourceIdx, 0u, cfg.raysPerSource,
                    source, receiver, bvh_, materials_, cfg,
                    echogram, stats, debugSegments
                );
            }
        }
        return stats;
    }

    uint64_t totalRays = 0;
    if (debugSegments) {
        const auto emittingSources = std::count_if(sources.begin(), sources.end(), [&](const Source& source) {
            return !(MaxEnergy(source.power / static_cast<float>(cfg.raysPerSource)) <= 0.0f);
        });
        totalRays = static_cast<uint64_t>(emittingSources) * cfg.raysPerSource;
    }
    const uint64_t debugPathCount = std::min<uint64_t>(totalRays, 200);
    uint64_t capturedPaths = 0;
    uint64_t nextDebugRay = 0;

    std::mt19937 rng(cfg.randomSeed);
    const SimulationPrep prep = PrepareSimulation(receiver, cfg, materials_);

    for (size_t sourceIndex = 0; sourceIndex < sources.size(); ++sourceIndex) {
        const auto& source = sources[sourceIndex];
        // Početna energija po zraci za ovaj izvor: E0 = power / N
        const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
        const float initialMaxEnergy = MaxEnergy(rayInitialEnergy);

        if (initialMaxEnergy <= 0.0f) {
            continue; // Ugašen ili izvor nulte snage
        }
        // Deterministicki direktni zvuk za oba uha.
        // Poziva se samo jednom po izvoru, a ne jednom po zraci.
        if (cfg.enableDirectSound && !cfg.externalDirect) {
            DepositDirectSound(
                source,
                receiver,
                bvh_,
                cfg,
                echogram
            );
        }

        SequentialMt19937 sequentialRng{rng};
        auto captureSerial = [&](uint32_t, uint64_t emitted) -> bool {
            if (capturedPaths < debugPathCount && emitted == nextDebugRay) {
                ++capturedPaths;
                nextDebugRay = capturedPaths * totalRays / debugPathCount;
                return true;
            }
            return false;
        };
        if (cfg.matchSimdRandomDraws) {
            PerRayXorshift matched{};
            matched.seed = cfg.randomSeed;
            matched.sourceIndex = static_cast<uint32_t>(sourceIndex);
            TraceScalarRange<true>(source, 0u, cfg.raysPerSource, prep, cfg, bvh_, matched,
                                  captureSerial, echogram, stats, debugSegments);
        } else {
            TraceScalarRange(source, 0u, cfg.raysPerSource, prep, cfg, bvh_, sequentialRng,
                             captureSerial, echogram, stats, debugSegments);
        }
    }

    return stats;
}

} // namespace acoustics
