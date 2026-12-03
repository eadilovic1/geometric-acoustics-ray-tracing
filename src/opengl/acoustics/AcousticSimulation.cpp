#include "acoustics/AcousticSimulation.h"
#include "acoustics/SimdMath.h"
#include "acoustics/SimdRng.h"
#include "core/Camera.h"
#include "scene/LightEnvironment.h"
#include "acoustics/DirectSound.h"

#include <glm/gtc/constants.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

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
glm::vec3 SampleFibonacciSphere(uint32_t i, uint32_t N) {
    const float kGoldenRatio = 1.0f + std::sqrt(5.0f); // 1 + sqrt(5)
    const float z = 1.0f - (2.0f * (static_cast<float>(i) + 0.5f)) / static_cast<float>(N);
    const float sinTheta = std::sqrt(std::max(0.0f, 1.0f - z * z));
    const float phi = glm::pi<float>() * kGoldenRatio * static_cast<float>(i);
    return glm::vec3(sinTheta * std::cos(phi), sinTheta * std::sin(phi), z);
}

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

// ===========================================================================
// DIO 3.2 - SLABLJENJE ENERGIJE U ZRAKU (ISO 9613-1)
// ===========================================================================

/// Eksponencijalno slabljenje energije u zraku: E = E0 * exp(-m_b * dist)
OctaveBands AtDistance(
    const OctaveBands& energy,
    float dist,
    const OctaveBands& air
) {
    return AttenuateAtDistance(energy, dist, air);
}

/// Najveća energija među frekvencijskim opsezima
float MaxEnergy(const OctaveBands& e) {
    return e.MaxEnergy();
}

// ===========================================================================
// DIO 4.3 - BINAURALNA DETEKCIJA TETIVE I ENERGIJSKI UPIS
// ===========================================================================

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

        // Analitički presjek segmenta zrake sa sferom uha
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

        // Energija na sredini tetive nakon prolaska kroz zrak
        const OctaveBands attenuated = AtDistance(
            ray.energy,
            midT,
            settings.airAbsorption
        );
        const OctaveBands arrivingEnergy = occluded ? (attenuated * cache.headTransmittance) : attenuated;

        // Fizikalna gustina energije prema teoretskoj osnovi:
        // Delta E_b = (E_b * l) / (c * Vd)
        const float depositScale = chord * cache.invSpeedVd;
        const OctaveBands depositedEnergy = arrivingEnergy * depositScale;

        // Vremenski interval boravka unutar sfere uha: [tStart, tEnd]
        const float tStart = (ray.distanceTraveled + nearT) * cache.invSpeedOfSound;
        const float tEnd   = (ray.distanceTraveled + farT)  * cache.invSpeedOfSound;

        // Kontinuirani raspodijeljeni upis tetive u vremenske binove ehograma (48 kHz)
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

void TraceRayRangeSse2(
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
    const bool skipDirectOnBounce0 = cfg.enableDirectSound && (source.pattern == Source::Pattern::Omni);

    for (uint32_t i = beginRay; i < endRay; ++i) {
        const bool capturePath = outDebugSegments && detail::ShouldCaptureDebugRay(i, cfg.raysPerSource);
        ++outStats.emitted;

        simd::SimdRngScalar rng;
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

        AcousticRay ray(rayOrigin, rayDirection, rayEnergy);

        for (;;) {
            if (ray.bounceCount > cfg.maxBounces) {
                break;
            }

            const float remainingDistance = cfg.speedOfSound * cfg.maxDuration - ray.distanceTraveled;
            if (remainingDistance <= 0.0f) {
                break;
            }

            const float maxT = std::min(remainingDistance, cfg.maxSegmentDistance);
            float hitDistance = maxT;
            glm::vec3 hitNormal{0.0f};
            uint32_t hitMaterialId = 0;
            const bool hasHit = bvh.IntersectBVH4(
                ray.origin, ray.direction, ray.invDirection,
                cfg.rayOffset, maxT, hitDistance, hitNormal, hitMaterialId
            );
            const float segment = hasHit ? hitDistance : maxT;

            if (capturePath) {
                outDebugSegments->push_back({ray.origin, ray.PointAt(segment), ray.bounceCount});
            }

            ++outStats.segments;

            if (!skipDirectOnBounce0 || ray.bounceCount > 0) {
                CheckReceiver(ray, segment, receiverCache, cfg, outEchogram, outStats);
            }

            ray.Advance(segment);
            if (hasAirAbsorption) {
                ray.energy = AtDistance(ray.energy, segment, cfg.airAbsorption);
            }

            if (!hasHit) {
                ++outStats.escaped;
                break;
            }

            ++outStats.surfaceHits;

            if (ray.bounceCount >= cfg.maxBounces) {
                break;
            }

            // Draw fixed 4 random values per bounce to match SimdRng8 stream parity.
            const float xiScatter = rng.NextFloat();
            const float xi1 = rng.NextFloat();
            const float xi2 = rng.NextFloat();
            const float xiRR = rng.NextFloat();

            const AcousticMaterial& material = materials.GetMaterial(hitMaterialId);
            ray.energy *= material.ReflectedEnergy();

            const glm::vec3 normal = SafeUnit(
                glm::dot(hitNormal, ray.direction) < 0.0f ? hitNormal : -hitNormal,
                {0.0f, 1.0f, 0.0f}
            );
            const glm::vec3 specularDir = glm::reflect(ray.direction, normal);
            const bool isDiffuse = xiScatter < std::clamp(material.scattering, 0.0f, 1.0f);
            const glm::vec3 nextDirection = isDiffuse
                ? SampleCosineHemisphere(normal, xi1, xi2)
                : specularDir;

            const float currentMax = MaxEnergy(ray.energy);
            if (currentMax < rrThreshold) {
                if (xiRR < cfg.russianRouletteProb) {
                    ++outStats.russianRouletteKills;
                    break;
                }
                ray.energy *= rrSurviveScale;
            }

            ray.origin += normal * cfg.rayOffset;
            ray.SetDirection(nextDirection);
            ++ray.bounceCount;
        }
    }
}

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

    if (activeBackend != ExecutionBackend::Serial) {
        for (uint32_t sourceIdx = 0; sourceIdx < static_cast<uint32_t>(sources.size()); ++sourceIdx) {
            const Source& source = sources[sourceIdx];
            const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
            if (MaxEnergy(rayInitialEnergy) <= 0.0f) {
                continue;
            }

            if (cfg.enableDirectSound) {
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
    const detail::ReceiverCache receiverCache = detail::BuildReceiverCache(receiver, cfg);

    for (const auto& source : sources) {
        // Početna energija po zraci za ovaj izvor: E0 = power / N
        const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
        const float initialMaxEnergy = MaxEnergy(rayInitialEnergy);

        if (initialMaxEnergy <= 0.0f) {
            continue; // Ugašen ili izvor nulte snage
        }
        // Deterministicki direktni zvuk za oba uha.
        // Poziva se samo jednom po izvoru, a ne jednom po zraci.
        if (cfg.enableDirectSound) {
            DepositDirectSound(
                source,
                receiver,
                bvh_,
                cfg,
                echogram
            );
        }

        for (uint32_t i = 0; i < cfg.raysPerSource; ++i) {
            const bool capturePath = capturedPaths < debugPathCount && stats.emitted == nextDebugRay;
            if (capturePath) {
                ++capturedPaths;
                nextDebugRay = capturedPaths * totalRays / debugPathCount;
            }
            ++stats.emitted;

            glm::vec3 rayOrigin = source.position;
            glm::vec3 rayDirection{0.0f, 0.0f, -1.0f};
            OctaveBands rayEnergy = rayInitialEnergy;

            // 1. Emisija u zavisnosti od tipa izvora
            if (source.pattern == Source::Pattern::Omni) {
                // Tačkasti izvor: Fibonaccijeva sferna spirala (minimalna varijansa)
                rayDirection = SampleFibonacciSphere(i, cfg.raysPerSource);
            } else if (source.pattern == Source::Pattern::Cone) {
                // Spot konus sa kardioidnim opadanjem ka rubu
                float falloff = 1.0f;
                rayDirection = SampleSpotConeWithRng(source, [&]() { return Rand(rng); }, falloff);
                rayEnergy = rayEnergy * falloff;
            } else if (source.pattern == Source::Pattern::Parallel) {
                // Ravni talas: paralelne zrake sa diska aperture
                SampleParallelRay(source, i, cfg.raysPerSource, rayOrigin, rayDirection);
            }

            AcousticRay ray(rayOrigin, rayDirection, rayEnergy);

            // 2. Praćenje zrake kroz višestruke refleksije
            for (;;) {
                // Zaustavljanje zbog prevelikog broja odskoka
                if (ray.bounceCount > cfg.maxBounces) {
                    break;
                }

                // Preostala dozvoljena putanja do maxDuration
                const float remainingDistance =
                    cfg.speedOfSound * cfg.maxDuration - ray.distanceTraveled;

                if (remainingDistance <= 0.0f) {
                    break;
                }

                const float maxT = std::min(remainingDistance, cfg.maxSegmentDistance);

                // BVH presjek sa geometrijom scene
                const AcousticHit hit = bvh_.Intersect(ray, cfg.rayOffset, maxT);
                const float segment = hit.HasHit() ? hit.distance : maxT;

                if (capturePath)
                    debugSegments->push_back({ray.origin, ray.PointAt(segment), ray.bounceCount});

                ++stats.segments;

                // Kada je deterministicki direktni zvuk ukljucen,
                // Monte Carlo prijemnik obradjuje samo reflektovane zrake.
                // Time izbjegavamo dvostruko racunanje direktnog zvuka.
                if (!cfg.enableDirectSound ||
                    source.pattern != Source::Pattern::Omni ||
                    ray.bounceCount > 0) {
                    CheckReceiver(ray, segment, receiverCache, cfg, echogram, stats);
                }

                // Napredovanje zrake duž segmenta
                ray.Advance(segment);

                // Fizičko slabljenje u zraku duž segmenta (ISO 9613-1)
                ray.energy = AtDistance(ray.energy, segment, cfg.airAbsorption);

                // Ako nema presjeka sa geometrijom, zraka napušta scenu
                if (!hit.HasHit()) {
                    ++stats.escaped;
                    break;
                }

                ++stats.surfaceHits;

                // Ako smo dostigli maksimalan broj odskoka, završavamo
                if (ray.bounceCount >= cfg.maxBounces) {
                    break;
                }

                // Interakcija sa materijalom površine
                const AcousticMaterial& material = materials_.GetMaterial(hit.materialId);

                // 1. Apsorpcija: energija se množi faktorom refleksije (1 - alpha_b)
                ray.energy *= material.ReflectedEnergy();

                // Orijentacija normale prema nailazećoj zraci
                const glm::vec3 normal = SafeUnit(
                    glm::dot(hit.normal, ray.direction) < 0.0f ? hit.normal : -hit.normal,
                    {0, 1, 0}
                );

                // 2. Spekularno odbijanje: r = d - 2(d . n)n
                const glm::vec3 specularDir = glm::reflect(ray.direction, normal);

                // 3. Difuzno rasipanje (Lambertov kosinusni zakon)
                const bool isDiffuse = Rand(rng) < std::clamp(material.scattering, 0.0f, 1.0f);
                const glm::vec3 nextDirection = isDiffuse
                    ? SampleCosineHemisphere(normal, Rand(rng), Rand(rng))
                    : specularDir;

                // 4. Ruski rulet: aktivira se tek kad energija padne ispod -60 dB (10^-6 E0)
                // Zraka se s vjerovatnoćom p = 0.1 gasi, a preživjela skalira sa 1/(1-p)
                // (nepristrasna ocjena bez unošenja varijanse u rane refleksije!)
                const float currentMax = MaxEnergy(ray.energy);
                if (currentMax < initialMaxEnergy * cfg.minEnergyFraction) {
                    if (Rand(rng) < cfg.russianRouletteProb) {
                        ++stats.russianRouletteKills;
                        break;
                    }
                    ray.energy *= (1.0f / (1.0f - cfg.russianRouletteProb));
                }

                // Pomak ishodišta duž normale radi sprječavanja samo-presjeka
                ray.origin += normal * cfg.rayOffset;
                ray.SetDirection(nextDirection);

                ++ray.bounceCount;
            }
        }
    }

    return stats;
}

} // namespace acoustics
