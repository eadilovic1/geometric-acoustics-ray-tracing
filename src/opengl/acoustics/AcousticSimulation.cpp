#include "acoustics/AcousticSimulation.h"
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

/// Usmjerena konusna emisija za SpotLight sa kardioidnim / glatkim opadanjem.
/// Zrake se emituju unutar konusa [0, outerAngle], a intenzitet glatko opada između innerAngle i outerAngle.
glm::vec3 SampleSpotCone(
    const Source& s,
    std::mt19937& rng,
    float& outFalloffFactor
) {
    const glm::vec3 axis = SafeUnit(s.direction, {0, -1, 0});
    glm::vec3 t, b;
    Basis(axis, t, b);

    const float outerRad = glm::radians(std::clamp(s.coneOuterAngleDeg, 0.1f, 180.0f));
    const float innerRad = glm::radians(std::clamp(s.coneInnerAngleDeg, 0.0f, s.coneOuterAngleDeg));

    const float cosOuter = std::cos(outerRad);
    const float xi1 = Rand(rng);
    const float xi2 = Rand(rng);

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
    const float kGoldenRatio = 1.0f + std::sqrt(5.0f);
    const float r = s.emitterRadius * std::sqrt((static_cast<float>(i) + 0.5f) / static_cast<float>(N));
    const float phi = glm::pi<float>() * kGoldenRatio * static_cast<float>(i);

    outOrigin = s.position + t * (r * std::cos(phi)) + b * (r * std::sin(phi));
}

// ===========================================================================
// DIO 3.3 - DIFUZNO RASIPANJE (Lambertov kosinusni zakon)
// ===========================================================================

/// Kosinusno ponderisano uzorkovanje polusfere prema Lambertovom kosinusnom zakonu.
/// Vjerovatnoća smjera je proporcionalna sa cos(theta) (odjeljak 6.3 i stavka 3.3).
glm::vec3 SampleCosineHemisphere(const glm::vec3& normal, std::mt19937& rng) {
    glm::vec3 t, b;
    Basis(normal, t, b);

    const float xi1 = Rand(rng);
    const float xi2 = Rand(rng);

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
    return *std::max_element(e.values.begin(), e.values.end());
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
    std::vector<float> clampedScattering;
    OctaveBands fallbackReflected = OctaveBands::Zero();
    float fallbackScattering = 0.0f;
};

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
    prep.clampedScattering.resize(materialCount);
    for (size_t id = 0; id < materialCount; ++id) {
        const AcousticMaterial& material = materials.GetMaterial(static_cast<uint32_t>(id));
        prep.reflectedEnergy[id] = material.ReflectedEnergy();
        prep.clampedScattering[id] = std::clamp(material.scattering, 0.0f, 1.0f);
    }

    // Same out-of-range object as AcousticMaterialLibrary::GetMaterial.
    const AcousticMaterial& fallback = materials.GetMaterial(static_cast<uint32_t>(materialCount));
    prep.fallbackReflected = fallback.ReflectedEnergy();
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
        const OctaveBands arrivingEnergy = AtDistance(
            ray.energy,
            midT,
            prep.clampedAir
        ) * shadowFactor;

        // Fizikalna gustina energije prema teoretskoj osnovi:
        // Delta E_b = (E_b * l) / (c * Vd)
        const float depositScale = chord / prep.depositDenominator;
        const OctaveBands depositedEnergy = arrivingEnergy * depositScale;

        // Vremenski interval boravka unutar sfere uha: [tStart, tEnd]
        const float tStart = (ray.distanceTraveled + nearT) / prep.speedOfSound;
        const float tEnd   = (ray.distanceTraveled + farT)  / prep.speedOfSound;

        // Kontinuirani raspodijeljeni upis tetive u vremenske binove ehograma (48 kHz)
        out.DepositChordSpan(isLeft, tStart, tEnd, depositedEnergy);
    }
}

} // anonymous namespace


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
// DIO 3 - GLAVNI ALGORITAM SIMULACIJE (Simulator::Run)
// ===========================================================================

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

    uint64_t totalRays = 0;
    if (debugSegments) {
        debugSegments->clear();
        const auto emittingSources = std::count_if(sources.begin(), sources.end(), [&](const Source& source) {
            return !(MaxEnergy(source.power / static_cast<float>(cfg.raysPerSource)) <= 0.0f);
        });
        totalRays = static_cast<uint64_t>(emittingSources) * cfg.raysPerSource;
    }
    const uint64_t debugPathCount = std::min<uint64_t>(totalRays, 200);
    uint64_t capturedPaths = 0;
    uint64_t nextDebugRay = 0;

    TraceStats stats;
    std::mt19937 rng(cfg.randomSeed);
    const SimulationPrep prep = PrepareSimulation(receiver, cfg, materials_);

    for (const auto& source : sources) {
        // Početna energija po zraci za ovaj izvor: E0 = power / N
        const OctaveBands rayInitialEnergy = source.power / static_cast<float>(cfg.raysPerSource);
        const float initialMaxEnergy = MaxEnergy(rayInitialEnergy);
        const float energyCutoff = initialMaxEnergy * cfg.minEnergyFraction;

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
                rayDirection = SampleSpotCone(source, rng, falloff);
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
                const float remainingDistance = prep.maxPathLength - ray.distanceTraveled;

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
                // Monte Carlo prijemnik obradjuje samo reflektovane zrake
                // za omnidirekcionalni izvor.
                // Time izbjegavamo dvostruko racunanje direktnog zvuka.
                if (!cfg.enableDirectSound ||
                    source.pattern != Source::Pattern::Omni ||
                    ray.bounceCount > 0) {
                    CheckReceiver(ray, segment, prep, echogram, stats);
                }

                // Napredovanje zrake duž segmenta
                ray.Advance(segment);

                // Fizičko slabljenje u zraku duž segmenta (ISO 9613-1)
                ray.energy = AtDistance(ray.energy, segment, prep.clampedAir);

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

                // Interakcija sa materijalom površine.
                // Invalid ids keep GetMaterial's fallback coefficients.
                const bool knownMaterial = hit.materialId < prep.reflectedEnergy.size();
                const OctaveBands& reflected = knownMaterial
                    ? prep.reflectedEnergy[hit.materialId]
                    : prep.fallbackReflected;
                const float scattering = knownMaterial
                    ? prep.clampedScattering[hit.materialId]
                    : prep.fallbackScattering;

                // 1. Apsorpcija: energija se množi faktorom refleksije (1 - alpha_b)
                ray.energy *= reflected;

                // Orijentacija normale prema nailazećoj zraci
                const glm::vec3 normal = SafeUnit(
                    glm::dot(hit.normal, ray.direction) < 0.0f ? hit.normal : -hit.normal,
                    {0, 1, 0}
                );

                // 2. Spekularno odbijanje: r = d - 2(d . n)n
                const glm::vec3 specularDir = glm::reflect(ray.direction, normal);

                // 3. Difuzno rasipanje (Lambertov kosinusni zakon)
                const bool isDiffuse = Rand(rng) < scattering;
                const glm::vec3 nextDirection = isDiffuse
                    ? SampleCosineHemisphere(normal, rng)
                    : specularDir;

                // 4. Ruski rulet: aktivira se tek kad energija padne ispod -60 dB (10^-6 E0)
                // Zraka se s vjerovatnoćom p = 0.1 gasi, a preživjela skalira sa 1/(1-p)
                // (nepristrasna ocjena bez unošenja varijanse u rane refleksije!)
                const float currentMax = MaxEnergy(ray.energy);
                if (currentMax < energyCutoff) {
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
