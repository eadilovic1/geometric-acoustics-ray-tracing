#include "acoustics/AcousticGeometry.h"
#include "acoustics/AcousticSimulation.h"
#include "acoustics/AudioEngine.h"
#include "acoustics/BVH.h"

#include <spdlog/spdlog.h>
#include <assimp/Importer.hpp>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

uint32_t g_seed = 42;
constexpr uint32_t kMaxBounces = 50;
constexpr float kDurationSec = 2.0f;
constexpr double kProfileTargetSec = 3.0;
constexpr int kProfileRepeatCap = 60;
constexpr std::array<uint32_t, 5> kSuiteRays{50'000u, 100'000u, 250'000u, 500'000u, 1'000'000u};

const glm::vec3 kRoomDimensions{10.0f, 3.0f, 8.0f};
const glm::vec3 kRoomCenter{0.0f, 1.5f, 0.0f};
const glm::vec3 kListenerPosition{0.0f, 1.5f, 0.5f};
const glm::vec3 kSourcePosition{0.0f, 1.5f, -1.5f};

volatile double g_consume = 0.0;

void Consume(double value) {
    g_consume = value;
}

struct Options {
    uint32_t rays = 100'000;
    int repeats = 5;
    int warmup = 1;
    uint32_t subdivisions = 0;
    bool suite = false;
    bool profile = false;
    bool audio = true;
    bool repeatsExplicit = false;
    std::string variant = "serial";
    bool openmp = false;
    int threads = 1;
    std::string schedule = "static";
    bool openmpMatrix = false;
    bool packetGeometry = true;
    bool lean = false;
    acoustics::Sse2TraceMode sse2Mode = acoustics::Settings::DefaultSse2TraceMode;
    bool fastSlabs = false;
    bool packetBvh = false;
    bool matchedRng = false;
    bool matchedEmission = false;
    bool directOnly = false;
    bool directSound = false;
    std::optional<uint32_t> cudaBlockSize;
    std::optional<uint32_t> cudaDirectLimit;
    std::optional<acoustics::CudaTraversal> cudaTraversal;
    bool cudaOptimized = false;
    bool cudaCacheScene = false;
    bool cudaReuseBuffers = false;
    bool cudaTrimOutput = false;
    bool cudaCold = false;
    uint32_t minLanes = 1;
    uint32_t directLimit = acoustics::Settings::DefaultDirectPacketTriangleLimit;
    uint32_t bisections = 0;
    uint32_t panels = 0;
    std::optional<std::filesystem::path> neon;
    std::optional<std::filesystem::path> csv;
    std::optional<std::filesystem::path> summary;
};

struct VariantRun {
    acoustics::ExecutionBackend backend = acoustics::ExecutionBackend::Serial;
    const char* label = "serial";
    bool openmp = false;
    int threads = 1;
    acoustics::WorkSchedule schedule = acoustics::WorkSchedule::Static;
};

struct Moments {
    double mean = 0.0;
    double median = 0.0;
    double minimum = 0.0;
    double stddev = 0.0;
};

struct Fingerprint {
    acoustics::TraceStats stats{};
    double energy = 0.0;
};

bool SameFingerprint(const Fingerprint& a, const Fingerprint& b) {
    return a.stats.emitted == b.stats.emitted
        && a.stats.segments == b.stats.segments
        && a.stats.surfaceHits == b.stats.surfaceHits
        && a.stats.earHits == b.stats.earHits
        && a.stats.headOcclusions == b.stats.headOcclusions
        && a.stats.escaped == b.stats.escaped
        && a.stats.russianRouletteKills == b.stats.russianRouletteKills
        && a.energy == b.energy;
}

void PrintUsage() {
    std::cout
        << "AcousticsSerialBench — serial acoustic timing harness\n"
        << "  --rays N       rays per source (default 100000)\n"
        << "  --repeats N    timed repetitions of each phase (default 5)\n"
        << "  --warmup N     untimed repetitions before each phase (default 1)\n"
        << "  --subdivide N split each room triangle into four N times (0 to 5)\n"
        << "  --suite        measure 50000, 100000, 250000, 500000 and 1000000 rays\n"
        << "  --csv PATH     append rows; the header is written when the file is empty\n"
        << "  --profile      no audio; trace repeats stay under --repeats.\n"
        << "                 When --repeats is omitted and one pass is shorter than\n"
        << "                 " << kProfileTargetSec << " s, trace repeats increase up to\n"
        << "                 " << kProfileRepeatCap << " so CPU sampling has a longer window.\n"
        << "  --no-audio     skip RIR synthesis and convolution\n"
        << "  --variant V    backend variant: serial (default), sse2, avx2, auto, cuda, all\n"
        << "  --cuda-preset reference|optimized (default reference)\n"
        << "  --cuda-block N    CUDA threads per block (default 128)\n"
        << "  --cuda-scene-cache --cuda-reuse-buffers --cuda-trim-output\n"
        << "  --cuda-traversal bvh|direct|auto --cuda-direct-limit N (reference 12, optimized 48)\n"
        << "  --cuda-run cold|warm (default warm, cold clears resident resources per sample)\n"
        << "  --direct-sound    enable deterministic Omni direct sound\n"
        << "  --seed N --matched-rng   configure seed or match SIMD bounce draws in Serial\n"
        << "  --matched-emission --direct-only   match SIMD omni emission or disable bounces\n"
        << "  --bisect N --direct-limit N   bisect walls or override direct-kernel threshold\n"
        << "  --panels N    add deterministic interior baffles (up to 24)\n"
        << "  --packet-bvh --fast-slabs --min-lanes N   configure packet traversal\n"
        << "  --sse2-mode MODE   original, acoustic, geometry, optimized, or packet\n"
        << "  --lean-bvh4 --original-bvh4  compare closest-hit outputs\n"
        << "  --bvh4       force BVH4 for AVX2 trace comparisons\n"
        << "  --neon PATH  load the Neon City glTF geometry\n"
        << "  --openmp       trace with OpenMP using --threads and --schedule\n"
        << "  --threads N    OpenMP worker count (default 1)\n"
        << "  --schedule S   static (default), dynamic, or guided\n"
        << "  --openmp-matrix  serial/sse2/avx2 plus scalar and AVX2 OpenMP at 1,2,4,8,16 threads\n"
        << "  --summary PATH write the OpenMP scaling table\n";
}

bool ParseUint(const std::string& text, uint32_t& out) {
    if (text.empty() || !std::all_of(text.begin(), text.end(), [](unsigned char c) { return std::isdigit(c); }))
        return false;
    try {
        const unsigned long value = std::stoul(text);
        if (value == 0 || value > std::numeric_limits<uint32_t>::max())
            return false;
        out = static_cast<uint32_t>(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool ParseInt(const std::string& text, int& out) {
    uint32_t value = 0;
    if (!ParseUint(text, value) || value > static_cast<uint32_t>(std::numeric_limits<int>::max()))
        return false;
    out = static_cast<int>(value);
    return true;
}

bool ParseArgs(int argc, char** argv, Options& options, std::string& error) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto requireValue = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                error = std::string(name) + " needs a value";
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            PrintUsage();
            return false;
        }
        if (arg == "--suite") {
            options.suite = true;
            continue;
        }
        if (arg == "--profile") {
            options.profile = true;
            options.audio = false;
            continue;
        }
        if (arg == "--no-audio") {
            options.audio = false;
            continue;
        }
        if (arg == "--rays") {
            const char* value = requireValue("--rays");
            if (!value)
                return false;
            if (!ParseUint(value, options.rays)) {
                error = "--rays expects a positive integer";
                return false;
            }
            continue;
        }
        if (arg == "--repeats") {
            const char* value = requireValue("--repeats");
            if (!value)
                return false;
            if (!ParseInt(value, options.repeats)) {
                error = "--repeats expects a positive integer";
                return false;
            }
            options.repeatsExplicit = true;
            continue;
        }
        if (arg == "--warmup") {
            const char* value = requireValue("--warmup");
            if (!value)
                return false;
            uint32_t warmup = 0;
            if (!ParseUint(value, warmup) && value != std::string("0")) {
                error = "--warmup expects a non-negative integer";
                return false;
            }
            if (value == std::string("0"))
                options.warmup = 0;
            else
                options.warmup = static_cast<int>(warmup);
            continue;
        }
        if (arg == "--sse2-mode") {
            const char* value = requireValue("--sse2-mode");
            if (!value)
                return false;
            using Mode = acoustics::Sse2TraceMode;
            const std::string_view mode(value);
            if (mode == "original") options.sse2Mode = Mode::Original;
            else if (mode == "acoustic") options.sse2Mode = Mode::Acoustic;
            else if (mode == "geometry") options.sse2Mode = Mode::Geometry;
            else if (mode == "optimized") options.sse2Mode = Mode::Optimized;
            else if (mode == "packet") options.sse2Mode = Mode::Packet;
            else {
                error = "Unknown SSE2 mode: " + std::string(mode);
                return false;
            }
            continue;
        }
        if (arg == "--original-bvh4") {
            options.packetGeometry = false;
            options.lean = false;
            continue;
        }
        if (arg == "--lean-bvh4") {
            options.lean = true;
            options.packetGeometry = false;
            continue;
        }
        if (arg == "--fast-slabs") {
            options.fastSlabs = true;
            continue;
        }
        if (arg == "--packet-bvh") {
            options.packetBvh = true;
            continue;
        }
        if (arg == "--matched-emission") {
            options.matchedEmission = true;
            continue;
        }
        if (arg == "--direct-sound") {
            options.directSound = true;
            continue;
        }
        if (arg == "--cuda-preset") {
            const char* value = requireValue("--cuda-preset");
            if (!value) return false;
            const std::string_view preset = value;
            if (preset != "reference" && preset != "optimized") {
                error = "--cuda-preset expects reference or optimized";
                return false;
            }
            options.cudaOptimized = preset == "optimized";
            continue;
        }
        if (arg == "--cuda-scene-cache") {
            options.cudaCacheScene = true;
            continue;
        }
        if (arg == "--cuda-reuse-buffers") {
            options.cudaReuseBuffers = true;
            continue;
        }
        if (arg == "--cuda-trim-output") {
            options.cudaTrimOutput = true;
            continue;
        }
        if (arg == "--cuda-traversal") {
            const char* value = requireValue("--cuda-traversal");
            if (!value) return false;
            const std::string_view traversal = value;
            if (traversal == "bvh") options.cudaTraversal = acoustics::CudaTraversal::Bvh;
            else if (traversal == "direct") options.cudaTraversal = acoustics::CudaTraversal::Direct;
            else if (traversal == "auto") options.cudaTraversal = acoustics::CudaTraversal::Auto;
            else {
                error = "--cuda-traversal expects bvh, direct or auto";
                return false;
            }
            continue;
        }
        if (arg == "--cuda-direct-limit") {
            const char* value = requireValue("--cuda-direct-limit");
            uint32_t limit = 0;
            if (!value || (std::string_view(value) != "0" && !ParseUint(value, limit))) {
                error = "--cuda-direct-limit expects a non-negative integer";
                return false;
            }
            options.cudaDirectLimit = limit;
            continue;
        }
        if (arg == "--cuda-run") {
            const char* value = requireValue("--cuda-run");
            if (!value) return false;
            const std::string_view mode = value;
            if (mode != "cold" && mode != "warm") {
                error = "--cuda-run expects cold or warm";
                return false;
            }
            options.cudaCold = mode == "cold";
            continue;
        }
        if (arg == "--cuda-block") {
            const char* value = requireValue("--cuda-block");
            uint32_t blockSize = 0;
            if (!value || !ParseUint(value, blockSize) || blockSize > 1024) {
                error = "--cuda-block expects a thread count from 1 to 1024";
                return false;
            }
            options.cudaBlockSize = blockSize;
            continue;
        }
        if (arg == "--direct-only") {
            options.directOnly = true;
            continue;
        }
        if (arg == "--matched-rng") {
            options.matchedRng = true;
            continue;
        }
        if (arg == "--seed" || arg == "--bisect" || arg == "--direct-limit" || arg == "--min-lanes" || arg == "--panels") {
            const char* value = requireValue(arg.c_str());
            uint32_t n = 0;
            if (!value || !ParseUint(value, n) || (arg == "--bisect" && n > 10) ||
                (arg == "--min-lanes" && n > 8) || (arg == "--panels" && n > 24)) {
                error = "Invalid value for " + arg;
                return false;
            }
            if (arg == "--seed") g_seed = n;
            if (arg == "--bisect") options.bisections = n;
            if (arg == "--direct-limit") options.directLimit = n;
            if (arg == "--min-lanes") options.minLanes = n;
            if (arg == "--panels") options.panels = n;
            continue;
        }
        if (arg == "--bvh4") {
            options.packetGeometry = false;
            continue;
        }
        if (arg == "--neon") {
            const char* value = requireValue("--neon");
            if (!value)
                return false;
            options.neon = std::filesystem::path(value);
            continue;
        }
        if (arg == "--subdivide") {
            const char* value = requireValue("--subdivide");
            if (!value || std::string_view(value).size() != 1 || *value < '0' || *value > '5') {
                error = "--subdivide requires an integer from 0 to 5";
                return false;
            }
            options.subdivisions = static_cast<uint32_t>(*value - '0');
            continue;
        }
        if (arg == "--csv") {
            const char* value = requireValue("--csv");
            if (!value)
                return false;
            options.csv = std::filesystem::path(value);
            continue;
        }
        if (arg == "--variant") {
            const char* value = requireValue("--variant");
            if (!value)
                return false;
            std::string v = value;
            std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (v != "serial" && v != "sse2" && v != "avx2" && v != "auto" && v != "cuda" && v != "all") {
                error = "--variant expects serial, sse2, avx2, auto, cuda, or all";
                return false;
            }
            options.variant = std::move(v);
            continue;
        }
        if (arg == "--openmp") {
            options.openmp = true;
            continue;
        }
        if (arg == "--openmp-matrix") {
            options.openmpMatrix = true;
            continue;
        }
        if (arg == "--threads") {
            const char* value = requireValue("--threads");
            if (!value)
                return false;
            if (!ParseInt(value, options.threads)) {
                error = "--threads expects a positive integer";
                return false;
            }
            continue;
        }
        if (arg == "--schedule") {
            const char* value = requireValue("--schedule");
            if (!value)
                return false;
            options.schedule = value;
            std::transform(options.schedule.begin(), options.schedule.end(), options.schedule.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            if (options.schedule != "static" && options.schedule != "dynamic" && options.schedule != "guided") {
                error = "--schedule expects static, dynamic, or guided";
                return false;
            }
            continue;
        }
        if (arg == "--summary") {
            const char* value = requireValue("--summary");
            if (!value)
                return false;
            options.summary = std::filesystem::path(value);
            continue;
        }
        error = "Unknown argument: " + arg;
        return false;
    }

    if (options.variant == "cuda" && options.openmpMatrix) {
        error = "--variant cuda cannot be combined with --openmp-matrix";
        return false;
    }
    if (options.profile)
        options.audio = false;
    return true;
}

double ElapsedMs(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

Moments Summarize(std::vector<double> samples) {
    Moments moments;
    if (samples.empty())
        return moments;
    moments.minimum = *std::min_element(samples.begin(), samples.end());
    const double sum = std::accumulate(samples.begin(), samples.end(), 0.0);
    moments.mean = sum / static_cast<double>(samples.size());
    std::sort(samples.begin(), samples.end());
    const std::size_t count = samples.size();
    if (count % 2 == 1)
        moments.median = samples[count / 2];
    else
        moments.median = 0.5 * (samples[count / 2 - 1] + samples[count / 2]);
    if (count > 1) {
        double squared = 0.0;
        for (double sample : samples) {
            const double delta = sample - moments.mean;
            squared += delta * delta;
        }
        moments.stddev = std::sqrt(squared / static_cast<double>(count - 1));
    }
    return moments;
}

int TraceRepeats(const Options& options, double warmupMs) {
    if (!options.profile || options.repeatsExplicit || !(warmupMs > 0.0))
        return options.repeats;
    const double warmupSec = warmupMs / 1000.0;
    if (warmupSec * static_cast<double>(options.repeats) >= kProfileTargetSec)
        return options.repeats;
    const int needed = static_cast<int>(std::ceil(kProfileTargetSec / warmupSec));
    return std::clamp(std::max(needed, options.repeats), 1, kProfileRepeatCap);
}

acoustics::WorkSchedule ParseSchedule(const std::string& name) {
    if (name == "dynamic")
        return acoustics::WorkSchedule::Dynamic;
    if (name == "guided")
        return acoustics::WorkSchedule::Guided;
    return acoustics::WorkSchedule::Static;
}

acoustics::Settings MakeSettings(uint32_t rays, const VariantRun& variant, const Options& options) {
    acoustics::Settings settings;
    settings.raysPerSource = rays;
    settings.maxBounces = options.directOnly ? 0 : kMaxBounces;
    settings.maxDuration = options.neon ? 0.3f : kDurationSec;
    settings.randomSeed = g_seed;
    settings.backend = variant.backend;
    if (variant.backend == acoustics::ExecutionBackend::Cuda) {
        if (options.cudaOptimized) settings.UseOptimizedCuda();
        settings.cudaBlockSize = options.cudaBlockSize.value_or(settings.cudaBlockSize);
        settings.cudaDirectTriangleLimit = options.cudaDirectLimit.value_or(settings.cudaDirectTriangleLimit);
        settings.cudaTraversal = options.cudaTraversal.value_or(settings.cudaTraversal);
        settings.cudaCacheScene |= options.cudaCacheScene;
        settings.cudaReuseBuffers |= options.cudaReuseBuffers;
        settings.cudaTrimOutput |= options.cudaTrimOutput;
    }
    settings.enableDirectSound = options.directSound;
    settings.enableSmallScenePacketGeometry = options.packetGeometry;
    settings.directPacketTriangleLimit = options.directLimit;
    settings.enableLeanBvh4 = options.lean;
    settings.sse2TraceMode = options.sse2Mode;
    settings.packetBvhFastSlabs = options.fastSlabs;
    settings.enablePacketBvh = options.packetBvh;
    settings.packetBvhMinLanes = options.minLanes;
    settings.matchSimdRandomDraws = options.matchedRng;
    settings.matchSimdOmniEmission = options.matchedEmission;
    settings.enableOpenMP = variant.openmp;
    settings.numThreads = variant.threads;
    settings.workSchedule = variant.schedule;
    settings.SetAirConditions({});
    return settings;
}

acoustics::Source MakeSource(const Options& options) {
    acoustics::Source source;
    source.pattern = acoustics::Source::Pattern::Omni;
    source.position = options.neon ? glm::vec3(0.0f, 1.0f, 2.5f) : kSourcePosition;
    source.power = OctaveBands(3.0f);
    return source;
}

acoustics::Receiver MakeListener(const Options& options) {
    acoustics::Receiver listener;
    listener.headCenter = options.neon ? glm::vec3(0.0f, 1.0f, 2.0f) : kListenerPosition;
    listener.headShadow = true;
    return listener;
}

uint32_t UniformMaterial() {
    const auto& materials = AcousticMaterialLibrary::Instance();
    if (!materials.FindByName("Uniform02"))
        throw std::runtime_error("Acoustic material Uniform02 is not registered");
    return materials.GetMaterialId("Uniform02");
}

void BuildRoom(AcousticSceneGeometry& room, uint32_t materialId, uint32_t subdivisions) {
    room.Clear();
    room.AddShoeboxRoom(kRoomDimensions, materialId, materialId, materialId, kRoomCenter);
    for (uint32_t depth = 0; depth < subdivisions; ++depth) {
        const auto original = room.GetTriangles();
        room.Clear();
        for (const AcousticTriangle& tri : original) {
            const glm::vec3 ab = (tri.v0 + tri.v1) * 0.5f;
            const glm::vec3 bc = (tri.v1 + tri.v2) * 0.5f;
            const glm::vec3 ca = (tri.v2 + tri.v0) * 0.5f;
            room.AddTriangle(tri.v0, ab, ca, tri.materialId);
            room.AddTriangle(ab, tri.v1, bc, tri.materialId);
            room.AddTriangle(ca, bc, tri.v2, tri.materialId);
            room.AddTriangle(ab, bc, ca, tri.materialId);
        }
        room.SetExplicitVolume(kRoomDimensions.x * kRoomDimensions.y * kRoomDimensions.z);
    }
    if (subdivisions != 0)
        room.Finalize();
}

void BuildScene(AcousticSceneGeometry& geometry, uint32_t materialId, const Options& options) {
    if (!options.neon) {
        BuildRoom(geometry, materialId, options.subdivisions);
        for (uint32_t depth = 0; depth < options.bisections; ++depth) {
            const auto triangles = geometry.GetTriangles();
            geometry.Clear();
            for (const auto& tri : triangles) {
                const glm::vec3 points[] = {tri.v0, tri.v1, tri.v2};
                int edge = 0;
                float longest = -1.0f;
                for (int i = 0; i < 3; ++i) {
                    const auto delta = points[(i + 1) % 3] - points[i];
                    const float length = glm::dot(delta, delta);
                    if (length > longest) {
                        longest = length;
                        edge = i;
                    }
                }
                const auto a = points[edge];
                const auto b = points[(edge + 1) % 3];
                const auto c = points[(edge + 2) % 3];
                const auto midpoint = (a + b) * 0.5f;
                geometry.AddTriangle(a, midpoint, c, tri.materialId);
                geometry.AddTriangle(midpoint, b, c, tri.materialId);
            }
            geometry.Finalize();
            geometry.SetExplicitVolume(kRoomDimensions.x * kRoomDimensions.y * kRoomDimensions.z);
        }
        for (uint32_t i = 0; i < options.panels; ++i) {
            const float x = -4.0f + 1.5f * static_cast<float>(i % 6);
            const float z = -3.0f + 1.6f * static_cast<float>(i / 6);
            const glm::vec3 a(x, 0.35f, z);
            const glm::vec3 across = i % 2 == 0 ? glm::vec3(0.6f, 0.0f, 0.0f)
                                               : glm::vec3(0.0f, 0.0f, 0.6f);
            const glm::vec3 up(0.0f, 1.1f, 0.0f);
            geometry.AddQuad(a, a + across, a + across + up, a + up, materialId);
        }
        if (options.panels != 0) {
            geometry.Finalize();
            geometry.SetExplicitVolume(kRoomDimensions.x * kRoomDimensions.y * kRoomDimensions.z);
        }
        return;
    }

    Assimp::Importer importer;
    const aiScene* scene = importer.ReadFile(options.neon->string(), aiProcess_Triangulate | aiProcess_PreTransformVertices);
    if (!scene || !scene->HasMeshes())
        throw std::runtime_error("Could not read Neon City geometry: " + std::string(importer.GetErrorString()));

    geometry.Clear();
    for (unsigned i = 0; i < scene->mNumMeshes; ++i) {
        const aiMesh& mesh = *scene->mMeshes[i];
        for (unsigned j = 0; j < mesh.mNumFaces; ++j) {
            const aiFace& face = mesh.mFaces[j];
            if (face.mNumIndices != 3)
                continue;
            const auto& a = mesh.mVertices[face.mIndices[0]];
            const auto& b = mesh.mVertices[face.mIndices[1]];
            const auto& c = mesh.mVertices[face.mIndices[2]];
            geometry.AddTriangle({a.x, a.y, a.z}, {b.x, b.y, b.z}, {c.x, c.y, c.z}, materialId);
        }
    }
    geometry.Finalize();
}

double GeometrySignature(const AcousticSceneGeometry& room) {
    double signature = static_cast<double>(room.GetTriangleCount()) + static_cast<double>(room.GetEstimatedVolume());
    for (const AcousticTriangle& triangle : room.GetTriangles()) {
        signature += static_cast<double>(triangle.v0.x + triangle.v1.y + triangle.v2.z + triangle.area);
    }
    Consume(signature);
    return signature;
}

double BvhSignature(const BVH& bvh) {
    const AABB bounds = bvh.GetBounds();
    const double signature = static_cast<double>(bvh.GetNodeCount() + bvh.GetTriangleCount())
        + static_cast<double>(bounds.min.x + bounds.min.y + bounds.min.z
            + bounds.max.x + bounds.max.y + bounds.max.z);
    Consume(signature);
    return signature;
}

double EchogramEnergy(const acoustics::Echogram& echogram) {
    double energy = 0.0;
    const auto accumulate = [&](const std::vector<OctaveBands>& channel) {
        for (const OctaveBands& bin : channel) {
            for (size_t b = 0; b < OctaveBands::Count; ++b)
                energy += static_cast<double>(bin[b]);
        }
    };
    accumulate(echogram.left);
    accumulate(echogram.right);
    Consume(energy);
    return energy;
}

double AudioEnergy(const acoustics::StereoAudio& audio) {
    double energy = 0.0;
    for (float sample : audio.left)
        energy += static_cast<double>(sample);
    for (float sample : audio.right)
        energy += static_cast<double>(sample);
    Consume(energy);
    return energy;
}

acoustics::MonoAudio MakeDrySignal() {
    acoustics::MonoAudio dry;
    dry.sampleRate = 48000.0f;
    dry.samples.resize(static_cast<std::size_t>(dry.sampleRate));
    constexpr double kPi = 3.14159265358979323846;
    for (std::size_t i = 0; i < dry.samples.size(); ++i) {
        const double time = static_cast<double>(i) / static_cast<double>(dry.sampleRate);
        dry.samples[i] = static_cast<float>(std::sin(2.0 * kPi * 440.0 * time));
    }
    return dry;
}

struct Row {
    const char* variant = "serial";
    int threads = 1;
    uint32_t rays = 0;
    const char* phase = "";
    int repeats = 0;
    Moments moments;
    double raysPerSec = 0.0;
    std::uint64_t emitted = 0;
    std::uint64_t segments = 0;
    std::uint64_t surfaceHits = 0;
    std::uint64_t earHits = 0;
    double checksum = 0.0;
};

void PrintRow(const Row& row) {
    std::cout << std::fixed << std::setprecision(6)
              << "  " << row.phase
              << "  mean " << row.moments.mean << " ms"
              << "  median " << row.moments.median << " ms"
              << "  min " << row.moments.minimum << " ms"
              << "  stddev " << row.moments.stddev << " ms";
    if (row.raysPerSec > 0.0)
        std::cout << std::setprecision(1) << "  " << row.raysPerSec << " rays/s";
    if (row.segments > 0 && row.moments.mean > 0.0) {
        const double segPerSec = static_cast<double>(row.segments) / (row.moments.mean / 1000.0);
        std::cout << std::setprecision(1) << "  " << segPerSec << " segments/s";
    }
    std::cout << "\n";
}

const char* CudaTraversalName(acoustics::CudaTraversal traversal) {
    switch (traversal) {
        case acoustics::CudaTraversal::Bvh: return "bvh";
        case acoustics::CudaTraversal::Direct: return "direct";
        case acoustics::CudaTraversal::Auto: return "auto";
    }
    return "unknown";
}

class CsvWriter {
public:
    explicit CsvWriter(const std::optional<std::filesystem::path>& path) {
        if (!path)
            return;
        cudaPath_ = *path;
        *cudaPath_ += ".cuda-v3.csv";
        const bool exists = std::filesystem::exists(*path);
        const bool empty = !exists || std::filesystem::file_size(*path) == 0;
        auto samplePath = *path;
        samplePath += ".samples.csv";
        const bool samplesEmpty = !std::filesystem::exists(samplePath)
            || std::filesystem::file_size(samplePath) == 0;
        samples_.open(samplePath, std::ios::app);
        if (!samples_)
            throw std::runtime_error("Could not open CSV: " + samplePath.string());
        if (samplesEmpty)
            samples_ << "variant,threads,rays,seed,phase,repeat,ms\n";
        stream_.open(*path, std::ios::app);
        if (!stream_)
            throw std::runtime_error("Could not open CSV: " + path->string());
        if (empty) {
            stream_ << "variant,threads,rays,seed,phase,repeats,mean_ms,median_ms,min_ms,stddev_ms,"
                       "rays_per_sec,emitted,segments,surface_hits,ear_hits,checksum\n";
        }
    }

    void Write(const Row& row, const std::vector<double>& timings) {
        if (!stream_)
            return;
        for (size_t i = 0; i < timings.size(); ++i) {
            samples_ << row.variant << ',' << row.threads << ',' << row.rays << ',' << g_seed
                     << ',' << row.phase << ',' << i + 1 << ','
                     << std::fixed << std::setprecision(6) << timings[i] << '\n';
        }
        stream_ << std::fixed
                << row.variant << ',' << row.threads << ',' << row.rays << ',' << g_seed << ',' << row.phase << ',' << row.repeats << ','
                << std::setprecision(6) << row.moments.mean << ','
                << row.moments.median << ','
                << row.moments.minimum << ','
                << row.moments.stddev << ','
                << std::setprecision(3) << row.raysPerSec << ','
                << row.emitted << ',' << row.segments << ',' << row.surfaceHits << ',' << row.earHits << ','
                << std::setprecision(17) << row.checksum << '\n';
    }

    void WriteCuda(const Options& options, const acoustics::Settings& settings, std::size_t triangles,
                   int repeat, const acoustics::CudaTraceTimings& gpu, double total, const Fingerprint& result) {
        if (!cudaPath_) return;
        if (!cuda_.is_open()) {
            const bool empty = !std::filesystem::exists(*cudaPath_) || std::filesystem::file_size(*cudaPath_) == 0;
            cuda_.open(*cudaPath_, std::ios::app);
            if (!cuda_) throw std::runtime_error("Could not open CSV: " + cudaPath_->string());
            if (empty) {
                cuda_ << "scene,triangles,rays,seed,repeat,block_size,max_bounces,duration_sec,direct_sound,"
                         "resource_mode,cache_scene,reuse_buffers,trim_output,requested_traversal,actual_traversal,direct_limit,"
                         "uploaded_geometry,uploaded_materials,run_allocations,h2d_bytes,d2h_bytes,"
                         "launches,preparation_ms,h2d_ms,kernel_ms,d2h_ms,conversion_ms,direct_sound_ms,total_ms,"
                         "emitted,segments,surface_hits,ear_hits,left_ear_hits,right_ear_hits,"
                         "head_occlusions,escaped,roulette_kills,energy\n";
            }
        }
        const auto& stats = result.stats;
        cuda_ << std::setprecision(17) << (options.neon ? "neon" : "shoebox") << ',' << triangles << ','
              << settings.raysPerSource << ',' << settings.randomSeed << ',' << repeat << ','
              << settings.cudaBlockSize << ',' << settings.maxBounces << ',' << settings.maxDuration << ','
              << settings.enableDirectSound << ',' << (options.cudaCold ? "cold" : "warm") << ','
              << settings.cudaCacheScene << ',' << settings.cudaReuseBuffers << ',' << settings.cudaTrimOutput
              << ',' << CudaTraversalName(settings.cudaTraversal) << ',' << (gpu.usedDirect ? "direct" : "bvh") << ','
              << settings.cudaDirectTriangleLimit << ',' << gpu.uploadedGeometry << ',' << gpu.uploadedMaterials
              << ',' << gpu.runAllocations << ',' << gpu.h2dBytes << ',' << gpu.d2hBytes
              << ',' << gpu.kernelLaunches << ',' << gpu.preparationMs << ','
              << gpu.h2dMs << ',' << gpu.kernelMs << ',' << gpu.d2hMs << ',' << gpu.conversionMs
              << ',' << gpu.directSoundMs << ',' << total
              << ',' << stats.emitted << ',' << stats.segments << ',' << stats.surfaceHits << ',' << stats.earHits
              << ',' << stats.leftEarHits << ',' << stats.rightEarHits << ',' << stats.headOcclusions << ','
              << stats.escaped << ',' << stats.russianRouletteKills << ',' << result.energy << '\n';
    }

private:
    std::ofstream stream_;
    std::ofstream samples_;
    std::optional<std::filesystem::path> cudaPath_;
    std::ofstream cuda_;
};

std::vector<double> TimePhase(int warmup, int repeats, const auto& call) {
    for (int i = 0; i < warmup; ++i)
        call();
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeats));
    for (int i = 0; i < repeats; ++i) {
        const auto start = std::chrono::steady_clock::now();
        call();
        samples.push_back(ElapsedMs(start));
    }
    return samples;
}

bool RunRayCount(
    const Options& options,
    uint32_t rays,
    uint32_t materialId,
    const VariantRun& variant,
    CsvWriter& csv,
    std::vector<Row>& collectedRows
) {
    const acoustics::Settings settings = MakeSettings(rays, variant, options);
    const char* variantLabel = variant.label;
    const acoustics::Source source = MakeSource(options);
    const acoustics::Receiver listener = MakeListener(options);
    const std::vector<acoustics::Source> sources{source};

    std::cout << std::fixed << std::setprecision(3)
              << "\n[" << variantLabel << "] Rays " << rays << "  seed " << g_seed
              << "  speed " << settings.speedOfSound << " m/s\n";

    AcousticSceneGeometry scratch;
    const std::vector<double> geometryMs = TimePhase(options.warmup, options.repeats, [&] {
        BuildScene(scratch, materialId, options);
    });
    const double geometryChecksum = GeometrySignature(scratch);
    std::cout << "  triangles " << scratch.GetTriangleCount() << "\n";
    Row geometry;
    geometry.variant = variantLabel;
    geometry.threads = variant.openmp ? variant.threads : 1;
    geometry.rays = rays;
    geometry.phase = "geometry";
    geometry.repeats = options.repeats;
    geometry.moments = Summarize(geometryMs);
    geometry.checksum = geometryChecksum;
    PrintRow(geometry);
    csv.Write(geometry, geometryMs);
    collectedRows.push_back(geometry);

    AcousticSceneGeometry room;
    BuildScene(room, materialId, options);
    BVH bvh;
    const std::vector<double> bvhMs = TimePhase(options.warmup, options.repeats, [&] {
        bvh.Build(room);
    });
    const double bvhChecksum = BvhSignature(bvh);
    Row build;
    build.variant = variantLabel;
    build.threads = variant.openmp ? variant.threads : 1;
    build.rays = rays;
    build.phase = "bvh_build";
    build.repeats = options.repeats;
    build.moments = Summarize(bvhMs);
    build.checksum = bvhChecksum;
    PrintRow(build);
    csv.Write(build, bvhMs);
    collectedRows.push_back(build);
    if (!bvh.IsValid()) {
        std::cerr << "BVH build produced an empty tree\n";
        return false;
    }

    const acoustics::Simulator simulator(bvh, AcousticMaterialLibrary::Instance());
    acoustics::Echogram echogram(settings.maxDuration);
    const bool cuda = variant.backend == acoustics::ExecutionBackend::Cuda;
    std::optional<Fingerprint> expected;
    auto accept = [&](const Fingerprint& fingerprint) {
        Consume(fingerprint.energy + static_cast<double>(fingerprint.stats.earHits));
        if (!expected) {
            expected = fingerprint;
            return true;
        }
        if (!cuda && SameFingerprint(*expected, fingerprint))
            return true;
        const bool sameCounts = expected->stats.emitted == fingerprint.stats.emitted
            && expected->stats.segments == fingerprint.stats.segments
            && expected->stats.surfaceHits == fingerprint.stats.surfaceHits
            && expected->stats.earHits == fingerprint.stats.earHits
            && expected->stats.headOcclusions == fingerprint.stats.headOcclusions
            && expected->stats.escaped == fingerprint.stats.escaped
            && expected->stats.russianRouletteKills == fingerprint.stats.russianRouletteKills;
        const double energyDelta = std::fabs(expected->energy - fingerprint.energy);
        // Dynamic and guided give different threads different blocks on each pass.
        // Counters stay exact; only the echogram reduction order moves the last bits.
        const bool reductionOrderSchedule = variant.schedule == acoustics::WorkSchedule::Dynamic
            || variant.schedule == acoustics::WorkSchedule::Guided;
        const double cudaTolerance = 1e-10 + 1e-5 * std::abs(expected->energy);
        const bool sameEars = expected->stats.leftEarHits == fingerprint.stats.leftEarHits &&
                              expected->stats.rightEarHits == fingerprint.stats.rightEarHits;
        if (sameCounts && ((cuda && sameEars && energyDelta <= cudaTolerance) ||
                           (!cuda && reductionOrderSchedule && energyDelta <= 1e-9))) {
            if (energyDelta > 0.0) {
                std::cout << "  reduction-order energy drift " << std::setprecision(17) << energyDelta << "\n";
            }
            return true;
        }
        std::cerr << "Result changed between passes with seed " << g_seed << " and " << rays << " rays\n"
                  << "  emitted " << expected->stats.emitted << " vs " << fingerprint.stats.emitted
                  << "  earHits " << expected->stats.earHits << " vs " << fingerprint.stats.earHits
                  << "  energy " << std::setprecision(17) << expected->energy << " vs " << fingerprint.energy << "\n";
        return false;
    };

    double lastWarmupMs = 0.0;
    const int traceWarmups = cuda && !options.cudaCold && (settings.cudaCacheScene || settings.cudaReuseBuffers)
        ? std::max(1, options.warmup) : options.warmup;
    for (int i = 0; i < traceWarmups; ++i) {
        if (cuda && options.cudaCold) simulator.ResetCudaResources();
        const auto start = std::chrono::steady_clock::now();
        const acoustics::TraceStats stats = simulator.Run(sources, listener, echogram, settings, nullptr);
        if (cuda && options.cudaCold) simulator.ResetCudaResources();
        lastWarmupMs = ElapsedMs(start);
        Fingerprint fingerprint;
        fingerprint.stats = stats;
        fingerprint.energy = EchogramEnergy(echogram);
        if (!accept(fingerprint))
            return false;
    }

    const int traceRepeats = TraceRepeats(options, lastWarmupMs);
    if (options.profile && traceRepeats != options.repeats) {
        std::cout << "  profile window: warmup pass " << lastWarmupMs
                  << " ms, trace repeats " << options.repeats << " -> " << traceRepeats
                  << " (target " << kProfileTargetSec << " s, cap " << kProfileRepeatCap << ")\n";
    }

    std::vector<double> traceMs;
    traceMs.reserve(static_cast<std::size_t>(traceRepeats));
    Fingerprint last{};
    std::cout << "TRACE_BEGIN rays=" << rays << " repeats=" << traceRepeats << "\n" << std::flush;
    for (int i = 0; i < traceRepeats; ++i) {
        if (cuda && options.cudaCold) simulator.ResetCudaResources();
        const auto start = std::chrono::steady_clock::now();
        const acoustics::TraceStats stats = simulator.Run(sources, listener, echogram, settings, nullptr);
        if (cuda && options.cudaCold) simulator.ResetCudaResources();
        traceMs.push_back(ElapsedMs(start));
        const auto gpu = simulator.LastCudaTimings();
        if (cuda && gpu.kernelLaunches == 0) throw std::runtime_error("CUDA benchmark did not launch tracing");
        last.stats = stats;
        last.energy = EchogramEnergy(echogram);
        if (!accept(last))
            return false;
        if (cuda) {
            csv.WriteCuda(options, settings, scratch.GetTriangleCount(), i + 1, gpu, traceMs.back(), last);
            std::cout << "  CUDA block=" << settings.cudaBlockSize << " launches=" << gpu.kernelLaunches
                      << " traversal=" << (gpu.usedDirect ? "direct" : "bvh")
                      << " uploads=" << gpu.uploadedGeometry << '/' << gpu.uploadedMaterials
                      << " runAllocs=" << gpu.runAllocations << " bytes=" << gpu.h2dBytes << '/' << gpu.d2hBytes
                      << " prep=" << gpu.preparationMs << " H2D=" << gpu.h2dMs << " kernel=" << gpu.kernelMs
                      << " D2H=" << gpu.d2hMs << " result=" << gpu.conversionMs
                      << " direct=" << gpu.directSoundMs << " total=" << traceMs.back()
                      << " ms\n";
        }
    }
    std::cout << "TRACE_END\n";

    Row trace;
    trace.variant = variantLabel;
    trace.threads = simulator.LastActiveThreads();
    trace.rays = rays;
    trace.phase = "trace";
    trace.repeats = traceRepeats;
    trace.moments = Summarize(traceMs);
    trace.emitted = last.stats.emitted;
    trace.segments = last.stats.segments;
    trace.surfaceHits = last.stats.surfaceHits;
    trace.earHits = last.stats.earHits;
    trace.checksum = last.energy;
    if (trace.moments.mean > 0.0)
        trace.raysPerSec = static_cast<double>(last.stats.emitted) / (trace.moments.mean / 1000.0);
    PrintRow(trace);
    std::cout << "  threads " << simulator.LastActiveThreads()
              << "  emitted " << last.stats.emitted
              << "  segments " << last.stats.segments
              << "  surfaceHits " << last.stats.surfaceHits
              << "  earHits " << last.stats.earHits
              << "  headOcclusions " << last.stats.headOcclusions
              << "  escaped " << last.stats.escaped
              << "  russianRoulette " << last.stats.russianRouletteKills
              << "  checksum " << std::setprecision(17) << last.energy << "\n";
    csv.Write(trace, traceMs);
    collectedRows.push_back(trace);

    if (!options.audio)
        return true;

    acoustics::AudioEngine::SynthOptions synthOptions;
    synthOptions.peakNormalize = false;
    const acoustics::MonoAudio dry = MakeDrySignal();
    acoustics::StereoAudio impulse;
    const std::vector<double> rirMs = TimePhase(options.warmup, options.repeats, [&] {
        const acoustics::SynthResult synthesized =
            acoustics::AudioEngine::SynthesizeImpulseResponse(echogram, synthOptions);
        if (!synthesized.ok)
            throw std::runtime_error(synthesized.message);
        impulse = synthesized.audio;
    });
    const double impulseChecksum = AudioEnergy(impulse);
    Row rir;
    rir.variant = variantLabel;
    rir.threads = variant.openmp ? variant.threads : 1;
    rir.rays = rays;
    rir.phase = "rir";
    rir.repeats = options.repeats;
    rir.moments = Summarize(rirMs);
    rir.checksum = impulseChecksum;
    PrintRow(rir);
    csv.Write(rir, rirMs);
    collectedRows.push_back(rir);

    acoustics::StereoAudio wetAudio;
    const std::vector<double> convolveMs = TimePhase(options.warmup, options.repeats, [&] {
        const acoustics::ConvolveResult wet = acoustics::AudioEngine::Convolve(dry, impulse);
        if (!wet.ok)
            throw std::runtime_error(wet.message);
        wetAudio = wet.audio;
    });
    const double wetChecksum = AudioEnergy(wetAudio);
    Row convolve;
    convolve.variant = variantLabel;
    convolve.threads = variant.openmp ? variant.threads : 1;
    convolve.rays = rays;
    convolve.phase = "convolve";
    convolve.repeats = options.repeats;
    convolve.moments = Summarize(convolveMs);
    convolve.checksum = wetChecksum;
    PrintRow(convolve);
    csv.Write(convolve, convolveMs);
    collectedRows.push_back(convolve);
    return true;
}

void PrintOpenMpScaling(const std::vector<Row>& rows, const std::optional<std::filesystem::path>& summaryPath) {
    const Row* serial = nullptr;
    const Row* scalarOne = nullptr;
    const Row* avxOne = nullptr;
    std::vector<const Row*> traces;
    for (const Row& row : rows) {
        if (std::string(row.phase) != "trace")
            continue;
        traces.push_back(&row);
        if (std::string(row.variant) == "serial")
            serial = &row;
        if (std::string(row.variant) == "scalar-omp-1")
            scalarOne = &row;
        if (std::string(row.variant) == "avx2-omp-1")
            avxOne = &row;
    }

    std::ostringstream text;
    text << std::fixed;
    text << "OpenMP scaling (trace phase)\n";
    text << "variant,threads,mean_ms,median_ms,stddev_ms,rays_per_s,segments_per_s,"
            "speedup_vs_omp1,efficiency,speedup_vs_serial_or_native,"
            "emitted,segments,surface_hits,ear_hits,checksum\n";
    for (const Row* row : traces) {
        const bool avxFamily = std::string(row->variant).rfind("avx2", 0) == 0;
        const Row* ompBase = avxFamily ? avxOne : scalarOne;
        const Row* nativeBase = avxFamily ? nullptr : serial;
        if (avxFamily) {
            for (const Row* candidate : traces) {
                if (std::string(candidate->variant) == "avx2")
                    nativeBase = candidate;
            }
        } else if (std::string(row->variant).rfind("sse2", 0) == 0) {
            nativeBase = nullptr;
            for (const Row* candidate : traces) {
                if (std::string(candidate->variant) == "serial")
                    nativeBase = candidate;
            }
        }
        const double speedupOmp = (ompBase && ompBase->moments.mean > 0.0 && row->moments.mean > 0.0)
            ? ompBase->moments.mean / row->moments.mean
            : 0.0;
        const double speedupNative = (nativeBase && nativeBase->moments.mean > 0.0 && row->moments.mean > 0.0)
            ? nativeBase->moments.mean / row->moments.mean
            : 0.0;
        const double efficiency = (row->threads > 0) ? speedupOmp / static_cast<double>(row->threads) : 0.0;
        const double segmentsPerSec = row->moments.mean > 0.0
            ? static_cast<double>(row->segments) / (row->moments.mean / 1000.0)
            : 0.0;
        text << row->variant << ',' << row->threads << ','
             << std::setprecision(3) << row->moments.mean << ','
             << row->moments.median << ','
             << row->moments.stddev << ','
             << std::setprecision(1) << row->raysPerSec << ','
             << segmentsPerSec << ','
             << std::setprecision(3) << speedupOmp << ','
             << efficiency << ','
             << speedupNative << ','
             << row->emitted << ',' << row->segments << ',' << row->surfaceHits << ','
             << row->earHits << ',' << std::setprecision(17) << row->checksum << '\n';
    }
    std::cout << "\n" << text.str();
    if (!summaryPath)
        return;
    if (summaryPath->has_parent_path())
        std::filesystem::create_directories(summaryPath->parent_path());
    std::ofstream out(*summaryPath, std::ios::trunc);
    if (!out)
        throw std::runtime_error("Could not write summary: " + summaryPath->string());
    out << text.str();
}

void PrintSimdAndAmdahlSummary(const std::vector<Row>& rows) {
    struct PhaseTotals {
        double geometryMs = 0.0;
        double bvhBuildMs = 0.0;
        double traceMs = 0.0;
        double rirMs = 0.0;
        double convolveMs = 0.0;
        double raysPerSec = 0.0;
        double segsPerSec = 0.0;
    };

    std::map<uint32_t, std::map<std::string, PhaseTotals>> byRays;
    for (const Row& r : rows) {
        PhaseTotals& pt = byRays[r.rays][r.variant];
        const std::string p = r.phase;
        if (p == "geometry") pt.geometryMs = r.moments.mean;
        else if (p == "bvh_build") pt.bvhBuildMs = r.moments.mean;
        else if (p == "trace") {
            pt.traceMs = r.moments.mean;
            pt.raysPerSec = r.raysPerSec;
            if (r.moments.mean > 0.0 && r.segments > 0) {
                pt.segsPerSec = static_cast<double>(r.segments) / (r.moments.mean / 1000.0);
            }
        }
        else if (p == "rir") pt.rirMs = r.moments.mean;
        else if (p == "convolve") pt.convolveMs = r.moments.mean;
    }

    std::cout << "\n=== SIMD Speedup & Amdahl Breakdown ===\n";
    for (const auto& [rays, variants] : byRays) {
        double serialTraceMs = 0.0;
        if (const auto it = variants.find("serial"); it != variants.end()) {
            serialTraceMs = it->second.traceMs;
        }
        std::cout << "Rays=" << rays << "\n";
        for (const auto& [name, pt] : variants) {
            const double totalMs = pt.geometryMs + pt.bvhBuildMs + pt.traceMs + pt.rirMs + pt.convolveMs;
            const double speedup = (serialTraceMs > 0.0 && pt.traceMs > 0.0) ? (serialTraceMs / pt.traceMs) : 0.0;
            const auto pct = [&](double v) { return totalMs > 0.0 ? (100.0 * v / totalMs) : 0.0; };
            std::cout << std::fixed << std::setprecision(2)
                      << "  " << name
                      << "  trace=" << pt.traceMs << " ms"
                      << "  S_simd=" << speedup << "x"
                      << std::setprecision(1)
                      << "  rays/s=" << pt.raysPerSec
                      << "  segments/s=" << pt.segsPerSec
                      << std::setprecision(2)
                      << "  | shares: bvh=" << pct(pt.bvhBuildMs) << "%"
                      << " trace=" << pct(pt.traceMs) << "%"
                      << " rir=" << pct(pt.rirMs) << "%"
                      << " convolve=" << pct(pt.convolveMs) << "%\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    spdlog::set_level(spdlog::level::warn);

    Options options;
    std::string error;
    if (!ParseArgs(argc, argv, options, error)) {
        if (!error.empty()) {
            std::cerr << error << "\n";
            PrintUsage();
            return 2;
        }
        return 0;
    }

    try {
        const uint32_t materialId = UniformMaterial();
        std::cout << std::fixed << std::setprecision(3);
        std::cout << "AcousticsSerialBench\n";
        if (options.neon) {
            if (options.subdivisions != 0 || options.bisections != 0 || options.panels != 0)
                throw std::invalid_argument("Wall splits and panels apply only to the shoebox scene");
            std::cout << "Neon City " << *options.neon << ", Uniform02\n";
        } else {
            std::cout << "Shoebox " << kRoomDimensions.x << " x " << kRoomDimensions.y << " x " << kRoomDimensions.z
                      << " m, center (" << kRoomCenter.x << ", " << kRoomCenter.y << ", " << kRoomCenter.z
                      << "), Uniform02, subdivisions " << options.subdivisions << "\n";
        }
        const auto source = MakeSource(options);
        const auto listener = MakeListener(options);
        std::cout << "Source omni (" << source.position.x << ", " << source.position.y << ", " << source.position.z
                  << "), power 3\n"
                  << "Listener (" << listener.headCenter.x << ", " << listener.headCenter.y << ", "
                  << listener.headCenter.z << "), head shadow on\n"
                  << "Seed " << g_seed << ", max bounces " << (options.directOnly ? 0 : kMaxBounces) << ", duration "
                  << (options.neon ? 0.3f : kDurationSec) << " s, air 20 C / 50 %\n"
                  << "Repeats " << options.repeats << ", warmup " << options.warmup
                  << (options.profile ? ", profile" : "")
                  << (options.audio ? ", audio" : ", no audio") << "\n";

        CsvWriter csv(options.csv);
        const std::vector<uint32_t> rayCounts = options.suite
            ? std::vector<uint32_t>(kSuiteRays.begin(), kSuiteRays.end())
            : std::vector<uint32_t>{options.rays};

        std::vector<std::string> labelStorage;
        labelStorage.reserve(16);
        std::vector<VariantRun> variants;
        if (options.openmpMatrix) {
            auto addVariant = [&](acoustics::ExecutionBackend backend, std::string label, bool openmp, int threads) {
                labelStorage.push_back(std::move(label));
                variants.push_back({
                    backend,
                    nullptr,
                    openmp,
                    threads,
                    acoustics::WorkSchedule::Static
                });
            };
            addVariant(acoustics::ExecutionBackend::Serial, "serial", false, 1);
            addVariant(acoustics::ExecutionBackend::Sse2, "sse2", false, 1);
            if (acoustics::CpuSupportsAvx2AndFma())
                addVariant(acoustics::ExecutionBackend::Avx2, "avx2", false, 1);
            for (int threads : {1, 2, 4, 8, 16})
                addVariant(acoustics::ExecutionBackend::Serial, "scalar-omp-" + std::to_string(threads), true, threads);
            if (acoustics::CpuSupportsAvx2AndFma()) {
                for (int threads : {1, 2, 4, 8, 16})
                    addVariant(acoustics::ExecutionBackend::Avx2, "avx2-omp-" + std::to_string(threads), true, threads);
            }
            for (size_t i = 0; i < variants.size(); ++i)
                variants[i].label = labelStorage[i].c_str();
        } else if (options.variant == "all") {
            variants.push_back({acoustics::ExecutionBackend::Serial, "serial", options.openmp, options.threads, ParseSchedule(options.schedule)});
            variants.push_back({acoustics::ExecutionBackend::Sse2, "sse2", options.openmp, options.threads, ParseSchedule(options.schedule)});
            if (acoustics::CpuSupportsAvx2AndFma()) {
                variants.push_back({acoustics::ExecutionBackend::Avx2, "avx2", options.openmp, options.threads, ParseSchedule(options.schedule)});
            }
        } else if (options.variant == "sse2") {
            variants.push_back({acoustics::ExecutionBackend::Sse2, "sse2", options.openmp, options.threads, ParseSchedule(options.schedule)});
        } else if (options.variant == "avx2") {
            const auto resolved = acoustics::ResolveExecutionBackend(acoustics::ExecutionBackend::Avx2);
            variants.push_back({resolved, resolved == acoustics::ExecutionBackend::Avx2 ? "avx2" : "sse2", options.openmp, options.threads, ParseSchedule(options.schedule)});
        } else if (options.variant == "cuda") {
            variants.push_back({acoustics::ExecutionBackend::Cuda, "cuda"});
        } else if (options.variant == "auto") {
            const auto resolved = acoustics::ResolveExecutionBackend(acoustics::ExecutionBackend::Auto);
            const char* label = resolved == acoustics::ExecutionBackend::Avx2
                ? "avx2"
                : (resolved == acoustics::ExecutionBackend::Sse2 ? "sse2" : "serial");
            variants.push_back({resolved, label, options.openmp, options.threads, ParseSchedule(options.schedule)});
        } else {
            variants.push_back({acoustics::ExecutionBackend::Serial, "serial", options.openmp, options.threads, ParseSchedule(options.schedule)});
        }

        std::vector<Row> collectedRows;
        for (const auto& v : variants) {
            for (uint32_t rays : rayCounts) {
                if (!RunRayCount(options, rays, materialId, v, csv, collectedRows))
                    return 1;
            }
        }
        PrintSimdAndAmdahlSummary(collectedRows);
        if (options.openmpMatrix || options.summary)
            PrintOpenMpScaling(collectedRows, options.summary);
        std::cout << "\nConsume sink " << std::setprecision(17) << g_consume << "\n";
        return 0;
    } catch (const std::exception& failure) {
        std::cerr << failure.what() << "\n";
        return 1;
    }
}
