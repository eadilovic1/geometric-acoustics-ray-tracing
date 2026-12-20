#pragma once

#include <cstdint>
#include <type_traits>

namespace acoustics::cuda {

inline constexpr unsigned BandCount = 7;
inline constexpr unsigned TraversalStackCapacity = 64;
inline constexpr uint32_t InvalidIndex = UINT32_MAX;

struct Vec3 {
    float x, y, z;
};

struct Bands {
    float values[BandCount];
};

struct Ray {
    Vec3 origin;
    Vec3 direction;
};

struct Triangle {
    Vec3 v0, edge1, edge2;
};

struct Surface {
    Vec3 normal;
    uint32_t materialId;
};

struct alignas(16) Node {
    Vec3 min;
    uint32_t offset; // First triangle in a leaf, right child otherwise.
    Vec3 max;
    uint16_t primitiveCount;
    uint8_t axis;
    uint8_t padding;
};

struct GeometryView {
    const Node* nodes;
    const Triangle* triangles;
    const Surface* surfaces;
    uint32_t nodeCount;
    uint32_t triangleCount;
};

struct Material {
    Bands reflection;
    float scattering;
    Bands transmission, attenuation;
    float probability;
};

enum class Pattern : uint32_t { Omni, Cone, Parallel };
enum class TraversalStatus : uint32_t { Miss, Hit, StackOverflow };

struct Emitter {
    Vec3 position;
    Vec3 direction;
    Pattern pattern;
    float innerAngleDeg;
    float outerAngleDeg;
    float apertureRadius;
    Bands initialEnergy;
    float energyCutoff;
    uint32_t sourceIndex;
};

struct Listener {
    Vec3 ears[2];
    Vec3 headCenter;
    float earRadius;
    float headRadius;
    float depositDenominator;
    uint32_t headShadow;
    Bands headTransmission;
};

struct Parameters {
    uint32_t raysPerSource;
    uint32_t maxBounces;
    uint32_t randomSeed;
    uint32_t enableDirectSound;
    float speedOfSound;
    float maxDuration;
    float maxPathLength;
    float maxSegmentDistance;
    float rayOffset;
    float rouletteProbability;
    Bands airAbsorption;
    float sampleRate;
    uint32_t binCount;
    uint32_t transmission, externalDirect;
};

struct SceneView {
    GeometryView geometry;
    const Material* materials; // Includes the fallback slot at materialCount.
    uint32_t materialCount;
};

struct Stats {
    unsigned long long emitted, segments, surfaceHits, earHits, leftEarHits, rightEarHits;
    unsigned long long headOcclusions, escaped, russianRouletteKills, transmissions;
};

struct DebugSegment {
    Vec3 start, end;
    uint32_t sourceIndex, rayIndex, bounceCount, valid;
};

struct BinRange {
    uint32_t begin, end; // Half-open interval. begin >= end denotes an empty interval.
};

struct OutputView {
    float* energy; // [ear][band][bin]
    Stats* stats;
    DebugSegment* debugSegments;
    uint32_t debugCapacity;
    uint32_t* traversalError;
    BinRange* ranges;
};

struct UploadView {
    SceneView scene;
    const Emitter* emitters;
    uint32_t emitterCount;
    Listener listener;
    Parameters parameters;
    OutputView output;
};

static_assert(sizeof(Node) == 32 && alignof(Node) == 16);
static_assert(sizeof(Vec3) == 12 && sizeof(Surface) == 16);
static_assert(sizeof(Bands) == 28 && sizeof(Material) == 92);
static_assert(std::is_trivial_v<UploadView> && std::is_standard_layout_v<UploadView>);
static_assert(std::is_trivial_v<Node> && std::is_standard_layout_v<Node>);
static_assert(std::is_trivially_copyable_v<DebugSegment>);

} // namespace acoustics::cuda
