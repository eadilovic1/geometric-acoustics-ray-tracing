#include "ShoeboxAcousticsScene.h"

#include "acoustics/AcousticGeometry.h"
#include "acoustics/AcousticMaterial.h"
#include "assets/AssetImporter.h"
#include "core/Material.h"
#include "core/Mesh.h"
#include "core/Primitives.h"
#include "core/ShaderProgram.h"
#include "scene/LightBuilder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <utility>
#include <spdlog/spdlog.h>

namespace
{
    // Room A (West, x in [-10, 0]): furnished, larger, warm/absorptive
    constexpr glm::vec3 kRoomAMin{-10.0f, 0.0f, -4.5f};
    constexpr glm::vec3 kRoomAMax{  0.0f, 3.6f,  4.5f};

    // Partition wall between Room A and Room B (x in [0, 0.20]) with open doorway
    constexpr float kPartitionThickness = 0.20f;
    constexpr float kDoorHalfWidth = 1.1f;   // 2.2 m wide doorway (z in [-1.1, 1.1])
    constexpr float kDoorHeight = 2.4f;      // 2.4 m tall doorway (y in [0.0, 2.4])

    // Room B (East, x in [0.20, 6.20]): unfurnished, smaller, hard/reverberant
    constexpr glm::vec3 kRoomBMin{kPartitionThickness, 0.0f, -3.2f};
    constexpr glm::vec3 kRoomBMax{kPartitionThickness + 6.0f, 2.8f, 3.2f};

    constexpr glm::vec3 kListenerStart{-1.6f, 1.5f, 0.0f};

    // 4 sound sources (2 in Room A, 2 in Room B)
    constexpr char kSourceA1Name[] = "Room A - Doorway Omni";
    constexpr char kSourceA2Name[] = "Room A - Kitchen Corner";
    constexpr char kSourceB1Name[] = "Room B - Center Omni";
    constexpr char kSourceB2Name[] = "Room B - Corner Spot";

    constexpr glm::vec3 kSourceA1Pos{-2.6f, 1.6f, -0.4f};
    constexpr glm::vec3 kSourceA2Pos{-7.8f, 1.5f,  1.8f};
    constexpr glm::vec3 kSourceB1Pos{ 3.2f, 1.6f,  0.0f};
    constexpr glm::vec3 kSourceB2Pos{ 5.3f, 2.3f,  2.3f};

    constexpr glm::vec3 kSourceA1Color{1.00f, 0.76f, 0.25f};
    constexpr glm::vec3 kSourceA2Color{1.00f, 0.42f, 0.22f};
    constexpr glm::vec3 kSourceB1Color{0.25f, 0.82f, 1.00f};
    constexpr glm::vec3 kSourceB2Color{0.62f, 0.45f, 1.00f};

    enum SurfaceId : uint32_t
    {
        SurfRoomAFloor = 0,
        SurfRoomACeiling,
        SurfRoomAWalls,
        SurfRoomACurtain,
        SurfRoomAGlass,
        SurfRoomBFloor,
        SurfRoomBCeiling,
        SurfRoomBWalls,
        SurfPartitionConcrete,
        SurfCount
    };

    struct SurfaceSpec
    {
        const char* label;
        const char* acousticMaterial;
        glm::vec3 color;
        float roughness;
    };

    constexpr std::array<SurfaceSpec, SurfCount> kSurfaceSpecs{{
        {"Room A Floor (Carpet)",       "Carpet",       {0.36f, 0.29f, 0.23f}, 0.95f},
        {"Room A Ceiling (Plaster)",    "Plasterboard", {0.84f, 0.82f, 0.78f}, 0.88f},
        {"Room A Walls (WoodPanels)",   "WoodPanels",   {0.46f, 0.32f, 0.20f}, 0.78f},
        {"Room A Curtain (Heavy)",      "CurtainHeavy", {0.48f, 0.16f, 0.18f}, 0.95f},
        {"Room A Window (Glass)",       "Glass",        {0.30f, 0.46f, 0.54f}, 0.18f},
        {"Room B Floor (CeramicTile)",  "CeramicTile",  {0.56f, 0.58f, 0.61f}, 0.35f},
        {"Room B Ceiling (Concrete)",   "Concrete",     {0.68f, 0.69f, 0.70f}, 0.90f},
        {"Room B Walls (Brickwork)",    "Brickwork",    {0.54f, 0.34f, 0.28f}, 0.92f},
        {"Doorway / Partition Concrete","Concrete",     {0.60f, 0.61f, 0.62f}, 0.88f},
    }};

    void AppendQuad(
        std::vector<std::vector<AcousticTriangle>>& buckets,
        uint32_t surfaceId,
        const glm::vec3& p0,
        const glm::vec3& p1,
        const glm::vec3& p2,
        const glm::vec3& p3,
        const glm::vec3& expectedNormal
    )
    {
        const glm::vec3 n = glm::cross(p1 - p0, p2 - p0);
        if (glm::dot(n, expectedNormal) >= 0.0f)
        {
            buckets[surfaceId].emplace_back(p0, p1, p2, surfaceId);
            buckets[surfaceId].emplace_back(p0, p2, p3, surfaceId);
        }
        else
        {
            buckets[surfaceId].emplace_back(p0, p2, p1, surfaceId);
            buckets[surfaceId].emplace_back(p0, p3, p2, surfaceId);
        }
    }

    void AppendSolidBox(
        std::vector<std::vector<AcousticTriangle>>& buckets,
        const glm::vec3& bmin,
        const glm::vec3& bmax,
        uint32_t negXMat,
        uint32_t posXMat,
        uint32_t negYMat,
        uint32_t posYMat,
        uint32_t negZMat,
        uint32_t posZMat
    )
    {
        // -X face
        AppendQuad(buckets, negXMat,
                   {bmin.x, bmin.y, bmin.z}, {bmin.x, bmin.y, bmax.z},
                   {bmin.x, bmax.y, bmax.z}, {bmin.x, bmax.y, bmin.z},
                   {-1.0f, 0.0f, 0.0f});
        // +X face
        AppendQuad(buckets, posXMat,
                   {bmax.x, bmin.y, bmax.z}, {bmax.x, bmin.y, bmin.z},
                   {bmax.x, bmax.y, bmin.z}, {bmax.x, bmax.y, bmax.z},
                   {1.0f, 0.0f, 0.0f});
        // -Y face
        AppendQuad(buckets, negYMat,
                   {bmin.x, bmin.y, bmin.z}, {bmax.x, bmin.y, bmin.z},
                   {bmax.x, bmin.y, bmax.z}, {bmin.x, bmin.y, bmax.z},
                   {0.0f, -1.0f, 0.0f});
        // +Y face
        AppendQuad(buckets, posYMat,
                   {bmin.x, bmax.y, bmax.z}, {bmax.x, bmax.y, bmax.z},
                   {bmax.x, bmax.y, bmin.z}, {bmin.x, bmax.y, bmin.z},
                   {0.0f, 1.0f, 0.0f});
        // -Z face
        AppendQuad(buckets, negZMat,
                   {bmax.x, bmin.y, bmin.z}, {bmin.x, bmin.y, bmin.z},
                   {bmin.x, bmax.y, bmin.z}, {bmax.x, bmax.y, bmin.z},
                   {0.0f, 0.0f, -1.0f});
        // +Z face
        AppendQuad(buckets, posZMat,
                   {bmin.x, bmin.y, bmax.z}, {bmax.x, bmin.y, bmax.z},
                   {bmax.x, bmax.y, bmax.z}, {bmin.x, bmax.y, bmax.z},
                   {0.0f, 0.0f, 1.0f});
    }

    MeshData CompileBucketsToMeshData(
        const char* meshName,
        const std::vector<std::vector<AcousticTriangle>>& buckets,
        const std::vector<const char*>& submeshNames
    )
    {
        MeshData data;
        data.name = meshName;
        for (uint32_t surface = 0; surface < buckets.size(); ++surface)
        {
            if (buckets[surface].empty())
                continue;

            SubMesh part;
            part.name = submeshNames[surface];
            part.materialIndex = surface;
            part.indexByteOffset = static_cast<uint32_t>(data.indices.size() * sizeof(uint32_t));

            for (const auto& triangle : buckets[surface])
            {
                const glm::vec3 tangent = std::abs(triangle.normal.x) > 0.5f
                    ? glm::vec3(0.0f, 0.0f, 1.0f)
                    : glm::vec3(1.0f, 0.0f, 0.0f);
                const glm::vec3 bitangent = glm::cross(triangle.normal, tangent);
                for (const auto& position : {triangle.v0, triangle.v1, triangle.v2})
                {
                    data.indices.push_back(static_cast<uint32_t>(data.vertices.size()));
                    data.vertices.push_back({
                        position,
                        triangle.normal,
                        {glm::dot(position, tangent), glm::dot(position, bitangent)},
                        glm::vec4(tangent, 1.0f),
                    });
                    ++part.indexCount;
                }
            }
            data.submeshes.push_back(part);
        }
        return data;
    }

    MeshData BuildCoupledRoomsMesh(float scale, AcousticSceneGeometry* cpu = nullptr)
    {
        std::vector<std::vector<AcousticTriangle>> buckets(SurfCount);
        const glm::vec3 roomAMin = kRoomAMin * scale;
        const glm::vec3 roomAMax = kRoomAMax * scale;
        const float partitionThickness = kPartitionThickness * scale;
        const float doorHalfWidth = kDoorHalfWidth * scale;
        const float doorHeight = kDoorHeight * scale;
        const glm::vec3 roomBMin = kRoomBMin * scale;
        const glm::vec3 roomBMax = kRoomBMax * scale;

        // --- Room A (x in [-10, 0], y in [0, 3.6], z in [-4.5, 4.5]) * scale ---
        // Floor (+Y normal) & Ceiling (-Y normal)
        AppendQuad(buckets, SurfRoomAFloor,
                   {roomAMin.x, roomAMin.y, roomAMax.z}, {roomAMax.x, roomAMin.y, roomAMax.z},
                   {roomAMax.x, roomAMin.y, roomAMin.z}, {roomAMin.x, roomAMin.y, roomAMin.z},
                   {0.0f, 1.0f, 0.0f});
        AppendQuad(buckets, SurfRoomACeiling,
                   {roomAMin.x, roomAMax.y, roomAMin.z}, {roomAMax.x, roomAMax.y, roomAMin.z},
                   {roomAMax.x, roomAMax.y, roomAMax.z}, {roomAMin.x, roomAMax.y, roomAMax.z},
                   {0.0f, -1.0f, 0.0f});

        // West wall (x = -10 * scale, +X normal)
        AppendQuad(buckets, SurfRoomAWalls,
                   {roomAMin.x, roomAMin.y, roomAMin.z}, {roomAMin.x, roomAMin.y, roomAMax.z},
                   {roomAMin.x, roomAMax.y, roomAMax.z}, {roomAMin.x, roomAMax.y, roomAMin.z},
                   {1.0f, 0.0f, 0.0f});

        // North wall (z = -4.5 * scale, +Z normal) & South wall (z = +4.5 * scale, -Z normal)
        AppendQuad(buckets, SurfRoomAWalls,
                   {roomAMax.x, roomAMin.y, roomAMin.z}, {roomAMin.x, roomAMin.y, roomAMin.z},
                   {roomAMin.x, roomAMax.y, roomAMin.z}, {roomAMax.x, roomAMax.y, roomAMin.z},
                   {0.0f, 0.0f, 1.0f});
        AppendQuad(buckets, SurfRoomAWalls,
                   {roomAMin.x, roomAMin.y, roomAMax.z}, {roomAMax.x, roomAMin.y, roomAMax.z},
                   {roomAMax.x, roomAMax.y, roomAMax.z}, {roomAMin.x, roomAMax.y, roomAMax.z},
                   {0.0f, 0.0f, -1.0f});

        // Acoustic curtain panel along North wall of Room A (slightly inset so it faces into Room A)
        AppendQuad(buckets, SurfRoomACurtain,
                   {-2.5f * scale, 0.15f * scale, roomAMin.z + 0.03f * scale}, {-7.5f * scale, 0.15f * scale, roomAMin.z + 0.03f * scale},
                   {-7.5f * scale, 3.25f * scale, roomAMin.z + 0.03f * scale}, {-2.5f * scale, 3.25f * scale, roomAMin.z + 0.03f * scale},
                   {0.0f, 0.0f, 1.0f});

        // Glass window panel along South wall of Room A
        AppendQuad(buckets, SurfRoomAGlass,
                   {-7.5f * scale, 0.90f * scale, roomAMax.z - 0.03f * scale}, {-2.5f * scale, 0.90f * scale, roomAMax.z - 0.03f * scale},
                   {-2.5f * scale, 2.80f * scale, roomAMax.z - 0.03f * scale}, {-7.5f * scale, 2.80f * scale, roomAMax.z - 0.03f * scale},
                   {0.0f, 0.0f, -1.0f});

        // --- Partition Wall at x in [0.0, 0.20 * scale] with Doorway ---
        // South jamb
        AppendSolidBox(buckets,
                       {0.0f, 0.0f, roomAMin.z},
                       {partitionThickness, roomAMax.y, -doorHalfWidth},
                       SurfRoomAWalls, SurfPartitionConcrete,
                       SurfPartitionConcrete, SurfPartitionConcrete,
                       SurfPartitionConcrete, SurfPartitionConcrete);
        // North jamb
        AppendSolidBox(buckets,
                       {0.0f, 0.0f, doorHalfWidth},
                       {partitionThickness, roomAMax.y, roomAMax.z},
                       SurfRoomAWalls, SurfPartitionConcrete,
                       SurfPartitionConcrete, SurfPartitionConcrete,
                       SurfPartitionConcrete, SurfPartitionConcrete);
        // Lintel / Header above doorway
        AppendSolidBox(buckets,
                       {0.0f, doorHeight, -doorHalfWidth},
                       {partitionThickness, roomAMax.y, doorHalfWidth},
                       SurfRoomAWalls, SurfPartitionConcrete,
                       SurfPartitionConcrete, SurfPartitionConcrete,
                       SurfPartitionConcrete, SurfPartitionConcrete);
        // Doorway floor threshold
        AppendQuad(buckets, SurfPartitionConcrete,
                   {0.0f, 0.0f, doorHalfWidth}, {partitionThickness, 0.0f, doorHalfWidth},
                   {partitionThickness, 0.0f, -doorHalfWidth}, {0.0f, 0.0f, -doorHalfWidth},
                   {0.0f, 1.0f, 0.0f});

        // --- Room B ---
        // Floor & Ceiling
        AppendQuad(buckets, SurfRoomBFloor,
                   {roomBMin.x, roomBMin.y, roomBMax.z}, {roomBMax.x, roomBMin.y, roomBMax.z},
                   {roomBMax.x, roomBMin.y, roomBMin.z}, {roomBMin.x, roomBMin.y, roomBMin.z},
                   {0.0f, 1.0f, 0.0f});
        AppendQuad(buckets, SurfRoomBCeiling,
                   {roomBMin.x, roomBMax.y, roomBMin.z}, {roomBMax.x, roomBMax.y, roomBMin.z},
                   {roomBMax.x, roomBMax.y, roomBMax.z}, {roomBMin.x, roomBMax.y, roomBMax.z},
                   {0.0f, -1.0f, 0.0f});
        // East wall
        AppendQuad(buckets, SurfRoomBWalls,
                   {roomBMax.x, roomBMin.y, roomBMax.z}, {roomBMax.x, roomBMin.y, roomBMin.z},
                   {roomBMax.x, roomBMax.y, roomBMin.z}, {roomBMax.x, roomBMax.y, roomBMax.z},
                   {-1.0f, 0.0f, 0.0f});
        // North wall & South wall
        AppendQuad(buckets, SurfRoomBWalls,
                   {roomBMax.x, roomBMin.y, roomBMin.z}, {roomBMin.x, roomBMin.y, roomBMin.z},
                   {roomBMin.x, roomBMax.y, roomBMin.z}, {roomBMax.x, roomBMax.y, roomBMin.z},
                   {0.0f, 0.0f, 1.0f});
        AppendQuad(buckets, SurfRoomBWalls,
                   {roomBMin.x, roomBMin.y, roomBMax.z}, {roomBMax.x, roomBMin.y, roomBMax.z},
                   {roomBMax.x, roomBMax.y, roomBMax.z}, {roomBMin.x, roomBMax.y, roomBMax.z},
                   {0.0f, 0.0f, -1.0f});

        if (cpu) {
            const auto& library = AcousticMaterialLibrary::Instance();
            for (unsigned i = 0; i < SurfCount; ++i)
                for (const auto& t : buckets[i])
                    cpu->AddTriangle(t.v0, t.v1, t.v2, library.GetMaterialId(kSurfaceSpecs[i].acousticMaterial));
        }
        std::vector<const char*> names(SurfCount);
        for (uint32_t i = 0; i < SurfCount; ++i)
            names[i] = kSurfaceSpecs[i].label;

        return CompileBucketsToMeshData("Coupled Acoustic Rooms", buckets, names);
    }

    MeshData BuildSofaMesh(float scale = 1.0f, AcousticSceneGeometry* cpu = nullptr)
    {
        // A simple upholstered lounge sofa in Room A (2.2 m x 0.85 m x 0.95 m) * scale
        std::vector<std::vector<AcousticTriangle>> buckets(1);
        // Seat base
        AppendSolidBox(buckets, glm::vec3{-1.1f, 0.0f, -0.45f} * scale, glm::vec3{1.1f, 0.42f, 0.45f} * scale, 0, 0, 0, 0, 0, 0);
        // Backrest
        AppendSolidBox(buckets, glm::vec3{-1.1f, 0.42f, -0.45f} * scale, glm::vec3{1.1f, 0.88f, -0.25f} * scale, 0, 0, 0, 0, 0, 0);
        // Left & right armrests
        AppendSolidBox(buckets, glm::vec3{-1.1f, 0.42f, -0.25f} * scale, glm::vec3{-0.90f, 0.64f, 0.45f} * scale, 0, 0, 0, 0, 0, 0);
        AppendSolidBox(buckets, glm::vec3{ 0.90f, 0.42f, -0.25f} * scale, glm::vec3{ 1.10f, 0.64f, 0.45f} * scale, 0, 0, 0, 0, 0, 0);
        if (cpu) {
            const glm::vec3 offset{-4.6f * scale, 0.0f, -2.7f * scale};
            for (const auto& t : buckets[0])
                cpu->AddTriangle(t.v0+offset, t.v1+offset, t.v2+offset,
                                 AcousticMaterialLibrary::Instance().GetMaterialId("Carpet"));
        }
        return CompileBucketsToMeshData("Lounge Sofa", buckets, {"Lounge Sofa (Carpet)"});
    }
}

AcousticSceneGeometry ShoeboxAcousticsScene::HeadlessGeometry(float roomScale) {
    AcousticSceneGeometry cpu;
    BuildCoupledRoomsMesh(roomScale, &cpu);
    BuildSofaMesh(roomScale, &cpu);
    cpu.Finalize();
    return cpu;
}

ShoeboxAcousticsScene::ShoeboxAcousticsScene(float roomScale, std::string sceneName)
    : m_roomScale(roomScale > 0.0f ? roomScale : 1.0f),
      m_customSceneName(std::move(sceneName))
{
    auto scaleXZ = [s = m_roomScale](glm::vec3 p) {
        return glm::vec3{p.x * s, p.y, p.z * s};
    };
    auto addSource = [this](const char* name, glm::vec3 position, glm::vec3 color,
                            float power, const char* file) {
        acoustics::SoundSource source;
        source.name = name;
        source.position = position;
        source.color = color;
        source.intensity = power;
        source.dryWavPath = std::string("assets/audio/") + file;
        return GetSoundSources().Add(std::move(source));
    };
    addSource(kSourceA1Name, scaleXZ(kSourceA1Pos), kSourceA1Color, 4.0f, "ljubi_se_istok_i_zapad.wav");
    addSource(kSourceA2Name, scaleXZ(kSourceA2Pos), kSourceA2Color, 3.5f, "mjerkam_te.wav");
    addSource(kSourceB1Name, scaleXZ(kSourceB1Pos), kSourceB1Color, 4.0f, "romanija.wav");
    const auto spotId = addSource(kSourceB2Name, scaleXZ(kSourceB2Pos), kSourceB2Color, 6.0f, "zastave.wav");
    auto& spot = GetSoundSources().At(spotId);
    spot.pattern = acoustics::Source::Pattern::Cone;
    spot.direction = glm::normalize(scaleXZ({-0.5f, 1.3f, 0.0f}) - spot.position);
}

bool ShoeboxAcousticsScene::Setup()
{
    if (m_roomMesh)
        return true;

    auto roomShader = AssetImporter::LoadShader("assets/shaders/mesh.vert", "assets/shaders/mesh.frag");
    if (!roomShader || !roomShader->IsValid())
    {
        spdlog::error("[ShoeboxAcousticsScene] Room shader failed to load");
        return false;
    }

    SetSceneName(m_customSceneName);
    SetSkyboxVisible(false);
    SetAmbientLight({0.58f, 0.60f, 0.64f}, 0.75f);
    SetFirstPersonEyeHeight(kListenerStart.y);
    m_cameraOrbitRadius = 2.5f * m_roomScale;

    AddRoomArchitecture(Material::CreateDefaultMaterial(roomShader));
    AddFurnishings(roomShader);

    SetValidationPreset(ValidationPreset::FrontNear);
    return true;
}

void ShoeboxAcousticsScene::AddRoomArchitecture(const std::shared_ptr<Material>& baseMaterial)
{
    const auto& acLib = AcousticMaterialLibrary::Instance();
    m_roomMesh = std::make_shared<Mesh>(BuildCoupledRoomsMesh(m_roomScale));

    for (uint32_t si = 0; si < m_roomMesh->SubMeshCount(); ++si)
    {
        const SubMesh& sm = m_roomMesh->GetSubMesh(si);
        const uint32_t surfId = sm.materialIndex;
        const auto& spec = kSurfaceSpecs[surfId];

        auto matInst = std::make_shared<MaterialInstance>(baseMaterial);
        matInst->SetName(spec.label);
        matInst->SetVec3("u_AlbedoColor", spec.color);
        matInst->SetFloat("u_RoughnessValue", spec.roughness);
        m_materialInstances.push_back(matInst);

        RenderItem item;
        item.meshMulti = m_roomMesh.get();
        item.subMeshIndex = si;
        item.material = matInst.get();
        item.acousticMaterialId = acLib.GetMaterialId(spec.acousticMaterial);
        AddObject(item);
    }
}

void ShoeboxAcousticsScene::AddFurnishings(const std::shared_ptr<ShaderProgram>& roomShader)
{
    const auto& acLib = AcousticMaterialLibrary::Instance();
    const uint32_t woodMatId = acLib.GetMaterialId("WoodPanels");
    const uint32_t carpetMatId = acLib.GetMaterialId("Carpet");
    const uint32_t foliageMatId = acLib.GetMaterialId("CurtainHeavy");

    // 1. Upholstered Lounge Sofa (procedural Mesh, Carpet acoustic material) in Room A
    m_sofaMesh = std::make_shared<Mesh>(BuildSofaMesh(m_roomScale));
    {
        auto sofaBase = Material::CreateDefaultMaterial(roomShader);
        auto sofaInst = std::make_shared<MaterialInstance>(sofaBase);
        sofaInst->SetName("Room A Lounge Sofa");
        sofaInst->SetVec3("u_AlbedoColor", {0.28f, 0.34f, 0.30f});
        sofaInst->SetFloat("u_RoughnessValue", 0.92f);
        m_materials.push_back(sofaBase);
        m_materialInstances.push_back(sofaInst);

        RenderItem sofaItem;
        sofaItem.meshMulti = m_sofaMesh.get();
        sofaItem.subMeshIndex = 0;
        sofaItem.material = sofaInst.get();
        sofaItem.acousticMaterialId = carpetMatId;
        sofaItem.transform.SetTranslation({-4.6f * m_roomScale, 0.0f, -2.7f * m_roomScale});
        AddObject(sofaItem);
    }

    // Helper to place a ModelData so its bottom rests cleanly on y = 0 with a desired scale,
    // supporting per-material-index acoustic material overrides.
    auto placeLoadedModel = [&](const ModelData& model,
                                const std::vector<std::shared_ptr<Material>>& mats,
                                const std::vector<uint32_t>& perMatAcousticIds,
                                const glm::vec3& targetXZ,
                                float targetMaxExtent,
                                float yawDegrees,
                                uint32_t defaultAcousticMatId)
    {
        if (!model.IsValid() || !model.mesh)
            return;

        const AABB bounds = model.mesh->GetLocalBounds();
        const glm::vec3 size = bounds.max - bounds.min;
        const float maxDim = std::max({size.x, size.y, size.z, 0.001f});
        const float scale = targetMaxExtent / maxDim;
        const glm::vec3 centerXZ = {(bounds.min.x + bounds.max.x) * 0.5f, 0.0f, (bounds.min.z + bounds.max.z) * 0.5f};

        for (uint32_t si = 0; si < model.mesh->SubMeshCount(); ++si)
        {
            const SubMesh& sm = model.mesh->GetSubMesh(si);
            const std::shared_ptr<Material>& mat = (sm.materialIndex < mats.size()) ? mats[sm.materialIndex] : mats.front();
            const uint32_t acMatId = (sm.materialIndex < perMatAcousticIds.size())
                ? perMatAcousticIds[sm.materialIndex]
                : defaultAcousticMatId;
            auto inst = std::make_shared<MaterialInstance>(mat);
            m_materialInstances.push_back(inst);

            RenderItem item;
            item.meshMulti = model.mesh.get();
            item.subMeshIndex = si;
            item.material = inst.get();
            item.acousticMaterialId = acMatId;
            item.transform.SetScale({scale, scale, scale});
            item.transform.SetRotationEulerDegrees({0.0f, yawDegrees, 0.0f});
            item.transform.SetTranslation({
                targetXZ.x - centerXZ.x * scale,
                -bounds.min.y * scale,
                targetXZ.z - centerXZ.z * scale
            });
            AddObject(item);
        }
    };

    // 2. Wooden Kitchen (all 29 PBR materials from NormalMapScene + per-part acoustic materials)
    m_kitchenModel = AssetImporter::LoadModel("assets/models/gltf/wooden_kitchen/scene.gltf");
    if (m_kitchenModel.IsValid())
    {
        struct KitchenMatSpec
        {
            const char* baseColor;
            const char* normal;
            const char* mr;
            const char* emissive;
            const char* acousticMat;
        };

        const std::string texDir = "assets/models/gltf/wooden_kitchen/textures/";
        constexpr std::array<KitchenMatSpec, 29> kKitchenSpecs{{
            {"None.007_baseColor.png",         "None.007_normal.png",         "None.007_metallicRoughness.png",         "", "WoodPanels"},
            {"None_baseColor.png",             "None_normal.png",             "None_metallicRoughness.png",             "", "WoodPanels"},
            {"None.002_baseColor.png",         "None.002_normal.png",         "None.002_metallicRoughness.png",         "", "WoodPanels"},
            {"None.003_baseColor.png",         "None.003_normal.png",         "None.003_metallicRoughness.png",         "", "WoodPanels"},
            {"None.002_baseColor.png",         "None.002_normal.png",         "None.002_metallicRoughness.png",         "", "WoodPanels"},
            {"cupboardup_baseColor.png",       "cupboardup_normal.png",       "cupboardup_metallicRoughness.png",       "", "WoodPanels"},
            {"cupboardups_baseColor.png",      "cupboardups_normal.png",      "cupboardups_metallicRoughness.png",      "", "WoodPanels"},
            {"cupboardupssss_baseColor.png",   "cupboardups_normal.png",      "cupboardupssss_metallicRoughness.png",   "", "WoodPanels"},
            {"cupboardupsbok_baseColor.png",   "cupboardupsbok_normal.png",   "cupboardupsbok_metallicRoughness.png",   "", "WoodPanels"},
            {"cupboardupsbokss_baseColor.png", "cupboardupsbok_normal.png",   "cupboardupsbokss_metallicRoughness.png", "", "WoodPanels"},
            {"fridge_baseColor.png",           "fridge_normal.png",           "fridge_metallicRoughness.png",           "", "CeramicTile"},
            {"None.001_baseColor.png",         "None.001_normal.png",         "None.001_metallicRoughness.png",         "", "WoodPanels"},
            {"material_baseColor.png",         "material_normal.png",         "material_metallicRoughness.png",         "", "WoodPanels"},
            {"krujka.001_baseColor.png",       "krujka.001_normal.png",       "krujka.001_metallicRoughness.png",       "", "CeramicTile"},
            {"krujka_baseColor.png",           "krujka.001_normal.png",       "krujka.001_metallicRoughness.png",       "", "CeramicTile"},
            {"Zavarka.001_baseColor.png",      "Zavarka.001_normal.png",      "Zavarka.001_metallicRoughness.png",      "", "CeramicTile"},
            {"Zavarka.002_baseColor.png",      "Zavarka.001_normal.png",      "Zavarka.001_metallicRoughness.png",      "", "CeramicTile"},
            {"Zavarka.002_baseColor.png",      "Zavarka.001_normal.png",      "Zavarka_metallicRoughness.png",          "", "CeramicTile"},
            {"material_18_baseColor.png",      "material_18_normal.png",      "material_18_metallicRoughness.png",      "", "WoodPanels"},
            {"material_19_baseColor.png",      "material_19_normal.png",      "material_19_metallicRoughness.png",      "material_19_emissive.png", "CeramicTile"},
            {"",                               "",                            "",                                       "", "WoodPanels"},
            {"board_baseColor.png",            "board_normal.png",            "board_metallicRoughness.png",            "", "WoodPanels"},
            {"plate_baseColor.png",            "plate_normal.png",            "plate_metallicRoughness.png",            "", "CeramicTile"},
            {"plita_baseColor.png",            "plita_normal.png",            "plita_metallicRoughness.png",            "", "Glass"},
            {"material_24_baseColor.png",      "material_24_normal.png",      "material_24_metallicRoughness.png",      "", "WoodPanels"},
            {"None.006_baseColor.png",         "None.006_normal.png",         "None.006_metallicRoughness.png",         "", "WoodPanels"},
            {"Vitewka_baseColor.png",          "Vitewka_normal.png",          "Vitewka_metallicRoughness.png",          "", "CeramicTile"},
            {"Window_baseColor.png",           "Window_normal.png",           "Window_metallicRoughness.png",           "", "WoodPanels"},
            {"",                               "",                            "",                                       "", "Glass"},
        }};

        std::vector<std::shared_ptr<Material>> kitchenMats;
        std::vector<uint32_t> kitchenAcousticIds;
        kitchenMats.reserve(kKitchenSpecs.size());
        kitchenAcousticIds.reserve(kKitchenSpecs.size());

        for (const auto& spec : kKitchenSpecs)
        {
            auto mat = std::make_shared<Material>(roomShader);
            if (spec.baseColor[0] != '\0')
            {
                if (auto t = AssetImporter::LoadTexture(texDir + spec.baseColor, TextureColorSpace::sRGB))
                    mat->SetTexture(TextureSlot::Albedo, t);
            }
            if (spec.normal[0] != '\0')
            {
                if (auto t = AssetImporter::LoadTexture(texDir + spec.normal, TextureColorSpace::Linear))
                    mat->SetTexture(TextureSlot::Normal, t);
            }
            if (spec.mr[0] != '\0')
            {
                if (auto t = AssetImporter::LoadTexture(texDir + spec.mr, TextureColorSpace::Linear))
                {
                    mat->SetTexture(TextureSlot::Roughness, t);
                    mat->SetTexture(TextureSlot::Metallic, t);
                }
            }
            if (spec.emissive[0] != '\0')
            {
                if (auto t = AssetImporter::LoadTexture(texDir + spec.emissive, TextureColorSpace::sRGB))
                    mat->SetTexture(TextureSlot::Emissive, t);
            }
            mat->SetVec4("u_TintColor", {1.0f, 1.0f, 1.0f, 1.0f});
            m_materials.push_back(mat);
            kitchenMats.push_back(std::move(mat));
            kitchenAcousticIds.push_back(acLib.GetMaterialId(spec.acousticMat));
        }

        placeLoadedModel(m_kitchenModel, kitchenMats, kitchenAcousticIds,
                         {-8.2f * m_roomScale, 0.0f, -2.0f * m_roomScale}, 3.6f * m_roomScale, 0.0f, woodMatId);
    }

    // 3. Wooden Bench / Dining Table in Room A South-Center
    m_benchModel = AssetImporter::LoadModel("assets/models/gltf/bench/scene.gltf");
    if (m_benchModel.IsValid())
    {
        auto benchMat = std::make_shared<Material>(roomShader);
        if (auto bc = AssetImporter::LoadTexture("assets/models/gltf/bench/MesaBanco.Comedor_baseColor.png",
                                                 TextureColorSpace::sRGB))
            benchMat->SetTexture(TextureSlot::Albedo, bc);
        if (auto nrm = AssetImporter::LoadTexture("assets/models/gltf/bench/MesaBanco.Comedor_normal.png",
                                                  TextureColorSpace::Linear))
            benchMat->SetTexture(TextureSlot::Normal, nrm);
        if (auto mr = AssetImporter::LoadTexture("assets/models/gltf/bench/MesaBanco.Comedor_metallicRoughness.png",
                                                 TextureColorSpace::Linear))
        {
            benchMat->SetTexture(TextureSlot::Roughness, mr);
            benchMat->SetTexture(TextureSlot::Metallic, mr);
        }
        benchMat->SetVec4("u_TintColor", {1.0f, 1.0f, 1.0f, 1.0f});
        m_materials.push_back(benchMat);

        placeLoadedModel(m_benchModel, {benchMat}, {}, {-5.2f * m_roomScale, 0.0f, 2.3f * m_roomScale}, 2.4f * m_roomScale, 0.0f, woodMatId);
    }

    // 4. Indoor Plant (from IblValidationScene assets) near Room A doorway
    m_plantModel = AssetImporter::LoadModel("assets/models/fbx/plant/indoor plant_02_fbx/indoor plant_02_+2.fbx");
    if (m_plantModel.IsValid())
    {
        auto plantMat = std::make_shared<Material>(roomShader);
        if (auto col = AssetImporter::LoadTexture("assets/models/fbx/plant/textures/indoor plant_2_COL.jpg",
                                                  TextureColorSpace::sRGB))
            plantMat->SetTexture(TextureSlot::Albedo, col);
        if (auto nor = AssetImporter::LoadTexture("assets/models/fbx/plant/textures/indoor plant_2_NOR.jpg",
                                                  TextureColorSpace::Linear))
            plantMat->SetTexture(TextureSlot::Normal, nor);
        plantMat->SetVec4("u_TintColor", {1.0f, 1.0f, 1.0f, 1.0f});
        plantMat->SetFloat("u_RoughnessValue", 0.65f);
        m_materials.push_back(plantMat);

        placeLoadedModel(m_plantModel, {plantMat}, {}, {-1.5f * m_roomScale, 0.0f, 3.0f * m_roomScale}, 1.5f * m_roomScale, 0.0f, foliageMatId);
    }
}

float ShoeboxAcousticsScene::GetEnclosedAcousticVolume() const
{
    const glm::vec3 roomASize = kRoomAMax - kRoomAMin;
    const glm::vec3 roomBSize = kRoomBMax - kRoomBMin;
    const float doorwayVolume = kPartitionThickness * (2.0f * kDoorHalfWidth) * kDoorHeight;
    const float s3 = m_roomScale * m_roomScale * m_roomScale;
    return ((roomASize.x * roomASize.y * roomASize.z)
          + (roomBSize.x * roomBSize.y * roomBSize.z)
          + doorwayVolume) * s3;
}

void ShoeboxAcousticsScene::OnUpdate(float deltaTime, IInputProvider& input)
{
    glm::vec3 moveDirXZ{0.0f};
    UpdateStandardCameraAndPlayer(deltaTime, input, m_playerPosition, moveDirXZ);
}

void ShoeboxAcousticsScene::SetValidationPreset(ValidationPreset preset)
{
    auto scaleXZ = [s = m_roomScale](glm::vec3 p) {
        return glm::vec3{p.x * s, p.y, p.z * s};
    };

    glm::vec3 listenerPos = scaleXZ(kListenerStart);
    float yaw = 0.0f; // Looking +X through the doorway into Room B
    switch (preset)
    {
        case ValidationPreset::FrontNear: break;
        case ValidationPreset::FrontFar:  listenerPos = scaleXZ({-5.5f, 1.5f, 0.0f}); yaw = 0.0f; break;
        case ValidationPreset::Right:     listenerPos = scaleXZ({ 2.5f, 1.5f, 0.0f}); yaw = 180.0f; break;
        case ValidationPreset::Left:      listenerPos = scaleXZ({-2.0f, 1.5f, 2.2f}); yaw = -45.0f; break;
    }

    Camera camera;
    camera.SetPosition(listenerPos);
    camera.SetOrientation(yaw, 0.0f);
    SetCamera(camera);
    m_playerPosition = {listenerPos.x, 0.0f, listenerPos.z};

    auto& lights = GetLights();
    lights.Clear();

    // Room A sources (warm)
    lights.AddPointLight(PointLightBuilder()
        .Position(scaleXZ(kSourceA1Pos))
        .Color(kSourceA1Color)
        .Intensity(4.0f * m_roomScale)
        .Radius(16.0f * m_roomScale)
        .Name(kSourceA1Name)
        .Build());

    lights.AddPointLight(PointLightBuilder()
        .Position(scaleXZ(kSourceA2Pos))
        .Color(kSourceA2Color)
        .Intensity(3.5f * m_roomScale)
        .Radius(14.0f * m_roomScale)
        .Name(kSourceA2Name)
        .Build());

    // Room B sources (cool)
    lights.AddPointLight(PointLightBuilder()
        .Position(scaleXZ(kSourceB1Pos))
        .Color(kSourceB1Color)
        .Intensity(4.0f * m_roomScale)
        .Radius(14.0f * m_roomScale)
        .Name(kSourceB1Name)
        .Build());

    const glm::vec3 spotPos = scaleXZ(kSourceB2Pos);
    const glm::vec3 spotDir = glm::normalize(scaleXZ({-0.5f, 1.3f, 0.0f}) - spotPos);
    lights.AddSpotLight(SpotLightBuilder()
        .Position(spotPos)
        .Direction(spotDir)
        .Color(kSourceB2Color)
        .Intensity(6.0f * m_roomScale)
        .Radius(16.0f * m_roomScale)
        .Cone(22.0f, 50.0f)
        .Name(kSourceB2Name)
        .Build());
}
