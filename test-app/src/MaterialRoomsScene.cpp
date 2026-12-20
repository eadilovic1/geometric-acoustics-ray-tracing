#include "MaterialRoomsScene.h"

#include "acoustics/AcousticGeometry.h"
#include "acoustics/AcousticMaterial.h"
#include "assets/AssetImporter.h"
#include "core/Material.h"
#include "core/Mesh.h"
#include "core/ShaderProgram.h"
#include "scene/LightBuilder.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>
#include <spdlog/spdlog.h>

namespace
{
    constexpr float kRoomWidth   = 5.0f;
    constexpr float kRoomHeight  = 3.2f;
    constexpr float kRoomDepth   = 5.0f;
    constexpr float kWallThick   = 0.20f;
    constexpr float kRoomStride  = kRoomWidth + kWallThick;
    constexpr float kHalfDepth   = kRoomDepth * 0.5f;
    constexpr float kEyeHeight   = 1.5f;

    struct VisualStyle
    {
        glm::vec3 color;
        float roughness;
    };

    VisualStyle StyleForMaterial(const std::string& name, std::size_t index)
    {
        if (name == "Default")          return {{0.58f, 0.58f, 0.60f}, 0.75f};
        if (name == "Concrete")         return {{0.62f, 0.63f, 0.64f}, 0.90f};
        if (name == "WoodPanels")       return {{0.52f, 0.35f, 0.21f}, 0.72f};
        if (name == "Glass")            return {{0.35f, 0.60f, 0.70f}, 0.12f};
        if (name == "Carpet")           return {{0.45f, 0.28f, 0.22f}, 0.96f};
        if (name == "Plasterboard")     return {{0.86f, 0.84f, 0.80f}, 0.88f};
        if (name == "HeadSkinHair")     return {{0.76f, 0.56f, 0.44f}, 0.80f};
        if (name == "Brickwork")        return {{0.58f, 0.30f, 0.24f}, 0.92f};
        if (name == "CeramicTile")      return {{0.74f, 0.78f, 0.82f}, 0.25f};
        if (name == "CurtainHeavy")     return {{0.50f, 0.14f, 0.18f}, 0.96f};
        if (name == "Uniform02")        return {{0.34f, 0.46f, 0.64f}, 0.70f};
        if (name == "AnechoicAbsorber") return {{0.16f, 0.17f, 0.19f}, 0.98f};
        if (name == "PerfectReflector") return {{0.88f, 0.92f, 0.96f}, 0.08f};

        const float hue = static_cast<float>((index * 47) % 360) / 360.0f;
        return {{0.4f + 0.4f * std::sin(hue * 6.283f),
                 0.4f + 0.4f * std::sin((hue + 0.33f) * 6.283f),
                 0.4f + 0.4f * std::sin((hue + 0.66f) * 6.283f)}, 0.75f};
    }

    void AppendQuad(
        std::vector<std::vector<AcousticTriangle>>& buckets,
        uint32_t materialId,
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
            buckets[materialId].emplace_back(p0, p1, p2, materialId);
            buckets[materialId].emplace_back(p0, p2, p3, materialId);
        }
        else
        {
            buckets[materialId].emplace_back(p0, p2, p1, materialId);
            buckets[materialId].emplace_back(p0, p3, p2, materialId);
        }
    }

    void AppendSolidBox(
        std::vector<std::vector<AcousticTriangle>>& buckets,
        const glm::vec3& bmin,
        const glm::vec3& bmax,
        uint32_t negXMat,
        uint32_t posXMat,
        uint32_t bodyMat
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
        AppendQuad(buckets, bodyMat,
                   {bmin.x, bmin.y, bmin.z}, {bmax.x, bmin.y, bmin.z},
                   {bmax.x, bmin.y, bmax.z}, {bmin.x, bmin.y, bmax.z},
                   {0.0f, -1.0f, 0.0f});
        // +Y face
        AppendQuad(buckets, bodyMat,
                   {bmin.x, bmax.y, bmax.z}, {bmax.x, bmax.y, bmax.z},
                   {bmax.x, bmax.y, bmin.z}, {bmin.x, bmax.y, bmin.z},
                   {0.0f, 1.0f, 0.0f});
        // -Z face
        AppendQuad(buckets, bodyMat,
                   {bmax.x, bmin.y, bmin.z}, {bmin.x, bmin.y, bmin.z},
                   {bmin.x, bmax.y, bmin.z}, {bmax.x, bmax.y, bmin.z},
                   {0.0f, 0.0f, -1.0f});
        // +Z face
        AppendQuad(buckets, bodyMat,
                   {bmin.x, bmin.y, bmax.z}, {bmax.x, bmin.y, bmax.z},
                   {bmax.x, bmax.y, bmax.z}, {bmin.x, bmax.y, bmax.z},
                   {0.0f, 0.0f, 1.0f});
    }

    MeshData BuildMaterialRoomsMesh(const std::vector<AcousticMaterial>& materials, AcousticSceneGeometry* cpu = nullptr)
    {
        const uint32_t roomCount = static_cast<uint32_t>(materials.size());
        std::vector<std::vector<AcousticTriangle>> buckets(roomCount);

        for (uint32_t i = 0; i < roomCount; ++i)
        {
            const float x0 = static_cast<float>(i) * kRoomStride;
            const float x1 = x0 + kRoomWidth;

            // Floor slab (y in [-kWallThick, 0])
            AppendSolidBox(buckets,
                           {x0, -kWallThick, -kHalfDepth - kWallThick},
                           {x1,  0.0f,        kHalfDepth + kWallThick},
                           i, i, i);

            // Ceiling slab (y in [kRoomHeight, kRoomHeight + kWallThick])
            AppendSolidBox(buckets,
                           {x0, kRoomHeight,              -kHalfDepth - kWallThick},
                           {x1, kRoomHeight + kWallThick,  kHalfDepth + kWallThick},
                           i, i, i);

            // Back wall (-Z) and front wall (+Z)
            AppendSolidBox(buckets,
                           {x0, 0.0f,        -kHalfDepth - kWallThick},
                           {x1, kRoomHeight, -kHalfDepth},
                           i, i, i);
            AppendSolidBox(buckets,
                           {x0, 0.0f,        kHalfDepth},
                           {x1, kRoomHeight, kHalfDepth + kWallThick},
                           i, i, i);

            // Outer -X wall for the first room
            if (i == 0)
            {
                AppendSolidBox(buckets,
                               {x0 - kWallThick, -kWallThick,              -kHalfDepth - kWallThick},
                               {x0,               kRoomHeight + kWallThick, kHalfDepth + kWallThick},
                               i, i, i);
            }

            // Solid partition wall on +X (shared with room i+1, or outer +X wall for the last room).
            // -X face belongs to room i; +X face belongs to room i+1 (or i if last).
            const uint32_t rightMat = (i + 1 < roomCount) ? (i + 1) : i;
            AppendSolidBox(buckets,
                           {x1,              -kWallThick,              -kHalfDepth - kWallThick},
                           {x1 + kWallThick,  kRoomHeight + kWallThick, kHalfDepth + kWallThick},
                           i, rightMat, i);
        }

        if (cpu) {
            for (const auto& bucket : buckets)
                for (const auto& t : bucket)
                    cpu->AddTriangle(t.v0, t.v1, t.v2, t.materialId);
        }
        MeshData data;
        data.name = "Material Comparison Rooms";
        for (uint32_t matId = 0; matId < roomCount; ++matId)
        {
            if (buckets[matId].empty())
                continue;

            SubMesh part;
            part.name = materials[matId].name;
            part.materialIndex = matId;
            part.indexByteOffset = static_cast<uint32_t>(data.indices.size() * sizeof(uint32_t));

            for (const auto& triangle : buckets[matId])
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
}

AcousticSceneGeometry MaterialRoomsScene::HeadlessGeometry() {
    AcousticSceneGeometry cpu;
    BuildMaterialRoomsMesh(AcousticMaterialLibrary::Instance().GetAllMaterials(), &cpu);
    cpu.Finalize();
    return cpu;
}

bool MaterialRoomsScene::Setup()
{
    if (m_roomsMesh)
        return true;

    auto roomShader = AssetImporter::LoadShader("assets/shaders/mesh.vert", "assets/shaders/mesh.frag");
    if (!roomShader || !roomShader->IsValid())
    {
        spdlog::error("[MaterialRoomsScene] Room shader failed to load");
        return false;
    }

    const auto& acLib = AcousticMaterialLibrary::Instance();
    const auto& materials = acLib.GetAllMaterials();
    if (materials.empty())
    {
        spdlog::error("[MaterialRoomsScene] No acoustic materials registered");
        return false;
    }

    SetSceneName("Material Comparison Rooms");
    SetSkyboxVisible(false);
    SetAmbientLight({0.58f, 0.60f, 0.64f}, 0.72f);
    SetFirstPersonEyeHeight(kEyeHeight);
    m_cameraOrbitRadius = 2.5f;

    auto baseMaterial = Material::CreateDefaultMaterial(roomShader);
    m_roomsMesh = std::make_shared<Mesh>(BuildMaterialRoomsMesh(materials));

    auto& lights = GetLights();
    lights.Clear();

    for (uint32_t si = 0; si < m_roomsMesh->SubMeshCount(); ++si)
    {
        const SubMesh& sm = m_roomsMesh->GetSubMesh(si);
        const uint32_t matId = sm.materialIndex;
        const auto& acMat = materials[matId];
        const VisualStyle style = StyleForMaterial(acMat.name, matId);

        auto matInst = std::make_shared<MaterialInstance>(baseMaterial);
        matInst->SetName("Room - " + acMat.name);
        matInst->SetVec3("u_AlbedoColor", style.color);
        matInst->SetFloat("u_RoughnessValue", style.roughness);
        m_materialInstances.push_back(matInst);

        RenderItem item;
        item.meshMulti = m_roomsMesh.get();
        item.subMeshIndex = si;
        item.material = matInst.get();
        item.acousticMaterialId = matId;
        AddObject(item);

        const float centerX = static_cast<float>(matId) * kRoomStride + kRoomWidth * 0.5f;
        lights.AddPointLight(PointLightBuilder()
            .Position({centerX, 2.2f, -0.9f})
            .Color({1.0f, 0.94f, 0.86f})
            .Intensity(3.2f)
            .Radius(9.0f)
            .Name(acMat.name)
            .Build());
    }

    // Start inside the second room (Concrete) facing the source, or first room if only one exists.
    const std::size_t startRoom = materials.size() > 1 ? 1 : 0;
    const float startX = static_cast<float>(startRoom) * kRoomStride + kRoomWidth * 0.5f;
    const glm::vec3 listenerPos{startX, kEyeHeight, 1.2f};

    Camera camera;
    camera.SetPosition(listenerPos);
    camera.SetOrientation(-90.0f, 0.0f); // Looking -Z toward the room source
    SetCamera(camera);
    m_playerPosition = {listenerPos.x, 0.0f, listenerPos.z};

    spdlog::info("[MaterialRoomsScene] Built {} isolated {}x{}x{} m material rooms",
                 materials.size(), kRoomWidth, kRoomHeight, kRoomDepth);
    return true;
}

float MaterialRoomsScene::GetEnclosedAcousticVolume() const
{
    // Each room is acoustically isolated (no openings between rooms), so Sabine/Eyring
    // reference calculations apply to a single room's interior volume (80.0 m^3).
    return kRoomWidth * kRoomHeight * kRoomDepth;
}

void MaterialRoomsScene::OnUpdate(float deltaTime, IInputProvider& input)
{
    glm::vec3 moveDirXZ{0.0f};
    UpdateStandardCameraAndPlayer(deltaTime, input, m_playerPosition, moveDirXZ);
}
