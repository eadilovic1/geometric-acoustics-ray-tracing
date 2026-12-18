#pragma once

#include "assets/AssetImporter.h"
#include "assets/ModelData.h"
#include "scene/Scene.h"

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

class Material;
class MaterialInstance;
class Mesh;
class MeshBuffer;
class ShaderProgram;

/// Two-room coupled acoustic test scene:
/// - Room A (10.0 x 3.6 x 9.0 m): furnished, warm/absorptive materials (Carpet, WoodPanels, Plasterboard, CurtainHeavy, Glass)
/// - Room B ( 6.0 x 2.8 x 6.4 m): unfurnished, hard/reverberant materials (CeramicTile, Concrete, Brickwork)
/// - Partition wall with a 2.2 m x 2.4 m open doorway connecting both rooms
/// - 4 sound sources (2 in Room A, 2 in Room B) and a movable listener
class ShoeboxAcousticsScene final : public Scene
{
public:
    enum class ValidationPreset
    {
        FrontNear,
        FrontFar,
        Right,
        Left,
    };

    bool Setup();
    float GetEnclosedAcousticVolume() const override;
    void OnUpdate(float deltaTime, IInputProvider& input) override;

    /// Reset listener pose to the doorway overlook and restore the 4-source layout.
    void SetValidationPreset(ValidationPreset preset);

private:
    struct SourceMarker
    {
        std::string lightName;
        bool isSpot = false;
        std::size_t objectIndex = 0;
        std::shared_ptr<MeshBuffer> mesh;
    };

    void AddRoomArchitecture(const std::shared_ptr<Material>& baseMaterial);
    void AddFurnishings(const std::shared_ptr<ShaderProgram>& roomShader);
    void AddSourceMarker(const std::string& name, bool isSpot, const glm::vec3& color);

    std::shared_ptr<Mesh> m_roomMesh;
    std::shared_ptr<Mesh> m_sofaMesh;
    std::vector<std::shared_ptr<Material>> m_materials;
    std::vector<std::shared_ptr<MaterialInstance>> m_materialInstances;
    ModelData m_kitchenModel;
    ModelData m_benchModel;
    ModelData m_plantModel;
    std::shared_ptr<ShaderProgram> m_sourceMarkerShader;
    std::vector<SourceMarker> m_sourceMarkers;
    glm::vec3 m_playerPosition{0.0f};
};
