#pragma once

#include "scene/Scene.h"

#include <memory>
#include <vector>

class Material;
class MaterialInstance;
class Mesh;

/// Side-by-side enclosed rooms (one room per registered AcousticMaterial)
/// with identical dimensions and no openings between them, for comparing
/// how each acoustic material behaves in isolation.
class MaterialRoomsScene final : public Scene
{
public:
    static AcousticSceneGeometry HeadlessGeometry();
    bool Setup();
    float GetEnclosedAcousticVolume() const override;
    void OnUpdate(float deltaTime, IInputProvider& input) override;

private:
    std::shared_ptr<Mesh> m_roomsMesh;
    std::vector<std::shared_ptr<MaterialInstance>> m_materialInstances;
    glm::vec3 m_playerPosition{0.0f};
};
