#include "app/Application.h"
#include <spdlog/spdlog.h>
#include <cstddef>
#include <vector>

#include "ShoeboxAcousticsScene.h"
#include "MaterialRoomsScene.h"

int main()
{
    spdlog::info("[TestApp] Starting");

    Application app;
    if (!app.Initialize())
    {
        spdlog::error("[TestApp] Application::Initialize() failed — aborting");
        return -1;
    }

    ShoeboxAcousticsScene shoeboxScene;
    MaterialRoomsScene materialRoomsScene;
    ShoeboxAcousticsScene largeShoeboxScene(10.0f, "Large Coupled Rooms Acoustics (10x)");

    bool shoeboxOk = shoeboxScene.Setup();
    bool materialRoomsOk = materialRoomsScene.Setup();
    bool largeShoeboxOk = largeShoeboxScene.Setup();

    if (!shoeboxOk)
        spdlog::error("[TestApp] ShoeboxAcousticsScene::Setup() failed");
    if (!materialRoomsOk)
        spdlog::error("[TestApp] MaterialRoomsScene::Setup() failed");
    if (!largeShoeboxOk)
        spdlog::error("[TestApp] Large ShoeboxAcousticsScene::Setup() failed");

    std::vector<Scene*> scenes;
    if (shoeboxOk) scenes.push_back(&shoeboxScene);
    if (materialRoomsOk) scenes.push_back(&materialRoomsScene);
    if (largeShoeboxOk) scenes.push_back(&largeShoeboxScene);

    for (std::size_t i = 0; i < scenes.size(); ++i)
        spdlog::info("[TestApp] Press {} for {}", i + 1, scenes[i]->GetName());

    if (!scenes.empty())
        app.Run(scenes, 0);
    else
        spdlog::error("[TestApp] No scenes were available to run");

    spdlog::info("[TestApp] Shutting down");
    return 0;
}
