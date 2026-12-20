#pragma once
#include <array>
#include <cstddef>
#include <map>
#include <memory>
#include <future>
#include <optional>
#include <string>
#include <vector>
#include <algorithm>
#include "acoustics/AcousticSimulation.h"
#include "acoustics/SourceResponses.h"
#include "acoustics/RoomMetrics.h"
#include "core/IBLDebugMode.h"

namespace acoustics::live { struct Session; struct Model; class Space; }
class Scene;
class MeshBuffer;
class Renderer;
class MouseInput;
class ShaderProgram;
class AcousticSceneGeometry;
class BVH;
struct RendererDebugStats;
struct FrameSubmission;

/// Sidebar tab identifiers used by the Inspector.
enum class UITab : int {
    Scene = 0,
    Lights = 1,
    Materials = 2,
    Shadow = 3,
    PostFX = 4,
    Stats = 5,
    Terrain = 6,  ///< Only shown when the active scene returns HasTerrainTab() == true
    Acoustics = 7,
};

class RendererUI {
public:
    RendererUI();
    ~RendererUI();

    /// Apply the global ImGui theme. Call once after ImGui::CreateContext(),
    /// or whenever you want to re-apply (e.g. after a style reset).
    /// Must NOT be called inside a NewFrame/Render block.
    static void ApplyTheme();

    /// Draw the full UI for the current frame (call between NewFrame / Render).
    void Draw(int fbWidth, int fbHeight,
              Scene &scene,
              Renderer &renderer,
              MouseInput *mouse,
              const std::vector<Scene *> &scenes,
              std::size_t &activeSceneIndex);

    /// Draw the last simulation's debug geometry into the current scene framebuffer.
    void DrawAcousticDebug(const Scene &scene);

    /// Returns the viewport rectangle [x, y, w, h] in framebuffer pixels.
    /// Forward this to Renderer::Resize() / SetViewport() every frame.
    void GetViewportRect(int &x, int &y, int &w, int &h) const {
        x = m_vpX;
        y = m_vpY;
        w = m_vpW;
        h = m_vpH;
    }

    // Public toggles
    bool wireframeOverride = false;
    bool normalMapOverride = true;
    bool skyboxOverride = true;
    bool  tonemapEnabled        = true;
    int   tonemapOperator       = 1;   // 0=Reinhard, 1=ACES, 2=Uncharted2
    float exposure              = 1.0f;
    bool  bloomEnabled          = true;
    float bloomStrength         = 0.25f;
    float bloomThreshold        = 1.0f;
    bool  bloomSoftThreshold    = true;
    float bloomSoftKnee         = 0.0f;
    float bloomRadius           = 0.1f;
    int   bloomBlurIterations   = 4;
    int   postFxDebugView       = 0;   // 0=Final, 1=HDR only, 2=Bright-pass, 3=Blurred bloom, 4=No bloom
    IBLDebugMode iblDebugMode = kDefaultIBLDebugMode;
    float iblDebugPrefilteredMip = 0.0f;
    float ambientFloorStrength = 0.18f;
    float maxShadowOcclusion = 0.75f;
    bool frustumCullingEnabled = true;
    bool showHelpWindow = false;
    bool showSidebar = true;

    using AcousticSoundSource = acoustics::SoundSource;

private:
    // Viewport rect in framebuffer pixels (updated every Draw call).
    int m_vpX = 0, m_vpY = 0, m_vpW = 0, m_vpH = 0;
    int m_prevVpW = -1, m_prevVpH = -1;

    UITab m_activeTab = UITab::Scene;

    struct AcousticRun {
        acoustics::Receiver listener;
        acoustics::Echogram echogram;
        acoustics::TraceStats stats;
        std::size_t triangleCount = 0;
        acoustics::AirConditions air;
        float speedOfSound = 0.0f;
        acoustics::RoomMetricsResult metrics;
        float enclosedVolume = 0.0f;
        std::array<float, OctaveBands::Count> sabineRt60{};
        std::array<float, OctaveBands::Count> eyringRt60{};
        acoustics::SourceId plottedSource = 0;
        int plottedEchoBand = -1;
        std::vector<float> leftEchoPeaks;
        std::vector<float> rightEchoPeaks;
        std::vector<acoustics::RayDebugSegment> debugSegments;
        std::unique_ptr<MeshBuffer> debugRayMesh;
        double traceMilliseconds = 0.0;
        int activeThreads = 1;
        acoustics::ExecutionBackend resolvedBackend = acoustics::ExecutionBackend::Serial;
        acoustics::SourceResponses responses;
        std::map<acoustics::SourceId, std::string> audioPaths;
    };

    // Destroy the device and playout before their spatial effect.
    std::unique_ptr<acoustics::live::Space> liveSpace_;
    std::unique_ptr<acoustics::live::Session> live_;
    std::future<void> retiring_;
    std::shared_ptr<acoustics::live::Model> liveModel_;
    uint64_t liveRevision_ = 0, materialRevision_ = 0;
    bool lowLatency_=false;
    int liveBlockIndex_=0, liveTargetIndex_=2;
    int liveHz_ = 8, liveRays_ = 2048, fadeMs_ = 35, liveBackend_ = 0, liveDelaySize_ = 65536;
    bool liveOpenMP_ = false, liveDiagnostics_ = false;
    acoustics::SourceId movingId_ = 0;
    float lastOffset_ = 0;
    void StopLive();
    void UpdateLive(Scene& scene);
    bool liveMode_ = false, liveLoop_ = true;
    float liveCaptureCm_ = 7.5f;
    float liveMaster_ = 0.5f;
    std::string liveError_;
    const Scene *m_acousticScene = nullptr;
    std::vector<std::string> m_acousticAudioFiles;
    
acoustics::Settings m_acousticSettings = [] {
    acoustics::Settings settings;
    settings.enableDirectSound = true;
    return settings;
}();

    acoustics::AirConditions m_acousticAir;
    acoustics::Receiver m_acousticReceiver;
    std::optional<AcousticRun> m_acousticRun;
    std::string m_acousticError;
    std::array<char, 1024> m_acousticDryPath = [] {
        std::array<char, 1024> p{};
        constexpr char def[] = "assets/audio/PhoneSound_5s_mono.wav";
        std::copy_n(def, sizeof(def), p.data());
        return p;
    }();
    char m_acousticStereoPath[1024] = "auralized.wav";
    std::optional<acoustics::StereoAudio> m_acousticWet;
    std::string m_acousticAudioMessage;
    int m_acousticGraphBand = 3;
    int m_acousticGraphKind = 0;
    int m_acousticMetricEar = 0;
    int m_acousticRt60Fit = 0;
    bool m_showAcousticRays = false;
    bool m_showAcousticReceiver = false;
    bool m_showAcousticSources = true;
    uint32_t m_acousticDisplayedBounces = 5;
    std::unique_ptr<ShaderProgram> m_acousticDebugShader;
    std::unique_ptr<MeshBuffer> m_acousticDebugSphere;

    // Acoustic listener camera tracking & cached geometry
    bool m_acousticFollowCamera = true;
    std::optional<acoustics::MonoAudio> m_acousticLoadedDry;
    std::map<std::string, acoustics::MonoAudio> m_acousticDryCache;

    struct AcousticMeshInput {
        uint64_t geometryId;
        uint32_t subMeshIndex;
        uint32_t materialId;
        glm::mat4 modelMatrix;

        bool operator==(const AcousticMeshInput&) const = default;
    };
    std::vector<AcousticMeshInput> liveInputs_;
    std::vector<AcousticMeshInput> m_cachedAcousticInputs;
    std::unique_ptr<AcousticSceneGeometry> m_cachedAcousticGeometry;
    std::unique_ptr<BVH> m_cachedAcousticBvh;
    std::unique_ptr<acoustics::Simulator> m_acousticSimulator;

    // ── Draw helpers ──────────────────────────────────────────────────────────
    void DrawTopbar(int fbWidth,
                    Scene &scene,
                    const RendererDebugStats &stats,
                    const std::vector<Scene *> &scenes,
                    std::size_t &activeSceneIndex,
                    bool lookMode);

    // `frame` is the submission already built by Draw() — do not rebuild inside.
    void DrawSidebar(int fbHeight,
                     Scene &scene,
                     const RendererDebugStats &stats,
                     const FrameSubmission &frame,
                     bool lookMode);

    /// Viewport overlay: HUD pills, gizmo row, camera-mode badge.
    // `frame` is the submission already built by Draw() — do not rebuild inside.
    void DrawViewport(int fbWidth, int fbHeight,
                      const RendererDebugStats &stats,
                      Scene &scene,
                      const FrameSubmission &frame,
                      bool lookMode);

    // ── Tab content ───────────────────────────────────────────────────────────
    // All tabs receive the pre-built FrameSubmission so they never call
    // scene.BuildSubmission() themselves.
    void DrawTabScene(Scene &scene, const RendererDebugStats &stats,
                      const FrameSubmission &frame);

    void DrawTabLights(Scene &scene, const RendererDebugStats &stats,
                       const FrameSubmission &frame);

    void DrawTabMaterials(Scene &scene, const RendererDebugStats &stats,
                          const FrameSubmission &frame);

    void DrawTabShadow(Scene &scene, const RendererDebugStats &stats);

    void DrawTabPostFX(Scene &scene, const RendererDebugStats &stats);

    void DrawTabStats(Scene &scene, const RendererDebugStats &stats);

    void DrawTabTerrain(Scene &scene);

    void DrawTabAcoustics(Scene &scene, const FrameSubmission &frame);
    void DrawAcousticGraphs(AcousticRun &run);
    void DrawAcousticMetrics(const AcousticRun &run);
    void ResetAcousticAudio();
    void RefreshAcousticAudioFiles();
    void PlayAcousticResponse();

    bool ExecuteAcousticSimulation(Scene &scene, const FrameSubmission &frame, acoustics::SourceId soloId = 0);
    const acoustics::MonoAudio *LoadDryAudioFile(const std::string &pathStr);

    void DrawHelpWindow(int fbWidth, int fbHeight);
};
