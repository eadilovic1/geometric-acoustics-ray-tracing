cmake_minimum_required(VERSION 3.26.0)
project(RendererLib)

set(CMAKE_CXX_STANDARD 20)

# Renderer static library — OpenGL backend
add_library(${PROJECT_NAME} STATIC
        opengl/app/Application.cpp
        opengl/core/Renderer.cpp
        opengl/core/FrameClearInfo.cpp
        opengl/core/SubmissionContext.cpp
        opengl/core/InitContext.cpp
        opengl/core/RenderQueue.cpp
        opengl/core/Buffer.cpp
        opengl/core/VertexArray.cpp
        opengl/core/VertexLayout.cpp
        opengl/core/MeshBuffer.cpp
        opengl/core/Primitives.cpp
        opengl/core/ShaderProgram.cpp
        opengl/core/CameraController.cpp
        opengl/core/Transform.cpp
        opengl/utils/Options.cpp
        opengl/core/Camera.cpp
        opengl/core/UniformBuffer.cpp
        opengl/core/KeyboardInput.cpp
        opengl/core/MouseInput.cpp
        opengl/core/InputManager.cpp
        opengl/scene/Scene.cpp
        opengl/scene/RenderItem.cpp
        opengl/scene/VisibilityCulling.cpp
        opengl/scene/LightEnvironment.cpp
        opengl/scene/LightUtils.cpp
        opengl/scene/LightBlock.cpp
        opengl/core/Texture2D.cpp
        opengl/core/TextureCubemap.cpp
        opengl/core/Skybox.cpp
        opengl/core/EnvironmentLightingPipeline.cpp
        opengl/core/HdrFramebuffer.cpp
        opengl/core/FullscreenQuad.cpp
        opengl/core/PostProcessPass.cpp
        opengl/core/shadows/CascadedShadowMap.cpp
        opengl/terrain/TerrainGenerator.cpp
        opengl/terrain/TerrainMeshBuilder.cpp
        opengl/terrain/TerrainVegetation.cpp
        opengl/core/Material.cpp
        opengl/assets/AssetImporter.cpp
        opengl/assets/MeshImporter.cpp
        opengl/assets/ModelImporter.cpp
        opengl/core/Mesh.cpp
        opengl/acoustics/AcousticMaterial.cpp
        opengl/acoustics/AcousticGeometry.cpp
        
        opengl/acoustics/BVH.cpp
        opengl/acoustics/CpuCapabilities.cpp
        opengl/acoustics/StreamingFFT.cpp
        opengl/acoustics/LiveSpace.cpp
        opengl/acoustics/LiveAudio.cpp
        opengl/acoustics/SoundSources.cpp
        opengl/acoustics/SourceResponses.cpp
        opengl/acoustics/AcousticSimulation.cpp
        opengl/acoustics/AcousticSimulationAVX2.cpp
        opengl/acoustics/DirectSound.cpp
        opengl/acoustics/RoomMetrics.cpp

        opengl/acoustics/BandpassFilter.cpp
        opengl/acoustics/ImpulseResponse.cpp
        opengl/acoustics/AudioConvolution.cpp
        opengl/acoustics/WavIo.cpp
        include/ui/RendererUI.h
        opengl/ui/RendererUI.cpp
        
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i686|x86")
    if(MSVC)
        set_source_files_properties(opengl/acoustics/AcousticSimulationAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2"
        )
    else()
        set_source_files_properties(opengl/acoustics/AcousticSimulationAVX2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma"
        )
    endif()
endif()

target_include_directories(${PROJECT_NAME} PUBLIC
    include
)

find_package(OpenGL REQUIRED)

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)

target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)

target_compile_definitions(imgui PUBLIC IMGUI_IMPL_OPENGL_LOADER_GLAD)

target_link_libraries(imgui PUBLIC
    glad
    glfw
    OpenGL::GL
)

target_link_libraries(${PROJECT_NAME} PUBLIC
        glad
        glfw
        OpenGL::GL
        spdlog::spdlog
        nlohmann_json::nlohmann_json
        glm::glm
)

target_link_libraries(${PROJECT_NAME} PUBLIC imgui)

# stb_image — header-only, expose include dir
if(TARGET stb)
    target_link_libraries(${PROJECT_NAME} PUBLIC stb)
else()
    # Fallback: if FetchContent populated stb, add its include directory directly.
    target_include_directories(${PROJECT_NAME} PUBLIC ${stb_SOURCE_DIR})
endif()

if(TARGET tinyddsloader)
    target_link_libraries(${PROJECT_NAME} PUBLIC tinyddsloader)
endif()

if(TARGET assimp::assimp)
    target_link_libraries(${PROJECT_NAME} PUBLIC assimp::assimp)
endif()

if(WIN32)
    target_link_libraries(${PROJECT_NAME} PUBLIC winmm avrt)
endif()

# Koraci 5 i 6: zaseban test, bez izmjene TestApp-a i koraka 1-4.
add_executable(StreamingTests opengl/acoustics/StreamingTests.cpp)
target_link_libraries(StreamingTests PRIVATE RendererLib)
if(WIN32)
    target_link_libraries(StreamingTests PRIVATE psapi)
endif()
add_test(NAME StreamingTests COMMAND StreamingTests)

add_executable(LiveAudioTests opengl/acoustics/LiveAudioTests.cpp)
target_link_libraries(LiveAudioTests PRIVATE RendererLib)
add_test(NAME LiveAudioTests COMMAND LiveAudioTests)
set_tests_properties(LiveAudioTests PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

add_executable(AcousticsStepTests
    opengl/acoustics/AcousticsStepTests.cpp
)
target_link_libraries(AcousticsStepTests PRIVATE ${PROJECT_NAME})
add_test(NAME AcousticsStepTests COMMAND AcousticsStepTests)

add_executable(AcousticsValidationTests
    opengl/acoustics/AcousticsValidationTests.cpp
)
target_link_libraries(AcousticsValidationTests PRIVATE ${PROJECT_NAME})
target_compile_definitions(AcousticsValidationTests PRIVATE
    PRS_ASSET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/../assets"
)
add_test(NAME AcousticsValidationTests COMMAND AcousticsValidationTests)

if(ACOUSTICS_ENABLE_CUDA)
    set(acoustics_cuda_dir opengl/acoustics/cuda)
    add_library(AcousticsCudaKernels STATIC ${acoustics_cuda_dir}/CudaTrace.cu)
    set_target_properties(AcousticsCudaKernels PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES CUDA_RUNTIME_LIBRARY Shared
    )
    target_compile_options(AcousticsCudaKernels PRIVATE "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false;-Xptxas=-v>")
    target_sources(${PROJECT_NAME} PRIVATE
        ${acoustics_cuda_dir}/CudaScene.cpp
        ${acoustics_cuda_dir}/CudaBackend.cpp
        ${acoustics_cuda_dir}/CudaFrames.cpp
    )
    target_compile_definitions(${PROJECT_NAME} PRIVATE ACOUSTICS_HAS_CUDA=1)
    target_link_libraries(${PROJECT_NAME} PRIVATE AcousticsCudaKernels CUDA::cudart)

    add_executable(AcousticsFrameBench ${acoustics_cuda_dir}/AcousticsFrameBench.cpp)
    target_link_libraries(AcousticsFrameBench PRIVATE ${PROJECT_NAME} CUDA::cudart)

    add_executable(AcousticsCudaTests
        ${acoustics_cuda_dir}/AcousticsCudaTests.cpp
        ${acoustics_cuda_dir}/CudaPrimitiveProbe.cu
    )
    set_target_properties(AcousticsCudaTests PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED YES
        CUDA_RUNTIME_LIBRARY Shared
    )
    target_compile_options(AcousticsCudaTests PRIVATE
        "$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:--fmad=false>"
    )
    target_link_libraries(AcousticsCudaTests PRIVATE ${PROJECT_NAME} CUDA::cudart)
    add_test(NAME AcousticsCudaTests COMMAND AcousticsCudaTests)
endif()

add_executable(AuralizationDemo
    opengl/acoustics/AuralizationDemo.cpp
)
target_link_libraries(AuralizationDemo PRIVATE ${PROJECT_NAME})

# Headless timing harness for the existing serial acoustic path.
# Links RendererLib; it does not duplicate Simulator::Run or the BVH.
add_executable(AcousticsSerialBench
    opengl/acoustics/AcousticsSerialBench.cpp
)
target_link_libraries(AcousticsSerialBench PRIVATE ${PROJECT_NAME})

# O1: optional MSVC inlining for the acoustic implementation.
# OFF keeps the RelWithDebInfo default (/Ob1). ON passes /Ob2 for these
# translation units in RelWithDebInfo only. /O2, /Zi, /fp:precise and the
# architecture settings stay on the existing configuration.
option(ACOUSTICS_MSVC_OB2
    "Use MSVC /Ob2 instead of /Ob1 for the acoustic implementation in RelWithDebInfo"
    OFF)

if(ACOUSTICS_MSVC_OB2)
    if(MSVC)
        set(_acoustics_ob2_sources
            opengl/acoustics/AcousticMaterial.cpp
            opengl/acoustics/AcousticGeometry.cpp
            opengl/acoustics/BVH.cpp
            opengl/acoustics/AcousticSimulation.cpp
            opengl/acoustics/CpuCapabilities.cpp
            opengl/acoustics/RoomMetrics.cpp
            opengl/acoustics/BandpassFilter.cpp
            opengl/acoustics/ImpulseResponse.cpp
            opengl/acoustics/AudioConvolution.cpp
            opengl/acoustics/WavIo.cpp
        )
        set_source_files_properties(${_acoustics_ob2_sources} PROPERTIES
            COMPILE_OPTIONS "$<$<CONFIG:RelWithDebInfo>:/Ob2>"
        )
        message(STATUS "O1: acoustic implementation uses /Ob2 in MSVC RelWithDebInfo")
    else()
        message(WARNING "ACOUSTICS_MSVC_OB2 has no effect because the compiler is not MSVC")
    endif()
endif()

# Optional OpenMP. OFF leaves the acoustic library unchanged. ON links
# OpenMP::OpenMP_CXX and defines ACOUSTICS_HAS_OPENMP for the ray scheduler.
# ISA flags, /fp:precise and /Ob2 are not modified here.
option(ACOUSTICS_ENABLE_OPENMP "Enable optional OpenMP ray tracing" ON)

if(ACOUSTICS_ENABLE_OPENMP)
    find_package(OpenMP COMPONENTS CXX)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(${PROJECT_NAME} PUBLIC OpenMP::OpenMP_CXX)
        target_compile_definitions(${PROJECT_NAME} PUBLIC ACOUSTICS_HAS_OPENMP=1)
        message(STATUS "OpenMP ray tracing enabled (${OpenMP_CXX_FLAGS})")
    else()
        message(WARNING "ACOUSTICS_ENABLE_OPENMP is ON, but OpenMP was not found; building without OpenMP")
    endif()
endif()

# /arch:AVX2 stays on this file alone. /Ob2 is appended here so the later
# O1 source-file options cannot replace the architecture flag.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64|i686|x86" AND MSVC AND ACOUSTICS_MSVC_OB2)
    set_source_files_properties(opengl/acoustics/AcousticSimulationAVX2.cpp
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2;$<$<CONFIG:RelWithDebInfo>:/Ob2>"
    )
endif()

# Optional software counters for isolated SIMD profiling builds.
option(ACOUSTICS_ENABLE_SIMD_PROFILE "Instrument SIMD trace phases and lane occupancy" OFF)
if(ACOUSTICS_ENABLE_SIMD_PROFILE)
    target_compile_definitions(${PROJECT_NAME} PRIVATE ACOUSTICS_SIMD_PROFILE=1)
endif()

# The GNU/Clang baseline worker and its geometry/material helpers target x86-64
# with SSE2, independently of the flags on the AVX2 translation unit.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND
   NOT MSVC AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    set_property(SOURCE
        opengl/acoustics/AcousticSimulation.cpp
        opengl/acoustics/BVH.cpp
        opengl/acoustics/AcousticMaterial.cpp
        opengl/acoustics/DirectSound.cpp
        APPEND PROPERTY COMPILE_OPTIONS
        -march=x86-64 -mno-sse3 -mno-avx -mno-fma
    )
endif()
