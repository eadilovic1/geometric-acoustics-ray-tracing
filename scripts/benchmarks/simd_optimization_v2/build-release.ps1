param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$CachedSources
)

$ErrorActionPreference = 'Stop'
$cache = (Resolve-Path $CachedSources).Path
$deps = foreach ($name in 'glfw','spdlog','json','glm','stb','assimp','imgui','tinyddsloader') {
    "-DFETCHCONTENT_SOURCE_DIR_$($name.ToUpperInvariant())=$cache/$name-src"
}
& cmake -S . -B $Build -G 'MinGW Makefiles' -DCMAKE_BUILD_TYPE=Release -DACOUSTICS_ENABLE_OPENMP=ON -DFETCHCONTENT_FULLY_DISCONNECTED=ON @deps
if ($LASTEXITCODE -ne 0) { throw "CMake configuration failed" }
& cmake --build $Build --parallel 6 --target AcousticsSerialBench AcousticsStepTests AcousticsValidationTests
if ($LASTEXITCODE -ne 0) { throw "Compilation failed" }
