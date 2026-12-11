param([Parameter(Mandatory)][string]$Build)

$ErrorActionPreference = 'Stop'
$out = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../../build/benchmark-results/simd_optimization_v2'))
New-Item -ItemType Directory -Force -Path $out | Out-Null
$working = (Resolve-Path (Join-Path $Build 'src')).Path
Push-Location $working
try {
    $includes = '@CMakeFiles/RendererLib.dir/includes_CXX.rsp'
    $libs = '@CMakeFiles/AcousticsSerialBench.dir/linkLibs.rsp'
    & g++ '-std=c++20' -O3 -DNDEBUG -mavx2 -mfma $includes "$PSScriptRoot/geometry_microbench.cpp" $libs -o geometry_microbench.exe
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed: geometry_microbench" }
    & g++ '-std=c++20' -O3 -DNDEBUG -msse2 -mno-avx -mno-fma $includes "$PSScriptRoot/exp_microbench.cpp" -o exp_microbench_sse2.exe
    if ($LASTEXITCODE -ne 0) { throw "Compilation failed: exp_microbench_sse2" }

    foreach ($name in 'geometry_microbench','exp_microbench_sse2') {
        $proc = Start-Process -FilePath "$working/$name.exe" -Wait -PassThru -WindowStyle Hidden `
            -RedirectStandardOutput "$out/$name.csv" -RedirectStandardError "$out/$name.log"
        if ($proc.ExitCode -ne 0) { throw "$name failed with exit code $($proc.ExitCode)" }
    }
} finally {
    Pop-Location
}

& "$PSScriptRoot/measure.ps1" -Build $Build -Case paired-avx2-packet-static-4 -Repeats 9 -Arguments @(
    '--rays','250000','--variant','avx2','--openmp','--threads','4','--schedule','static'
)
