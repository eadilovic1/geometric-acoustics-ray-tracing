param([Parameter(Mandatory)][string]$Build)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$neon = Join-Path $root 'assets/models/gltf/dragon_gate_inn_with_neon/scene.gltf'
$measure = Join-Path $PSScriptRoot 'measure.ps1'

& $measure -Build $Build -Case final-small -Arguments @('--suite','--variant','avx2')
& $measure -Build $Build -Case paired-final -Repeats 9 -Arguments @('--rays','250000','--variant','all')
& $measure -Build $Build -Case paired-original -Repeats 9 -Arguments @('--rays','250000','--variant','avx2','--bvh4')
& $measure -Build $Build -Case medium -Arguments @('--rays','50000','--variant','all','--subdivide','3')
& $measure -Build $Build -Case neon -Arguments @('--rays','50000','--variant','all','--neon',$neon)

& "$PSScriptRoot/openmp.ps1" -Build $Build
foreach ($variant in 'serial','avx2-original','avx2-packet') {
    $backend = if ($variant -eq 'serial') { 'serial' } else { 'avx2' }
    $arguments = @('--rays','250000','--variant',$backend,'--openmp','--threads','8','--schedule','guided')
    if ($variant -eq 'avx2-original') { $arguments += '--bvh4' }
    & $measure -Build $Build -Case "paired-$variant-guided-8" -Repeats 9 -Arguments $arguments
}
