param([Parameter(Mandatory)][string]$Build)

$ErrorActionPreference = 'Stop'
$base = @('--variant','avx2','--rays','100000','--no-audio')
& "$PSScriptRoot/measure.ps1" -Build $Build -Case reference -Repeats 7 -Arguments $base
& "$PSScriptRoot/measure.ps1" -Build $Build -Case packet -Repeats 7 -Arguments ($base + '--packet-geometry')
& "$PSScriptRoot/measure.ps1" -Build $Build -Case shared -Repeats 7 -Arguments ($base + '--shared-material')
& "$PSScriptRoot/measure.ps1" -Build $Build -Case planes -Repeats 7 -Arguments ($base + '--shoebox-geometry')
& "$PSScriptRoot/measure.ps1" -Build $Build -Case planes-shared -Repeats 7 -Arguments ($base + @('--shoebox-geometry','--shared-material'))
