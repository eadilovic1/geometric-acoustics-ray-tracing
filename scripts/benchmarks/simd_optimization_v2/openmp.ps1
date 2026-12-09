param([Parameter(Mandatory)][string]$Build)

$ErrorActionPreference = 'Stop'
foreach ($schedule in 'static','dynamic','guided') {
    foreach ($threads in 1,2,4,8) {
        foreach ($variant in 'serial','avx2-original','avx2-packet') {
            $backend = if ($variant -eq 'serial') { 'serial' } else { 'avx2' }
            $argsForCase = @('--rays','50000','--no-audio','--variant',$backend,
                             '--openmp','--threads',$threads,'--schedule',$schedule)
            if ($variant -eq 'avx2-original') { $argsForCase += '--bvh4' }
            & "$PSScriptRoot/measure.ps1" -Build $Build -Case "omp-$variant-$schedule-$threads" -Repeats 5 -Arguments $argsForCase
        }
    }
}
