param(
    [Parameter(Mandatory)][string]$Build,
    [Parameter(Mandatory)][string]$Case,
    [string[]]$Arguments = @('--suite', '--variant', 'all'),
    [int]$Repeats = 5
)

$ErrorActionPreference = 'Stop'
$exe = (Resolve-Path (Join-Path $Build 'src/AcousticsSerialBench.exe')).Path
$csv = Join-Path $PSScriptRoot "$Case.csv"
$log = Join-Path $PSScriptRoot "$Case.log"
if ((Test-Path $csv) -or (Test-Path $log) -or (Test-Path "$csv.samples.csv")) {
    throw "Choose an unused case name to preserve existing results: $Case"
}
@($exe, '--warmup', '1', '--repeats', $Repeats, '--csv', $csv) + $Arguments |
    ConvertTo-Json | Set-Content -Encoding UTF8 (Join-Path $PSScriptRoot "$Case.command.json")
& $exe --warmup 1 --repeats $Repeats --csv $csv @Arguments 2>&1 | Tee-Object -FilePath $log
if ($LASTEXITCODE -ne 0) {
    throw "Benchmark failed with exit code $LASTEXITCODE"
}
