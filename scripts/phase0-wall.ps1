# Run from project root with a Release MinGW Makefiles build (OpenMP OFF).
# Only writes to build/audit0. Use the existing static library for all other objects.
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force build/audit0 | Out-Null
Push-Location build/src
try {
$flags=@('-std=c++20','-O3','-DNDEBUG','-DACOUSTICS_HAS_OPENMP=1','-fopenmp','@CMakeFiles/AcousticsStepTests.dir/includes_CXX.rsp')
$lib='@CMakeFiles/AcousticsStepTests.dir/linkLibs.rsp'
g++ @flags -c ../../src/opengl/acoustics/AcousticSimulation.cpp -o ../audit0/sim.o
if($LASTEXITCODE){throw 'Compilation failed'}
g++ @flags ../../src/opengl/acoustics/AcousticsStepTests.cpp ../audit0/sim.o $lib -o ../audit0/steps.exe
if($LASTEXITCODE){throw 'Compilation failed'}
Set-Location ../..
./build/audit0/steps.exe *> build/audit0/omp.log
if($LASTEXITCODE){throw 'OpenMP tests failed'}
Get-Content build/audit0/omp.log -Tail 12
Set-Location build/src
$src=Get-Content ../../src/opengl/acoustics/AcousticsStepTests.cpp -Raw -Encoding UTF8
$src=$src.Substring(0,$src.LastIndexOf('int main(')).Replace('cfg.enableTransmission = enableTrans;', 'cfg.enableTransmission = enableTrans; cfg.matchSimdRandomDraws=matchedWall; cfg.matchSimdOmniEmission=matchedWall; cfg.numThreads=4; cfg.enableOpenMP=parallelWall;').Replace('void TestWallTransmissionAndThickness()', 'bool parallelWall=false,matchedWall=false; void TestWallTransmissionAndThickness()').Replace('return std::pair{st, SumEchogramEnergy(echo)};', 'std::cout<<"WALL "<<acoustics::ExecutionBackendName(backend)<<" "<<sim.LastActiveThreads()<<" "<<thick<<" "<<st.transmissions<<" "<<st.earHits<<" "<<SumEchogramEnergy(echo)<<std::endl; return std::pair{st, SumEchogramEnergy(echo)};')
($src+'int main(){TestWallTransmissionAndThickness(); parallelWall=true; TestWallTransmissionAndThickness(); parallelWall=false; matchedWall=true; std::cout<<"MATCHED"<<std::endl; TestWallTransmissionAndThickness();}') | Set-Content -Encoding utf8 ../audit0/wall.cpp
g++ @flags ../audit0/wall.cpp ../audit0/sim.o $lib -o ../audit0/wall.exe
if($LASTEXITCODE){throw 'Compilation failed'}
Set-Location ../..
./build/audit0/wall.exe | Tee-Object build/audit0/wall.log | Select-String '^WALL |FAIL|MATCHED'

if($LASTEXITCODE -or (Select-String -Quiet -Pattern 'FAIL' build/audit0/wall.log)){throw 'Wall test failed'}
} finally {
    Pop-Location
}
