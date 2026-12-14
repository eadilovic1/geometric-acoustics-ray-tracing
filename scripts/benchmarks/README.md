# Benchmark and profiling scripts

Run the scripts from the repository root. Generated files go under the ignored
directory build/benchmark-results, grouped by measurement suite. The C++
microbenchmarks are retained alongside their corresponding runners.

The v2 PowerShell scripts take the CMake build directory through their Build
parameter. The v3 and SSE2 Python measurement scripts use the MinGW Release
build at build/simd-baseline. Historical comparisons expect their frozen
reference executables in the v3-control and sse2-control subdirectories of
that build. To reconstruct those binaries, build commits 137e022 and 99fcdbe
respectively in separate build directories.

The v2 experimental switches correspond to commit 9ab49eb. Runs using those
switches require a benchmark built at that commit. The original scripts and
report generators are also preserved with their measurements in the archive.
