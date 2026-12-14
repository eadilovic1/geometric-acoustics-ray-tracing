"""Inspect project objects for instructions above the x86-64 SSE2 baseline."""
import csv
from collections import Counter
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "build/benchmark-results/sse2_optimization"
BUILD = ROOT / "build/simd-baseline/src"
OBJ = BUILD / "CMakeFiles/RendererLib.dir/opengl/acoustics"

POST_SSE2 = re.compile(
    r"^(?:v(?!err$|erw$)|addsub|hadd|hsub|lddqu|movddup|movshdup|movsldup|"
    r"pabs|palignr|phadd|phsub|pmaddubsw|pmulhrsw|pshufb|psign|blend|dpp[sd]|"
    r"extractps|insertps|round|movntdqa|mpsadbw|packusdw|pblend|pcmpeqq|pcmpestr|"
    r"pcmpistr|pcmpgtq|pextr[bdq]|pinsr[bdq]|phminposuw|pmovsx|pmovzx|pmulld|"
    r"ptest|p(?:max|min)(?:sb|sd|uw|ud)|crc32|popcnt$|andn$|bextr$|blsi$|blsmsk$|blsr$|"
    r"bzhi$|mulx$|pdep$|pext$|rorx$|sarx$|shlx$|shrx$|lzcnt$|aes|pclmul)"
)
SYMBOL = re.compile(r"^[0-9a-f]+ <(.*)>:$")
INS = re.compile(r"^\s*[0-9a-f]+:\s+([a-z][a-z0-9]*)\s*(.*)")
STATS = ("packed", "scalar_fp", "calls", "stack_operands", "bsf_compat_mnemonic")
TARGETS = ("TraceRayRangeSse2Impl<", "TraceRayRangeSse2(", "AttenuateSse2(",
           "IntersectBVH4Core<", "IntersectTrianglePacket4Impl<", "IntersectDirect4(",
           "CheckReceiver(")


def inspect(path):
    output = subprocess.check_output(["objdump", "-d", "-C", "--no-show-raw-insn", str(path)],
                                     text=True, errors="replace")
    forbidden = []
    stats = {}
    symbol = ""
    for line in output.splitlines():
        match = SYMBOL.match(line)
        if match:
            symbol = match.group(1)
            continue
        match = INS.match(line)
        if not match:
            continue
        instruction, operands = match.groups()
        if POST_SSE2.match(instruction):
            forbidden.append((symbol, instruction))
        if not any(target in symbol for target in TARGETS):
            continue
        row = stats.setdefault(symbol, Counter())
        row["packed"] += (instruction.endswith(("ps", "pd")) or instruction.startswith("p")) and "%xmm" in operands
        row["scalar_fp"] += instruction.endswith(("ss", "sd")) and "%xmm" in operands
        row["calls"] += instruction.startswith("call")
        row["stack_operands"] += re.search(r"\(%r(?:sp|bp)\)", operands) is not None
        row["bsf_compat_mnemonic"] += instruction == "tzcnt"
    return forbidden, stats


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    names = ("AcousticSimulation.cpp.obj", "BVH.cpp.obj", "AcousticMaterial.cpp.obj",
             "DirectSound.cpp.obj", "AcousticSimulationAVX2.cpp.obj")
    with (HERE / "isa-audit.csv").open("w", newline="", encoding="utf-8") as audit, \
         (HERE / "assembly-counts.csv").open("w", newline="", encoding="utf-8") as counts:
        result, static = csv.writer(audit), csv.writer(counts)
        result.writerow(["object", "post_sse2_count", "avx_family_count", "fma_count", "sample"])
        static.writerow(["object", "symbol", *STATS])
        for name in names:
            instructions, stats = inspect(OBJ / name)
            ops = [op for _, op in instructions]
            avx = sum(op.startswith("v") for op in ops)
            fma = sum(op.startswith(("vfm", "vfnm")) for op in ops)
            result.writerow([name, len(ops), avx, fma, " ".join(sorted(set(ops))[:10])])
            for symbol, row in stats.items():
                static.writerow([name, symbol, *(row[field] for field in STATS)])
            if name.endswith("AVX2.cpp.obj"):
                assert instructions, "Positive AVX2 control not detected"
            else:
                assert not instructions, (name, instructions[:10])


if __name__ == "__main__":
    main()
