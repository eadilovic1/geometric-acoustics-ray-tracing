"""Extract static instruction counts for important acoustic symbols."""

import argparse
import collections
import re
import subprocess
from pathlib import Path

SYMBOL = re.compile(r"^[0-9a-f]+ <(.*)>:$")
INSTRUCTION = re.compile(r"^\s*[0-9a-f]+:\s+((?:[0-9a-f]{2} )+)\s*([a-z][a-z0-9]*)\s*(.*)")
TARGETS = ("TraceRayRangeAvx2(", "TraceRayRangeSse2(", "IntersectBVH4Core<",
           "CheckReceiver8(", "AttenuateSse2(", "Exp4(", "Exp8(", "TraceDirect8(", "TraceShoebox8(")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("objects", nargs="+", type=Path)
    args = parser.parse_args()
    print("object,symbol,packed_ps,scalar_ss,fma,ymm_operands,stack_operands,calls,vzeroupper")
    for path in args.objects:
        data = subprocess.check_output(["objdump", "-d", "-C", str(path)], text=True, errors="replace")
        stats = collections.defaultdict(collections.Counter)
        function = None
        for line in data.splitlines():
            symbol = SYMBOL.match(line)
            if symbol:
                name = symbol.group(1)
                function = next((target.rstrip("(<") for target in TARGETS if target in name), None)
                continue
            ins = INSTRUCTION.match(line)
            if not function or not ins:
                continue
            _, op, operands = ins.groups()
            group = stats[function]
            group["packed_ps"] += op.endswith("ps")
            group["scalar_ss"] += op.endswith("ss")
            group["fma"] += op.startswith(("vfm", "vfnm"))
            group["ymm_operands"] += "%ymm" in operands
            group["stack_operands"] += "(%rsp)" in operands or "(%rbp)" in operands
            group["calls"] += op.startswith("call")
            group["vzeroupper"] += op == "vzeroupper"
        for name, row in stats.items():
            print(",".join(map(str, [path.name, name, *(row[col] for col in (
                "packed_ps", "scalar_ss", "fma", "ymm_operands", "stack_operands", "calls", "vzeroupper"))])))


if __name__ == "__main__":
    main()
