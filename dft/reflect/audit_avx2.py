"""Count executed SIMD lanes in the straight-line x86-64 object, including helpers."""

import csv
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path


def disassemble(obj):
    text = subprocess.check_output(
        ["objdump", "-d", "--no-show-raw-insn", obj], text=True
    )
    bodies = {}
    current = None
    for line in text.splitlines():
        label = re.match(r"^[0-9a-f]+ <([^>]+)>:", line)
        if label:
            current = []
            bodies[label[1]] = current
        instr = re.match(r"^\s*[0-9a-f]+:\s+(\S+)(.*)", line)
        if instr and current is not None:
            current.append(instr.groups())
    return bodies


def count(bodies, name):
    counts = Counter()
    for op, args in bodies[name]:
        if op in ("ret", "retq"):
            return counts
        if op in ("call", "callq", "jmp", "jmpq"):
            target = re.search(r"<(reflect_\w+)>", args)
            assert target, (name, op, args)
            counts += count(bodies, target[1])
            if op.startswith("jmp"):
                return counts
        elif op.startswith(("vfm", "vfnm", "vadd", "vsub")):
            assert op.endswith("pd") and ("%ymm" in args or "%xmm" in args)
            kind = "fma" if op.startswith(("vfm", "vfnm")) else "add"
            counts[kind] += 1
            counts[kind + "_lanes"] += 4 if "%ymm" in args else 2
        elif op.endswith(("pd", "sd", "ps", "ss")):
            assert op.startswith(
                (
                    "vmov",
                    "vxor",
                    "vand",
                    "vor",
                    "vperm",
                    "vshuf",
                    "vunpck",
                    "vblend",
                    "vbroadcast",
                    "vextract",
                    "vinsert",
                    "vpmask",
                    "vmask",
                )
            ), (name, op)
        else:
            assert not op.startswith(("j", "loop", "f")), (name, op)
    raise ValueError(f"missing return in {name}")


def main(obj):
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    bodies = disassemble(obj)
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(
        [
            "n",
            "sign",
            "add_vectors",
            "fma_vectors",
            "add_lanes",
            "fma_lanes",
            "scalar_gates",
        ]
    )
    for line in Path(__file__).with_name("avx2.def").read_text().splitlines():
        if not line.startswith("REFLECT("):
            continue
        n, adds, fmas, _, va, vf = map(int, re.findall(r"\d+", line))
        for sign, tag in [(-1, "f"), (1, "b")]:
            c = count(bodies, f"fftw_reflect_{tag}_{n}")
            row = (c["add"], c["fma"], c["add_lanes"], c["fma_lanes"])
            assert row == (va, vf, adds, fmas), (n, tag, row)
            output.writerow([n, sign, *row, adds + fmas])


if __name__ == "__main__":
    main(sys.argv[1])
