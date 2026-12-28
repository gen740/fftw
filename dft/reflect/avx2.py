"""Emit AVX2/FMA3 code from a fixed lane order and the Reflect short graph.

Each @ starts a transform. Each following line describes one straight-line
block. A comma-separated group contains the scalar gate IDs in lane order.
All operands, signs, coefficients and output indices come from the graph.
"""

import csv
import heapq
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WIDTH = {2: "__m128d", 4: "__m256d"}
P = {2: "_mm", 4: "_mm256"}


def schedules():
    blocks = {}
    for line in (HERE / "avx2.schedule").read_text().splitlines():
        if line.startswith("@ "):
            n = int(line[2:])
            assert n not in blocks
            blocks[n] = []
        else:
            blocks[n].append(
                [tuple(map(int, token.split(","))) for token in line.split()]
            )
    return blocks


def vec(v):
    return f"{P[len(v)]}_setr_pd(" + ",".join(v) + ")"


def neg(x, mask):
    if not any(mask):
        return x
    if all(mask):
        return f"(-{x})"
    return (
        f"{P[len(mask)]}_xor_pd({x}," + vec(["-0." if i else "0." for i in mask]) + ")"
    )


def mathop(A, B, sg, c):
    r = len(c)
    if all(abs(k) == 1 for k in c):
        if all(sg) and all(k == 1 for k in c):
            return f"({B}-{A})"
        if all(sg) and all(k == -1 for k in c):
            return f"(-({B}+{A}))"
        if [k < 0 for k in c] == [True, False] * (r // 2):
            return f"{P[r]}_addsub_pd({neg(A, sg)},{B})"
        if all(k < 0 for k in c):
            return f"({neg(A, sg)}-{B})"
        return f"({neg(A, sg)}+{neg(B, [k < 0 for k in c])})"
    assert all(abs(k) != 1 for k in c)
    if sg == [True, False] * (r // 2):
        return f"{P[r]}_fmaddsub_pd({B},{vec([k.hex() for k in c])},{A})"
    if sg == [False, True] * (r // 2):
        return f"{P[r]}_fmsubadd_pd({B},{vec([k.hex() for k in c])},{A})"
    s = -1 if c[0] < 0 else 1
    v = vec([(s * k).hex() for k in c])
    mode = ("fnm" if s < 0 else "fm") + ("sub" if all(sg) else "add")
    x = A if all(sg) else neg(A, sg)
    return f"{P[r]}_{mode}_pd({B},{v},{x})"


def read(buf, idx):
    r = len(idx)
    if all(idx[j] == idx[0] + j for j in range(r)):
        return f"{P[r]}_loadu_pd({buf}+{idx[0]})"
    if r == 4 and max(idx) - min(idx) == 3 and len(set(idx)) == 4:
        v = min(idx)
        return f"_mm256_permute4x64_pd(_mm256_loadu_pd({buf}+{v}),{sum((k - v) << (2 * j) for j, k in enumerate(idx))})"
    if r == 4 and idx[1] == idx[0] + 1 and idx[3] == idx[2] + 1:
        return f"_mm256_insertf128_pd(_mm256_castpd128_pd256({read(buf, idx[:2])}),{read(buf, idx[2:])},1)"
    return vec([f"{buf}[{k}]" for k in idx])


def write(buf, idx, x):
    r = len(idx)
    if all(idx[j] == idx[0] + j for j in range(r)):
        return [f"{P[r]}_storeu_pd({buf}+{idx[0]},{x});"]
    if r == 4:
        return write(buf, idx[:2], f"_mm256_castpd256_pd128({x})") + write(
            buf, idx[2:], f"_mm256_extractf128_pd({x},1)"
        )
    return [f"_mm_store_sd({buf}+{idx[0]},{x});", f"_mm_storeh_pd({buf}+{idx[1]},{x});"]


def generate(p, blocks):
    n = p.n
    op = dict(enumerate(p._ops, 2 * n + 1))
    out = {
        w: 2 * i + j for i, pair in enumerate(p._outputs) for j, w in enumerate(pair)
    }
    rows = [row for block in blocks for row in block]
    assert sorted(w for row in rows for w in row) == list(op)
    lane = {w: (j, i) for j, row in enumerate(rows) for i, w in enumerate(row)}
    last = [-1] * len(rows)
    for j, row in enumerate(rows):
        assert len(row) in WIDTH
        for w in row:
            for v in map(abs, op[w][:2]):
                if v > 2 * n:
                    k, _ = lane[v]
                    assert k < j
                    last[k] = j

    # Materialize only vectors live across a call. Each slot holds up to
    # four doubles. Release it just after its last read.
    slot = {}
    free, busy = [], []
    count = 0
    signs = {}
    calls = {"f": [], "b": []}
    ops = Counter()
    low = 0
    for bi, block in enumerate(blocks):
        high = low + len(block)
        lines = []
        for j, row in enumerate(block, low):
            r = len(row)

            def expr(wires, low=low, r=r):
                if all(w <= 2 * n for w in wires):
                    return read("x", [w - 1 for w in wires])
                if all(w > 2 * n for w in wires):
                    refs = [lane[w] for w in wires]
                    k = refs[0][0]
                    if all(a == k for a, _ in refs) and len(rows[k]) == r:
                        src = (
                            f"v{k}"
                            if k >= low
                            else read("z", range(slot[k], slot[k] + r))
                        )
                        perm = [l for a, l in refs]
                        if perm == list(range(r)):
                            return src
                        if r == 2:
                            return f"_mm_permute_pd({src},{perm[0] + 2 * perm[1]})"
                        imm = sum(l << (2 * i) for i, l in enumerate(perm))
                        return f"_mm256_permute4x64_pd({src},{imm})"
                    if all(k < low for k, l in refs):
                        return read("z", [slot[k] + l for k, l in refs])
                values = []
                for w in wires:
                    if w <= 2 * n:
                        values.append(f"x[{w - 1}]")
                    else:
                        k, l = lane[w]
                        values.append(f"v{k}[{l}]" if k >= low else f"z[{slot[k] + l}]")
                return vec(values)

            # Propagate a negated accumulator for internal wires. Undo
            # the sign at all final outputs, including DC and Nyquist.
            sg, coef = [], []
            for w in row:
                a, b, c = op[w]
                flipped = (a < 0) ^ signs.get(abs(a), False)
                signs[w] = flipped and w not in out
                sg.append(flipped ^ signs[w])
                coef.append(-c if signs.get(b, False) ^ signs[w] else c)
            unit = abs(coef[0]) == 1
            assert all((abs(c) == 1) == unit for c in coef)
            ops[unit] += 1
            a, b = [expr([abs(op[w][i]) for w in row]) for i in range(2)]
            lines.append(f"const {WIDTH[r]} v{j}={mathop(a, b, sg, coef)};")
            if row[0] in out:
                # Substitute store addresses after sharing the arithmetic.
                lines.append((j, [out[w] for w in row]))
            else:
                assert not any(w in out for w in row)
            if last[j] >= high:
                while busy and busy[0][0] <= j:
                    heapq.heappush(free, heapq.heappop(busy)[1])
                if not free:
                    heapq.heappush(free, 4 * count)
                    count += 1
                slot[j] = heapq.heappop(free)
                heapq.heappush(busy, (last[j], slot[j]))
                lines.extend(write("z", range(slot[j], slot[j] + r), f"v{j}"))
        has_output = any(isinstance(line, tuple) for line in lines)
        for sign in ("b", "f"):
            shared = "shared" if not has_output else sign
            name = f"reflect_{n}_{shared}_{bi}"
            calls[sign].append(name)
            if not has_output and sign == "f":
                continue
            attr = "INLINE" if len(blocks) == 1 else "BLOCK"
            print(
                f"static {attr} void {name}(const double *restrict x,double *restrict y,double *restrict z) {{"
            )
            print("(void)x; (void)y; (void)z;")
            for line in lines:
                if isinstance(line, tuple):
                    j, idx = line
                    if sign == "f":
                        idx = [2 * (-(i // 2) % n) + i % 2 for i in idx]
                    print(*write("y", idx, f"v{j}"), sep="\n")
                else:
                    print(line)
            print("}")
        low = high
    # Install the actual FFTW apply entry point. A small transform never
    # materializes a workspace or takes another indirect branch.
    assert 32 * count < 65536
    for sign, names in calls.items():
        args = "R *x, R *ii, R *y, R *io" if sign == "f" else "R *ii, R *x, R *io, R *y"
        print(f"HIDDEN void X(reflect_{sign}_{n})(const plan *pln, {args}) {{")
        if count:
            print(f"_Alignas(64) double z[{4 * count}];")
        else:
            print("double *z = 0;")
        print("(void)pln; (void)ii; (void)io;")
        for name in names:
            print(f"{name}(x,y,z);")
        print("}")
    return (n, p.add, p.fma, 2 * count, ops[True], ops[False])


def main(src):
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    sys.path.insert(0, str(src.resolve()))
    from reflect import plan

    with (src / "reflect/reference.csv").open() as f:
        hashes = {
            int(r["n"]): r["sha256"]
            for r in csv.DictReader(f)
            if r["kind"] == "complex" and r["policy"] == "short"
        }
    print("""#include <immintrin.h>
#include "dft/dft.h"
#define INLINE inline __attribute__((always_inline,target("avx2,fma")))
#define BLOCK __attribute__((noinline,target("avx2,fma")))
#define HIDDEN __attribute__((visibility("hidden"),target("avx2,fma")))
#ifdef __clang__
#pragma clang fp contract(off)
#endif""")
    counts = []
    for n, blocks in schedules().items():
        p = plan(n, policy="short")
        assert hashes[n] == p.sha256
        counts.append(generate(p, blocks))
        print("Reflect AVX2", counts[-1], file=sys.stderr)
    expected = [
        tuple(map(int, re.findall(r"\d+", line)))
        for line in (HERE / "avx2.def").read_text().splitlines()
        if line.startswith("REFLECT(")
    ]
    assert counts == expected


if __name__ == "__main__":
    main(Path(sys.argv[1]))
