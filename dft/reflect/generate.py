"""Emit verified Reflect DFT kernels for Apple arm64, both FFTW signs.

Derived from gen740/fft's NEON lowering. Copyright (c) 2026 gen740.
See LICENSE in this directory.
"""

import csv
import re
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path


def allocate(ins, memory, store, order, style=20, kill=40):
    """Spill the farthest use, favoring values already backed by memory.
    Recycle scratch after last use. For a distant second use of an
    accumulator, keep its memory copy and overwrite the vector in place.
    """
    future = defaultdict(list)
    for t in reversed(range(len(order))):
        for a in ins[order[t]][1]:
            future[a].append(t)
    regs = {}
    pool = list(range(32))
    free = []
    slots = 0
    code = []

    def release(z):
        r = regs.pop(z)
        pool.append(r)

    def alloc(z, locked):
        nonlocal slots
        if not pool:

            def score(v):
                distance = future[v][-1]
                return distance + (style if v in memory else 0)

            victim = max((v for v in regs if v not in locked), key=score)
            if victim not in memory:
                if not free:
                    free.append(slots)
                    slots += 1
                memory[victim] = ("x2", free.pop())
                code.append(("str", regs[victim], *memory[victim]))
            release(victim)
        r = pool.pop()
        regs[z] = r
        return r

    for t, z in enumerate(order):
        name, args = ins[z]
        locked = set(args)
        for a in args:
            if a not in regs:
                code.append(("ldr", alloc(a, locked), *memory[a]))
            assert future[a].pop() == t
        operands = [regs[a] for a in args]
        dead = [a for a in dict.fromkeys(reversed(args)) if not future[a]]
        if len(args) == 3 and args[0] not in dead and kill is not None:
            a = args[0]
            if future[a][-1] - t > kill:
                if a not in memory:
                    if not free:
                        free.append(slots)
                        slots += 1
                    memory[a] = ("x2", free.pop())
                    code.append(("str", regs[a], *memory[a]))
                dead.append(a)
        if name == "join" and args[0] not in dead and args[1] in dead:
            name = "joinlow"
            args = args[::-1]
            operands.reverse()
        destructive = len(args) == 3 or name.startswith("join")
        if destructive and args[0] not in dead:
            # The addend must remain live. Take a fresh destination,
            # protecting both multiplicands until the FMLA.
            r = alloc(z, locked)
            code.append(("mov", r, operands[0]))
        for v in dead:
            if not future[v] and v in memory and memory[v][0] == "x2":
                free.append(memory[v][1])
            release(v)
        if not destructive or args[0] in dead:
            r = alloc(z, locked)
        if destructive:
            assert args[0] not in dead or r == operands[0]
            operands = operands[1:]
        code.append((name, r, *operands))
        if z in store:
            code.append(("str", r, "x1", store[z]))
        if not future[z]:
            release(z)
    assert not regs
    return code, slots


def instruction(op, r, *args):
    if op.startswith("join"):
        lane = int(op == "join")
        return f"mov v{r}.d[{lane}],v{args[0]}.d[{lane}]"
    elif op in ("ldr", "str"):
        base, offset = args
        assert 0 <= offset < 4096
        return f"{op} q{r},[{base},#{offset * 16}]"
    else:
        fmt = "16b" if op in ("mov", "ext", "eor") else "2d"
        return (
            op
            + " "
            + ",".join(f"v{x}.{fmt}" for x in (r, *args))
            + (",#8" if op == "ext" else "")
        )


def stages(n, ins, mem, store):
    """Split the 2048-point DAG without recomputing any gates.

    First collect all nodes that depend on just one input residue mod 16.
    Every remaining node feeds outputs in one folded frequency class mod 32.
    Join the two boundary classes (0,16), which share some predecessors.
    """
    assert n == 2048
    residue = {i: i % 16 for i in range(n)}
    leaves = [[] for _ in range(16)]
    for v, (_, args) in ins.items():
        groups = {residue[a] for a in args if a >= 0}
        r = residue[v] = next(iter(groups)) if len(groups) == 1 else None
        if r is not None:
            leaves[r].append(v)

    merges = [[] for _ in range(16)]
    group = {v: min(k % 32, -k % 32) % 16 for v, k in store.items()}
    for v in reversed(ins):
        if residue[v] is None:
            k = group[v]
            merges[k].append(v)
            for a in ins[v][1]:
                if a >= 0:
                    owner = group.setdefault(a, k)
                    assert owner == k

    # One 16 x 16 x 8 workspace. Place each value in the order its
    # consumer first reads it. Both passes now have fixed displacements.
    slots = {}
    for k, vs in enumerate(merges):
        vs.reverse()
        used = Counter()
        for v in vs:
            for a in ins[v][1]:
                if a >= 0 and residue[a] is not None and a not in slots:
                    r = residue[a]
                    slots[a] = 128 * r + 8 * k + used[r]
                    used[r] += 1
        assert len(used) == 16 and set(used.values()) == {8}
    assert set(slots.values()) == set(range(n))
    for phase, blocks in enumerate((leaves, merges)):
        for k, vs in enumerate(blocks):
            memory = mem.copy()
            if phase:
                memory.update({v: ("shared", j) for v, j in slots.items()})
            code, sz = allocate(ins, memory, store if phase else slots, vs)
            for j, (op, r, *args) in enumerate(code):
                if op in ("ldr", "str"):
                    base, offset = args
                    if base == "x2":
                        code[j] = (op, r, "x2", n + offset)
                    elif base == "shared" or (not phase and base == "x1"):
                        code[j] = (op, r, "x2", offset)
            yield phase, k, code, n + sz


def constants(code, values):
    """Pack equal-lane multipliers once and use the by-element FMA."""
    indices = dict.fromkeys(a[1] for op, r, *a in code if op == "ldr" and a[0] == "x3")
    packed = []
    loc = {}
    for j in sorted(indices, key=lambda j: values[j][0] == values[j][1]):
        a, b = values[j]
        loc[j] = (len(packed) * 8, a == b)
        packed.extend([a] if a == b else [a, b])
    if len(packed) % 2:
        packed.append(0)
    return tuple(packed), loc


def block(n, phase, k, code, loc, forward):
    # Rebase shared-buffer, input and output accesses. x8 is the spill
    # area after the n shared vectors. x7 points to this block's literals.
    scalar = set()
    for op, r, *args in code:
        if op == "ldr" and args[0] == "x3":
            offset, single = loc[args[1]]
            if single:
                scalar.add(r)
            else:
                scalar.discard(r)
            yield f"ldr {'d' if single else 'q'}{r},[x7,#{offset}]"
            continue
        if op in ("ldr", "str"):
            b, i = args
            if b == "x0":
                b, i = "x4", i - k
            elif b == "x1":
                # Forward[k] = Backward[-k mod n] by store address only.
                if forward:
                    i = (-i) % n
                b, i = ("x5", i - k) if i % 32 == k else ("x6", i + k)
            elif i >= n:
                b, i = "x8", i - n
            elif phase:
                b, i = "x4", i - 8 * k
            else:
                b, i = "x5", i - 128 * k
            args = [b, i]
        # A scalar load is legal only for a by-element multiply.
        if op not in ("ldr", "str"):
            assert not scalar.intersection(args[:-1])
            assert args[-1] not in scalar or op in ("fmla", "fmls")
        if op in ("fmla", "fmls") and args[-1] in scalar:
            yield f"{op} v{r}.2d,v{args[0]}.2d,v{args[1]}.d[0]"
        else:
            yield instruction(op, r, *args)
        if op != "str":
            scalar.discard(r)


def emit(n, blocks, const):
    values = list(const)
    literals = {}
    bodies = {}
    for sign in ("b", "f"):
        name = f"_fftw_reflect_{sign}_{n}"
        print(".text", ".p2align 6", ".private_extern " + name, name + ":", sep="\n")
        print("sub sp,sp,#80", "stp x29,x30,[sp,#64]", "add x29,sp,#64", sep="\n")
        for i in range(8, 16, 2):
            print(f"stp d{i},d{i + 1},[sp,#{(i - 8) * 8}]")
        for phase, k, code, _ in blocks:
            if phase is None:
                print(
                    f"adrp x3,Lcoeff{n}_0@PAGE",
                    f"add x3,x3,Lcoeff{n}_0@PAGEOFF",
                    sep="\n",
                )
                literals.setdefault(tuple(x for pair in values for x in pair), 0)
                for op, r, *args in code:
                    if sign == "f" and op == "str" and args[0] == "x1":
                        args[1] = (-args[1]) % n
                    print(instruction(op, r, *args))
                continue
            packed, loc = constants(code, values)
            table = literals.setdefault(packed, len(literals))
            label = f"Lcoeff{n}_{table}"
            body = tuple(block(n, phase, k, code, loc, sign == "f"))
            idx = bodies.setdefault(body, len(bodies))
            print(f"adrp x7,{label}@PAGE", f"add x7,x7,{label}@PAGEOFF", sep="\n")
            if phase:
                print(
                    f"add x4,x2,#{128 * k}",
                    f"add x5,x1,#{16 * k}",
                    f"sub x6,x1,#{16 * k}",
                    sep="\n",
                )
            else:
                # All leaf bodies preserve x4-x8. A 128-vector row is
                # 2048 bytes, small enough for an ADD immediate.
                if k == 0:
                    print(f"add x8,x2,#{16 * n}", "mov x5,x2", sep="\n")
                else:
                    print("add x5,x5,#2048")
                print(f"add x4,x0,#{16 * k}")
            print(f"bl Lblock{n}_{idx}")
        for i in range(8, 16, 2):
            print(f"ldp d{i},d{i + 1},[sp,#{(i - 8) * 8}]")
        print("ldp x29,x30,[sp,#64]", "add sp,sp,#80", "ret", sep="\n")
    for body, i in bodies.items():
        print(f"Lblock{n}_{i}:", *body, "ret", sep="\n")
    print(".section __TEXT,__const")
    for packed, i in literals.items():
        print(".p2align 6", f"Lcoeff{n}_{i}:", sep="\n")
        for a in packed:
            print(f".quad {a:#x}")


def generate(N, p, scratch):
    end = 2 * N + p.ops + 1
    # Two boundary groups (8 and 14 gates), 36 gates per interior
    # frequency, and two extra gates at the equal-angle frequency for N >= 64.
    extra = 2 if N >= 64 else 0
    root = end - (8 + 36 * (N // 8 - 1) + extra + 14)
    op = dict(enumerate(p._ops, 2 * N + 1))
    out = {v: 2 * i + j for i, z in enumerate(p._outputs) for j, v in enumerate(z)}

    # The two real trees match up to the final complex merge. Match by signed
    # edges and coefficient, not by adjacency in the scalar instruction stream.
    pairs = {i: i + (1 if i % 2 else -1) for i in range(1, 2 * N + 1)}
    index = {(a, b, c): w for w, (a, b, c) in op.items()}
    for w, (a, b, c) in op.items():
        if w >= root:
            break
        v = index[(pairs[abs(a)] * (1 if a > 0 else -1), pairs[b], c)]
        pairs[v] = w
        pairs[w] = v
    g = [(i, pairs[i]) for i in op if i < root and i < pairs[i]]
    # DC, interior k=1..N/8-1 (special case at N/16), k=N/8.
    # Indices are offsets in the pinned scalar schedule. Each row has two lanes.
    g.extend([(root + i, root + 2 + i) for i in [0, 1, 4, 5]])
    for k in range(N // 8 - 1):
        i = root + 8 + k * 36 + extra * (k >= N // 16)
        if extra and k == N // 16 - 1:
            g.extend((i + j, i + j + 3) for j in [0, 1, 2, 6, 7, 8, 12, 13, 14])
            i += extra
        else:
            g.extend(
                (i + j, i + k)
                for j, k in [
                    (0, 3),
                    (1, 4),
                    (2, 5),
                    (6, 7),
                    (8, 9),
                    (10, 13),
                    (11, 14),
                    (12, 15),
                ]
            )
        g.extend((i + j, i + j + 5) for j in [*range(16, 21), *range(26, 31)])
    g.extend([(end - 14, end - 13), (end - 12, end - 11)])
    g.extend((i, i + 5) for i in range(end - 10, end - 5))
    idx = {w: divmod(w - 1, 2) for w in range(1, 2 * N + 1)}
    idx.update({w: (i, j) for i, t in enumerate(g, N) for j, w in enumerate(t)})
    assert (
        len(g) * 2 == p.ops and len(idx) == end - 1 and set(idx) == set(range(1, end))
    )
    assert {x for x, y in g if x in out} == {w for w in out if out[w] % 2 == 0}

    def bits(c):
        return struct.unpack("<Q", struct.pack("<d", c))[0]

    def lower():
        """Build virtual vector instructions, tracking the sign of each lane."""
        ins = {}
        memory = {k: ("x0", k) for k in range(N)}
        const = {}
        store = {}
        signs = {w: 1 for w in range(1, 2 * N + 1)}

        def literal(v):
            if v not in const:
                mem = -1 - len(const)
                memory[mem] = ("x3", len(const))
                const[v] = mem
            return const[v]

        def emit(name, *args):
            z = N + len(ins)
            ins[z] = (name, args)
            return z

        reg = {i: i for i in range(N)}
        shuffle = {}

        def read(a, b):
            h, l = idx[abs(a)]
            k, r = idx[abs(b)]
            if h == k and l == 0 and r == 1:
                return reg[h]
            if (a, b) not in shuffle:
                if l == 1 and r == 0:
                    z = emit("ext", reg[h], reg[k])
                elif l == 0 and r == 1:
                    z = emit("join", reg[h], reg[k])
                else:
                    z = emit("zip2" if l else "zip1", reg[h], reg[k])
                shuffle[a, b] = z
            return shuffle[a, b]

        def flip(z, sg):
            if sg == [1, 1]:
                return z
            if sg == [-1, -1]:
                return emit("fneg", z)
            return emit("eor", z, literal(tuple((1 << 63) if a < 0 else 0 for a in sg)))

        for i, ws in enumerate(g, N):
            (a, b, c), (d, e, f) = map(op.get, ws)
            x = read(abs(a), abs(d))
            y = read(b, e)
            s = [signs[abs(v)] * (1 if v > 0 else -1) for v in (a, d)]
            t = [signs[b] * c, signs[e] * f]
            assert (abs(c) == 1) == (abs(f) == 1)
            if all(v in out for v in ws) and s == [-1, -1] and abs(c) != 1:
                x = flip(x, s)
                s = [1, 1]
            if i >= root // 2 and s[0] != s[1]:
                x = flip(x, s)
                s = [1, 1]
            t = [u * v for u, v in zip(t, s)]
            if abs(c) == 1:
                if t[0] != t[1]:
                    y = flip(y, [1, -1])
                z = emit("fadd" if t[0] > 0 else "fsub", x, y)
            else:
                neg = t[0] < 0
                coef = literal(tuple(bits(-v if neg else v) for v in t))
                z = emit("fmls" if neg else "fmla", x, y, coef)
            reg[i] = z
            signs.update(zip(ws, s))
            if ws[0] in out:
                assert out[ws[0]] + 1 == out[ws[1]]
                store[flip(z, s)] = out[ws[0]] // 2
        assert len(store) == N and set(store.values()) == set(range(N))
        return ins, memory, store, const

    def trace(code, const):
        """Symbolically replay both signed lanes after register and spill allocation."""
        v = {}
        ram = {("x0", i): (2 * i + 1, 2 * i + 2) for i in range(N)}
        ram.update({("x3", i): data for i, data in enumerate(const)})
        seen = set()

        def arithmetic(x, y, coef, unit):
            key = (x, abs(y), coef if y > 0 else -coef)
            sign = 1
            if key not in index:
                key = (-x, abs(y), -key[2])
                sign = -1
            w = index[key]
            assert w not in seen and (abs(coef) == 1) == unit
            seen.add(w)
            return sign * w

        for k, r, *a in code:
            if k == "ldr":
                v[r] = ram[tuple(a)]
            elif k == "str":
                if a[0] == "x1":
                    assert tuple(a) not in ram
                    assert tuple(out[w] for w in v[r]) == (2 * a[1], 2 * a[1] + 1)
                ram[tuple(a)] = v[r]
            elif k == "mov":
                v[r] = v[a[0]]
            elif k == "ext":
                v[r] = v[a[0]][1], v[a[1]][0]
            elif k.startswith("join"):
                q = int(k == "join")
                v[r] = tuple(v[a[0] if j == q else r][j] for j in (0, 1))
            elif k == "fneg":
                v[r] = tuple(-x for x in v[a[0]])
            elif k == "eor":
                assert all(b in (0, 1 << 63) for b in v[a[1]])
                v[r] = tuple(-x if b else x for x, b in zip(v[a[0]], v[a[1]]))
            elif k in ("fadd", "fsub"):
                v[r] = tuple(
                    arithmetic(x, y, 1 if k == "fadd" else -1, True)
                    for x, y in zip(v[a[0]], v[a[1]])
                )
            else:
                assert k in ("fmla", "fmls")
                c = struct.unpack("<dd", struct.pack("<QQ", *v[a[1]]))
                v[r] = tuple(
                    arithmetic(x, y, t if k == "fmla" else -t, False)
                    for x, y, t in zip(v[r], v[a[0]], c)
                )
        assert seen == set(op) and sum(base == "x1" for base, _ in ram) == N

    ins, mem, store, const = lower()
    if N == 2048:
        blocks = list(stages(N, ins, mem, store))
    else:
        blocks = [(None, 0, *allocate(ins, mem, store, list(ins)))]
    code = [row for _, _, body, _ in blocks for row in body]
    slots = max(z for *_, z in blocks)
    trace(code, const)
    counts = Counter(row[0] for row in code)
    assert counts["fadd"] + counts["fsub"] == p.add // 2
    assert counts["fmla"] + counts["fmls"] == p.fma // 2
    print(
        f"Reflect {N}: {p.ops} scalar gates, {slots} scratch vectors", file=sys.stderr
    )
    assert slots == scratch
    emit(N, blocks, const)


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
    for row in Path(__file__).with_name("sizes.def").read_text().splitlines():
        if row.startswith("REFLECT("):
            n, adds, fmas, scratch = map(int, re.findall(r"\d+", row))
            p = plan(n)
            assert (p.add, p.fma, p.sha256) == (adds, fmas, hashes[n])
            generate(n, p, scratch)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
