"""Microcode for rtl/physics.v: the LunarLander physics of model/int_model.cpp.

    python3 scripts/gen_physics.py        -> rtl/physics_rom.v

The physics is written below as Python expressions. This script turns each block
into operations, orders them so that one starts every clock where possible
(list scheduling by critical path) and assigns registers. The core has no
interlocks: the delays in LAT must match rtl/physics.v.

Instruction, 36 bits: [35:33] 0  [32:28] op  [27:21] dst  [20:14] a  [13:7] b  [6:0] c
NOP with c > 1 waits c clocks. BR: dst = condition, {b, c} = address.
"""
import os

F = 20
OPS = ["NOP", "ADD", "SUB", "MIN", "MAX", "LT", "LE", "SEL", "AND", "OR", "ABS", "SRA1", "SRA21", "EQ",
       "MULQ", "MULI", "SINCOS", "HYP", "RECIP", "RNGU", "RNGS", "LDT", "STT", "OUT", "SETF", "BR"]
LAT = {"MULQ": 5, "MULI": 5, "SINCOS": 28, "HYP": 28, "RECIP": 46}      # others: 3
NO_RESULT = {"STT", "OUT", "SETF", "BR"}
RECIP_BUSY = 44
CONST_BASE = 64                      # registers 64..127 hold constants


def fx(v):
    return int(v * (1 << F) + (-.5 if v < 0 else .5))


class Node:
    def __init__(self, op, *args, c=0):
        self.op, self.args, self.c = op, [wrap(a) for a in args], c     # c: number in a register field
        self.lat = 0 if op in ("REG", "CONST") else LAT.get(op, 3)
        self.reg = None
        if self.lat:
            BLOCK.append(self)

    def __add__(self, o): return Node("ADD", self, o)
    def __sub__(self, o): return Node("SUB", self, o)
    def __neg__(self): return Node("SUB", 0, self)
    __hash__ = object.__hash__


BLOCK, CONSTS, REGS = [], {}, {}


def wrap(v):
    if isinstance(v, Node):
        return v
    v &= 0xffffffff
    if v not in CONSTS:
        n = Node("CONST")
        n.reg = CONST_BASE + len(CONSTS)
        CONSTS[v] = n
    return CONSTS[v]


def mul(a, b): return Node("MULQ", a, b)            # (a * b + half) >> 20
def muli(a, b): return Node("MULI", a, b)           # low 32 bits of a * b
def mn(a, b): return Node("MIN", a, b)
def mx(a, b): return Node("MAX", a, b)
def lt(a, b): return Node("LT", a, b)
def le(a, b): return Node("LE", a, b)
def eq(a, b): return Node("EQ", a, b)
def sel(c, a, b): return Node("SEL", c, a, b)
def and_(a, b): return Node("AND", a, b)
def or_(a, b): return Node("OR", a, b)
def abs_(a): return Node("ABS", a, 0)
def hyp(a, b): return Node("HYP", a, b)
def out(i, a): Node("OUT", a, c=i)
def ldt(base, i): return Node("LDT", i, c=base)     # table[base + i]
def stt(at, v): Node("STT", v, c=at)


def sincos(a):                                      # one operation, two results
    n = Node("SINCOS", a)
    s = Node("REG")
    s.second_of = n
    return s, n


class State:
    """Values that survive from one block to the next, in fixed registers."""
    NAMES = "act x y vx vy th om s c gmax prev has still steps c0 c1 crash count inreset pen".split()

    def __init__(self):
        for i, k in enumerate(self.NAMES):
            n = Node("REG")
            n.reg = i
            REGS[k] = n

    def __getattr__(self, k): return self.__dict__["new"].get(k, REGS[k])

    def __setattr__(self, k, v):
        assert k in REGS, k
        self.__dict__["new"][k] = wrap(v)

    def begin(self): self.__dict__["new"] = {}


# ------------------------------------------------------------------ scheduling
def base(n): return getattr(n, "second_of", n)


def schedule(st, name):
    """Returns the instructions of one block; all results are in place at its end."""
    ops, finals = BLOCK, {}
    ancestors = {}

    def anc(n):                                     # operations n depends on
        n = base(n)
        if n not in ancestors:
            ancestors[n] = set()
            for a in n.args:
                ancestors[n] |= {base(a)} | anc(a)
        return ancestors[n]

    for k, v in st.__dict__["new"].items():         # home register for each new state value
        old = REGS[k]
        if v is old:
            continue
        readers = [n for n in ops if old in n.args]
        direct = base(v).lat and v not in finals.values() and not any(base(v) in anc(r) for r in readers)
        if hasattr(v, "second_of") or base(v).op == "SINCOS":
            assert direct, f"{name}: {k} needs a copy of a sin/cos result"
        finals[k] = v if direct else Node("OR", v, v)
    home = {v: REGS[k].reg for k, v in finals.items()}
    for v in home:
        v.reg = home[v]
    after = {n: [] for n in ops}                    # (operation, offset): start >= start(op) + offset
    for n in ops:
        for a in n.args:
            if base(a).lat:
                after[n].append((base(a), base(a).lat + (a is not base(a))))
    for k, v in finals.items():                     # do not overwrite a value that is still read
        for r in ops:
            if REGS[k] in r.args and r is not base(v):
                after[base(v)].append((r, 1 - base(v).lat))
    rng = [n for n in ops if n.op in ("RNGU", "RNGS")]
    for p, q in zip(rng, rng[1:]):
        after[q].append((p, 1))

    rank = {}
    users = {n: [] for n in ops}
    for n in ops:
        for p, d in after[n]:
            users[p].append((n, d))

    def height(n):
        if n not in rank:
            rank[n] = max([n.lat] + [d + height(u) for u, d in users[n]])
        return rank[n]

    start, slot, writes, busy, t = {}, {}, set(), 0, 0
    todo = sorted(ops, key=lambda n: -height(n))
    while todo:
        for n in todo:
            if any(p not in start or start[p] + d > t for p, d in after[n]):
                continue
            w = set() if n.op in NO_RESULT else {t + n.lat, t + n.lat + 1} if n.op == "SINCOS" else {t + n.lat}
            if w & writes or (n.op == "RECIP" and t < busy):
                continue
            if n.op == "RECIP":
                busy = t + RECIP_BUSY
            start[n], slot[t] = t, n
            writes |= w
            todo.remove(n)
            break
        t += 1
        assert t < 5000, name
    length = max([t] + [w for w in writes] + [start[n] + 3 for n in ops])

    # Registers for temporaries: free again once the last reader has started
    seconds = {base(a): a for n in ops for a in n.args if a is not base(a)}
    seconds.update({base(v): v for v in finals.values() if v is not base(v)})
    temps = []
    for n in ops:
        if n.op in NO_RESULT:
            continue
        for v, ready in [(n, start[n] + n.lat)] + ([(seconds[n], start[n] + n.lat + 1)] if n in seconds else []):
            if v not in home:
                temps.append((ready, max([start[u] for u in ops if v in u.args] + [ready]), v))
    free, live, peak = list(range(len(REGS), CONST_BASE)), [], 0
    for ready, end, v in sorted(temps, key=lambda e: e[0]):
        for e in [e for e in live if e[0] < ready - 1]:
            live.remove(e)
            free.append(e[1])
        assert free, f"{name}: out of registers"
        v.reg = free.pop(0)
        live.append((end, v.reg))
        peak = max(peak, len(live))

    code = [0] * length
    for t, n in slot.items():
        r = [a.reg for a in n.args] + [0, 0, 0]
        dst = home.get(n, n.reg) or 0
        if n.op == "SINCOS":                        # second result register in field b
            s = seconds[n]
            r[1] = home.get(s, s.reg)
        code[t] = pack(n.op, dst, r[0], r[1], n.c if n.op in ("OUT", "LDT", "STT") else r[2])
    print(f"  {name:8s} {len(ops):4d} operations, {length:4d} clocks, {peak:2d} temporary registers")
    return compress(code)


def compress(code):
    """Idle clocks in a row become one NOP that waits c clocks in total."""
    result, i = [], 0
    while i < len(code):
        n = 0
        while i + n < len(code) and code[i + n] == 0 and n < 127:
            n += 1
        result.append(pack("NOP", c=n) if n > 1 else code[i])
        i += max(n, 1)
    return result


def pack(op, dst=0, a=0, b=0, c=0): return OPS.index(op) << 28 | dst << 21 | a << 14 | b << 7 | c


ALWAYS, IF, IF_NOT, STOP = 0, 1, 2, 3
PROGRAM, LABELS, FIXUPS = [], {}, []


def block(name, body, *branches):
    """Adds a block, then branches (condition, label)."""
    BLOCK.clear()
    ST.begin()
    body(ST)
    LABELS[name] = len(PROGRAM)
    PROGRAM.extend(schedule(ST, name))
    for cond, label in branches:
        FIXUPS.append((len(PROGRAM), cond, label))
        PROGRAM.append(0)


# ------------------------------------------------------------------ the physics
SC, DT, MASS, INER, COM = 30, .02, 4.958889, .912259, .088738
HP, COMF, ONE = fx(400. / 120), fx(COM), 1 << F
G, SL, NN = 0, 16, 32                               # table: ground height, half slope, normal y
BODY = [(-14, 17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, 17)]


def impulse(st, imps):
    vx, vy, om = st.vx, st.vy, st.om
    for jx, jy, rx, ry in imps:
        vx = vx + mul(jx, fx(1 / MASS))
        vy = vy + mul(jy, fx(1 / MASS))
        om = om + mul(mul(rx, jy) - mul(ry, jx), fx(1 / INER))
    st.vx, st.vy, st.om = vx, vy, om


def segment(px): return mn(mx(Node("SRA21", px, 0), 0), 9)


def ground(px, i): return ldt(G, i) + mul(ldt(SL, i), px - muli(i, 1 << (F + 1)))


def reset(st):
    h = [mul(Node("RNGU"), fx(20. / 3)) for _ in range(12)]
    h[3:8] = [HP] * 5
    gmax, g = 0, []
    for i in range(11):
        g.append(mul(wrap(h[i - 1 if i else 11]) + h[i] + h[i + 1], fx(.33)))
        stt(G + i, g[i])
        gmax = mx(gmax, g[i])
    st.gmax = gmax
    for i in range(10):
        sl = Node("SRA1", g[i + 1] - g[i], 0)
        stt(SL + i, sl)
        stt(NN + i, Node("RECIP", hyp(ONE, sl)))
    fxr, fyr = Node("RNGS"), Node("RNGS")
    st.x, st.y = fx(10), fx(400 / SC + COM)
    st.vx, st.vy = mul(fxr, fx(1000 * DT / MASS)), mul(fyr, fx(1000 * DT / MASS))
    st.th, st.om = 0, mul(fxr, fx(-(0.101307 - COM) * 1000 * DT / INER))
    st.s, st.c = sincos(wrap(0))
    st.has, st.still, st.act, st.inreset = 0, 0, 0, 1


def begin(st):                                      # st.act was written by the hardware
    st.inreset = 0


def engines(st):
    s, c, act = st.s, st.c, st.act
    d0, d1 = mul(Node("RNGS"), fx(1 / SC)), mul(Node("RNGS"), fx(1 / SC))
    main, side = eq(act, 2), and_(act, 1)           # 2: main engine, 1 and 3: side engines
    along = sel(main, d0 + d0 + fx(4 / SC), d0)
    across = sel(main, d1, d1 + d1 + d1 + sel(eq(act, 3), fx(12 / SC), -fx(12 / SC)))
    ox = mul(s, along) - mul(c, across)
    oy = -(mul(c, along) + mul(s, across))
    jx = sel(main, muli(ox, -13), sel(side, -mul(ox, fx(.6)), 0))
    jy = sel(main, muli(oy, -13), sel(side, -mul(oy, fx(.6)), 0))
    rx, ry = mul(COMF, s) + ox, oy - mul(COMF, c)
    rx = sel(main, rx, rx - mul(s, fx(17 / SC)))
    ry = sel(main, ry, ry + mul(c, fx(14 / SC)))
    impulse(st, [(jx, jy, rx, ry)])
    st.pen = sel(main, fx(.3), sel(side, fx(.03), 0))
    st.c0, st.c1, st.crash, st.count = 0, 0, 0, 4
    Node("SETF", lt(st.y, st.gmax + fx(1.6)))


def far(st):
    dt = fx(DT)
    st.vy = st.vy - 10 * dt
    st.x, st.y, st.th = st.x + mul(st.vx, dt), st.y + mul(st.vy, dt), st.th + mul(st.om, dt)
    st.s, st.c = sincos(st.th)


def near(st):                                       # one of four small steps
    dt = fx(DT / 4)
    st.vy = st.vy - 10 * dt
    s, c, imps, hits = st.s, st.c, [], []
    for k in range(2):
        lx, ly = fx(-.9 if k else .9), fx(-.64 - COM)
        rx, ry = mul(c, lx) - mul(s, ly), mul(s, lx) + mul(c, ly)
        px = st.x + rx
        i = segment(px)
        ny = ldt(NN, i)
        d = mul(ground(px, i) - (st.y + ry), ny)
        hit = lt(0, d)
        nx = -mul(ldt(SL, i), ny)
        ux, uy = st.vx - mul(st.om, ry), st.vy + mul(st.om, rx)
        vn, vt = mul(ux, nx) + mul(uy, ny), mul(ux, ny) - mul(uy, nx)
        fn = mn(mx(muli(mn(d, ONE), 1600) - muli(vn, 130), 0), fx(50))
        mu = mul(fn, fx(.1414213562))
        ft = -mn(mx(muli(vt, 130), -mu), mu)
        jx = sel(hit, mul(mul(fn, nx) + mul(ft, ny), dt), 0)
        jy = sel(hit, mul(mul(fn, ny) - mul(ft, nx), dt), 0)
        imps.append((jx, jy, rx, ry))
        hits.append(hit)
    impulse(st, imps)
    st.c0, st.c1 = hits
    st.x, st.y, st.th = st.x + mul(st.vx, dt), st.y + mul(st.vy, dt), st.th + mul(st.om, dt)
    s, c = sincos(st.th)
    st.s, st.c = s, c
    crash = st.crash
    for b in BODY:
        bx, by = fx(b[0] / SC), fx(b[1] / SC - COM)
        px = st.x + (mul(c, bx) - mul(s, by))
        crash = or_(crash, le(st.y + mul(s, bx) + mul(c, by), ground(px, segment(px))))
    st.crash = crash
    st.count = st.count - 1
    Node("SETF", lt(0, st.count))


def finish(st):
    X, Y = st.x + mul(COMF, st.s), st.y - mul(COMF, st.c)
    v = [mul(X - fx(10), fx(.1)), mul(Y - HP - fx(.6), fx(.15)), mul(st.vx, fx(.2)),
         mul(st.vy, fx(20. / 150)), st.th, mul(st.om, fx(.4))]
    for i in range(6):
        out(i, v[i])
    out(6, sel(st.c0, ONE, 0))
    out(7, sel(st.c1, ONE, 0))
    shape = (muli(hyp(v[0], v[1]) + hyp(v[2], v[3]) + abs_(v[4]), -100)
             + sel(st.c0, fx(10), 0) + sel(st.c1, fx(10), 0))
    rew = sel(st.has, shape - st.prev, 0) - st.pen
    st.prev, st.has = shape, 1
    slow = and_(lt(hyp(st.vx, st.vy), fx(.01)), lt(abs_(st.om), fx(.034906585)))
    still = sel(and_(slow, or_(st.c0, st.c1)), st.still + 1, 0)
    st.still = still
    lost, landed = or_(st.crash, le(ONE, abs_(v[0]))), le(25, still)
    term = or_(lost, landed)
    out(8, sel(lost, fx(-100), sel(landed, fx(100), rew)))
    out(9, term)
    st.steps = sel(st.inreset, 0, st.steps + 1)
    out(10, or_(term, le(1000, st.steps)))


ST = State()
if __name__ == "__main__":
    print("Physics microcode:")
    block("reset", reset, (ALWAYS, "engines"))
    block("begin", begin)
    block("engines", engines, (IF, "near"))
    block("far", far, (ALWAYS, "finish"))
    block("near", near, (IF, "near"))
    block("finish", finish, (STOP, "finish"))
    for at, cond, label in FIXUPS:
        PROGRAM[at] = pack("BR", b=LABELS[label] >> 7, c=LABELS[label] & 127, dst=cond)
    assert len(PROGRAM) <= 1024 and len(CONSTS) <= 64
    print(f"  {len(PROGRAM)} of 1024 instructions, {len(CONSTS)} of 64 constants")
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../rtl/physics_rom.v")
    with open(path, "w") as f:
        f.write("// Generated by scripts/gen_physics.py; do not edit.\n// Microcode memory of rtl/physics.v.\n"
                "module physics_rom (\n    input             clk,\n    input      [9:0]  addr,\n    output reg [35:0] data,\n    output     [9:0]  reset_pc, step_pc\n);\n"
                f"    assign reset_pc = {LABELS['reset']}, step_pc = {LABELS['begin']};\n"
                "    (* rom_style = \"block\" *) reg [35:0] rom [0:1023];\n    always @(posedge clk) data <= rom[addr];\n"
                "    integer i;\n    initial begin\n        for (i = 0; i < 1024; i = i + 1) rom[i] = 36'd0;\n")
        f.writelines(f"        rom[{i}] = 36'h{w:09x};\n" for i, w in enumerate(PROGRAM) if w)
        f.write("    end\nendmodule\n\n// Registers: 0-63 working values, 64-127 constants. Three read ports, one write port.\n"
                "module physics_regs (\n    input         clk, we,\n    input  [6:0]  wa, ra, rb, rc,\n    input  [31:0] wd,\n"
                "    output [31:0] a, b, c\n);\n    (* ram_style = \"distributed\" *) reg [31:0] mem [0:127];\n"
                "    always @(posedge clk) if (we) mem[wa] <= wd;\n"
                "    assign a = mem[ra], b = mem[rb], c = mem[rc];\n    integer i;\n    initial begin\n"
                "        for (i = 0; i < 128; i = i + 1) mem[i] = 32'd0;\n")
        f.writelines(f"        mem[{n.reg}] = 32'h{v:08x};\n" for v, n in CONSTS.items())
        f.write("    end\nendmodule\n")
