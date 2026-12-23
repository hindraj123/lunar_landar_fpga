"""Assembler for the accelerator's control unit (rtl/control.v).

    python3 scripts/assemble.py in.asm out.hex [NAME=value ...]

An output name ending in .h gives a C array for sw/lander.c instead of a hex file.

One instruction per line, ';' starts a comment. Values are Python expressions
over constants and labels.
  NAME = expr            constant (a value on the command line wins)
  label:                 address of the next instruction
  .org addr              move to an address
  .include file          relative to the including file
  halt
  fwd|bwd|grad in= out= w= b= [h=] [d=] [to=] [flags: target single last]
                         layer operation; see rtl/dnn_engine.v for the rows
  mov rd, x              rd = x          (x: register or value)
  add|sub|and|max|shr rd, rs, x
  mulshr rd, rs, value, shift            rd = (rs * value) >> shift, 16-bit value
  jmp label              beq|bne|blt|bge rs, x, label   (unsigned)
  ext n                  run physics / replay command n
  rand rd                next random number
  obs row                copy the observation into an activation row
"""
import os
import re
import sys

ALU = {"add": 0, "sub": 1, "and": 2, "max": 3, "mulshr": 4, "mov": 5, "shr": 6}
COND = {"jmp": 0, "beq": 1, "bne": 2, "blt": 3, "bge": 4}
MODE = {"fwd": 0, "bwd": 1, "grad": 2}


def lines_of(path):
    for n, line in enumerate(open(path), 1):
        line = line.split(";")[0].strip()
        if line.startswith(".include"):
            yield from lines_of(os.path.join(os.path.dirname(path), line.split()[1]))
        elif line:
            yield f"{path}:{n}", line


def assemble(path, given):
    names, code, pc = dict(given), {}, 0
    for where, line in lines_of(path):             # pass 1: constants, labels, addresses
        if m := re.fullmatch(r"(\w+)\s*=\s*(.+)", line):
            if m[1] not in given:
                names[m[1]] = eval(m[2], {}, names)
        elif m := re.fullmatch(r"(\w+):", line):
            names[m[1]] = pc
        elif line.startswith(".org"):
            new = eval(line.split(None, 1)[1], {}, names)
            assert new >= pc, f"{where}: .org goes backwards"
            pc = new
        else:
            code[pc] = (where, line)
            pc += 1
    assert pc <= 256, "program does not fit in 256 instructions"
    words = [0] * 256
    for pc, (where, line) in code.items():         # pass 2
        try:
            words[pc] = encode(line, names)
        except Exception as e:
            sys.exit(f"{where}: {line}\n  {type(e).__name__}: {e}")
    return words


def encode(line, names):
    op, _, rest = line.partition(" ")

    def field(value, bits, shift):
        assert 0 <= value < 1 << bits, f"{value} does not fit in {bits} bits"
        return value << shift

    value = lambda t: int(eval(t, {}, names))

    def reg(t):
        t = str(names.get(t, t))
        assert re.fullmatch(r"r([0-9]|1[0-5])", t), f"{t} is not a register"
        return int(t[1:])

    def operand(t):                                # register rt or immediate
        if re.fullmatch(r"r\d+", str(names.get(t, t))):
            return field(reg(t), 4, 44)
        return 1 << 43 | field(value(t), 32, 0)

    if op == "halt":
        return 0
    if op in MODE:
        f, flags = {}, set()
        for t in rest.split():
            k, eq, v = t.partition("=")
            if eq:
                f[k] = value(v)
            else:
                flags.add(k)
        assert not flags - {"target", "single", "last"}, f"unknown flag in {flags}"
        assert not f.keys() - {"in", "out", "w", "b", "h", "d", "to"}, "unknown field"
        return (1 << 60 | MODE[op] << 58 | ("target" in flags) << 57 | ("single" in flags) << 56
                | ("last" in flags) << 55 | field(f["in"] - 1, 6, 49) | field(f["out"] - 1, 6, 43)
                | field(f["w"], 8, 35) | field(f["b"], 3, 32) | field(f.get("h", 0), 9, 18)
                | field(f.get("d", 0), 9, 9) | field(f.get("to", 0), 9, 0))
    a = [t.strip() for t in rest.split(",")]
    if op == "mov":
        return 2 << 60 | ALU[op] << 56 | reg(a[0]) << 52 | operand(a[1])
    if op == "mulshr":
        assert 0 <= value(a[2]) < 1 << 16
        return 2 << 60 | ALU[op] << 56 | reg(a[0]) << 52 | reg(a[1]) << 48 | operand(a[2]) | field(value(a[3]), 5, 32)
    if op in ALU:
        return 2 << 60 | ALU[op] << 56 | reg(a[0]) << 52 | reg(a[1]) << 48 | operand(a[2])
    if op == "jmp":
        return 3 << 60 | field(value(a[0]), 8, 35)
    if op in COND:
        return 3 << 60 | COND[op] << 56 | reg(a[0]) << 48 | operand(a[1]) | field(value(a[2]), 8, 35)
    if op == "ext":
        return 4 << 60 | field(value(a[0]), 4, 56)
    if op == "rand":
        return 5 << 60 | reg(a[0]) << 52
    if op == "obs":
        return 6 << 60 | field(value(a[0]), 9, 0)
    raise ValueError(f"unknown instruction {op}")


if __name__ == "__main__":
    given = {k: int(v, 0) for k, v in (t.split("=") for t in sys.argv[3:])}
    words = assemble(sys.argv[1], given)
    with open(sys.argv[2], "w") as f:
        if sys.argv[2].endswith(".h"):
            name = os.path.splitext(os.path.basename(sys.argv[2]))[0]
            while len(words) > 1 and words[-1] == 0 and words[-2] == 0:      # keep one halt
                words.pop()
            f.write(f"// Generated: python3 scripts/assemble.py {' '.join(sys.argv[1:])}\n")
            f.write(f"static const unsigned long long {name}[{len(words)}] = {{\n")
            f.writelines(f"    0x{w:016x}ULL,\n" for w in words)
            f.write("};\n")
        else:
            f.writelines(f"{w:016x}\n" for w in words)
