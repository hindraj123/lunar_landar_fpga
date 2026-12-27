"""Vivado-style hierarchical utilization table from the output of 'stat -json' in Yosys.

    python3 kc705/utilization.py stat.json

LUTs are counted before two small LUTs are packed into one, so Vivado's number is lower.
"""
import json
import re
import sys

mods = {k.lstrip("\\"): v["num_cells_by_type"] for k, v in json.load(open(sys.argv[1]))["modules"].items()}
LUTRAM = {"RAM32M": 4, "RAM64M": 4, "RAM64X1S": 1, "RAM64X1D": 2, "RAM32X1D": 2, "SRL16E": 1, "SRLC32E": 1}
DEVICE = [203800, 64000, 407600, 445, 840]     # XC7K325T


def short(name):
    m = re.match(r"\$paramod(?:\$[0-9a-f]+)?\\(\w+)", name)
    return m.group(1) if m else name


def leaf(cell):
    if re.fullmatch(r"LUT[1-6]|INV", cell):
        return [1, 0, 0, 0, 0]
    if cell in LUTRAM:
        return [LUTRAM[cell], LUTRAM[cell], 0, 0, 0]
    return [0, 0, cell in ("FDRE", "FDSE", "FDCE", "FDPE"), {"RAMB36E1": 1, "RAMB18E1": .5}.get(cell, 0), cell == "DSP48E1"]


def total(name):
    t = [0] * 5
    for cell, n in mods[name].items():
        t = [a + n * b for a, b in zip(t, total(cell) if cell in mods else leaf(cell))]
    return t


def row(label, count, t):
    print(f"{label:<34}{count:>5}{t[0]:>9.0f}{t[1]:>9.0f}{t[2]:>9.0f}{t[3]:>8.1f}{t[4]:>6.0f}")


def tree(name, count, depth):
    row("  " * depth + short(name), count, total(name))
    for cell, n in sorted(mods[name].items(), key=lambda c: -total(c[0])[0] if c[0] in mods else 0):
        if cell in mods:
            tree(cell, n, depth + 1)


print(f"{'module (each instance)':<34}{'count':>5}{'LUT':>9}{'LUTRAM':>9}{'FF':>9}{'BRAM36':>8}{'DSP':>6}")
tree("top", 1, 0)
row("available on the XC7K325T", 1, DEVICE)
print(f"{'used':<39}" + "".join(f"{100 * a / b:>{w}.1f}%" for a, b, w in zip(total("top"), DEVICE, (8, 8, 8, 7, 5))))
