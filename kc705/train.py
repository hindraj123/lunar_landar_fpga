#!/usr/bin/env python3
"""Trains LunarLander on the KC705 board, shows the progress and saves the log.

    kc705/train.py [episodes=1000] [seed=0] [noload]

Only the program in the block RAM changes, so the finished 50 MHz layout is used again and
no place and route is needed. Replaces the design on the FPGA until the power is switched off.
noload: only makes the bitstream. Log: kc705/build/train_<episodes>_seed<seed>.log
"""
import gzip
import os
import re
import select
import shutil
import subprocess
import sys
import tempfile
import termios
import time
import tty

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, BUILD = os.path.dirname(HERE), os.path.join(HERE, "build")
PORT = os.environ.get("PORT", "/dev/cu.usbserial-0001")
XC7 = os.environ.get("OPENXC7", os.path.expanduser("~/opt/openxc7"))


def firmware(episodes, seed, tmp):
    sw = os.path.join(tmp, "sw")
    os.mkdir(sw)
    shutil.copy(f"{REPO}/sw/eval.h", sw)
    with open(f"{REPO}/sw/main.c") as f:
        text, n = re.subn(r"#define SEED +0\b", f"#define SEED {seed}", f.read())
    assert n == 1, "SEED not found in sw/main.c"
    with open(f"{sw}/main.c", "w") as f:
        f.write(text)
    subprocess.run([sys.executable, f"{REPO}/scripts/assemble.py", f"{REPO}/programs/dqn.asm", f"{sw}/dqn.h", "H=64", f"EPISODES={episodes}"], check=True)
    subprocess.run(["sh", f"{HERE}/fw/build.sh", f"{tmp}/fw.hex", "50", sw], check=True)
    return f"{tmp}/fw.hex"


def rows(path):
    """RAM contents as the layout stores them: for each data bit, 64 rows of 256 words."""
    with open(path) as f:
        w = [int(x, 16) for x in f]
    w += [0] * (16384 - len(w))
    return [tuple(sum((w[r * 256 + i] >> bit & 1) << i for i in range(256)) for r in range(64)) for bit in range(32)]


def bitstream(new_hex, out, tmp):
    old, new = rows(f"{BUILD}/layout_50mhz.hex"), rows(new_hex)
    line = re.compile(r"(\S+\.RAMB18_Y[01])\.INIT_(\w\w)\[255:0\] = 256'b([01]+)")
    with gzip.open(f"{BUILD}/layout_50mhz.fasm.gz", "rt") as f:
        text = f.read().split("\n")
    rams = {}
    for i, l in enumerate(text):
        m = line.match(l) if ".INIT_" in l else None
        if m:
            rams.setdefault(m[1], {})[int(m[2], 16)] = (i, int(m[3], 2))
    where = {}
    for name, r in rams.items():
        if len(r) == 64:
            where.setdefault(tuple(r[k][1] for k in range(64)), []).append(name)
    for bit in range(32):                              # each data bit is in one RAM of its own
        found = where.get(old[bit], [])
        assert len(found) == 1, f"data bit {bit}: {len(found)} matching RAMs in the layout"
        for k in range(64):
            text[rams[found[0]][k][0]] = f"{found[0]}.INIT_{k:02X}[255:0] = 256'b{new[bit][k]:0256b}"
    with open(f"{tmp}/top.fasm", "w") as f:
        f.write("\n".join(text))
    subprocess.run(["bash", "-c", '. "$0/export.sh"; fpga-as --prjxray_db_path="$PRJXRAY_DB_DIR/kintex7" --part xc7k325tffg900-2 "$1" > "$2"',
                    XC7, f"{tmp}/top.fasm", f"{tmp}/top.bit"], check=True)
    shutil.move(f"{tmp}/top.bit", out)


def train(bit, log):
    fd = os.open(PORT, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    tty.setraw(fd)
    a = termios.tcgetattr(fd)
    a[2] |= termios.CLOCAL | termios.CREAD
    a[4] = a[5] = termios.B57600
    termios.tcsetattr(fd, termios.TCSANOW, a)
    print("loading the FPGA", flush=True)
    r = subprocess.run(["openFPGALoader", "--cable", "digilent", "-m", bit], capture_output=True, text=True)
    if r.returncode:
        sys.exit("loading failed:\n" + (r.stdout + r.stderr)[-800:])
    print("training", flush=True)
    rest, last = b"", time.time()
    with open(log + ".part", "wb") as f:
        while time.time() - last < 300:                # the board is never silent for so long
            if not select.select([fd], [], [], 1)[0]:
                continue
            data, last = os.read(fd, 4096), time.time()
            f.write(data)
            *lines, rest = (rest + data).split(b"\n")
            for l in lines:
                l = l.decode(errors="replace").strip()
                if l.startswith("#"):
                    print(l, flush=True)
                if "error" in l or "not found" in l:
                    sys.exit(1)
                if l.startswith("# eval mean"):
                    f.close()
                    os.replace(log + ".part", log)
                    return
    sys.exit(f"nothing received on {PORT} for 5 minutes; partial log: {log}.part")


def main():
    args = [a for a in sys.argv[1:] if a != "noload"]
    if len(args) > 2 or not all(a.isdigit() for a in args):
        sys.exit(__doc__)
    episodes, seed = int(args[0]) if args else 1000, int(args[1]) if len(args) > 1 else 0
    if not 1 <= episodes <= 2048 or seed >= 1 << 31:
        sys.exit("1 to 2048 episodes: the accelerator has room for 2048 returns")
    name = f"{BUILD}/train_{episodes}_seed{seed}"
    with tempfile.TemporaryDirectory() as tmp:
        print(f"making the bitstream: {episodes} episodes, seed {seed}", flush=True)
        bitstream(firmware(episodes, seed, tmp), name + ".bit", tmp)
    if "noload" in sys.argv:
        print(name + ".bit")
        return
    train(name + ".bit", name + ".log")
    log = os.path.relpath(name + ".log")
    print(f"saved {log}\nwatch the best episode: kc705/play_gym.py 100 0 {log}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit("\nstopped; the board keeps training")
