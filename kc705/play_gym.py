#!/usr/bin/python3
"""Plays the network trained on the FPGA in the real Gymnasium LunarLander-v3.

    kc705/play_gym.py [episodes=100] [first seed=0] [log=kc705/build/train_50mhz_seed0.log]

Runs the episodes without a window, then repeats the best one in the Gymnasium window until
the window is closed. The network uses the integer arithmetic of the FPGA. Nothing is trained.
"""
import os
import sys
import warnings

warnings.filterwarnings("ignore")
os.environ["PYGAME_HIDE_SUPPORT_PROMPT"] = "1"
import gymnasium as gym
import numpy as np

SIZES = [8, 64, 64, 4]


def load(path):
    with open(path) as f:
        w = np.array([int(line[2:]) for line in f if line.startswith("w,")], np.int64)
    if len(w) != 4996:
        sys.exit(f"{path}: {len(w)} weights, expected 4996")
    net, at = [], 0
    for n, m in zip(SIZES, SIZES[1:]):
        net.append((np.clip((w[at:at + n * m] + (1 << 15)) >> 16, -32768, 32767).reshape(m, n), w[at + n * m:at + n * m + m] >> 6))
        at += n * m + m
    return net


def action(net, obs):
    x = np.clip(np.floor(obs.astype(np.float64) * 1024 + .5), -32768, 32767).astype(np.int64)
    for i, (w, b) in enumerate(net):
        x = w @ x + b
        if i < 2:
            x = np.clip((x + (1 << 11)) >> 12, 0, 32767)
    return int(np.argmax(x))


def play(env, net, seed, stop=lambda: False):
    obs, _ = env.reset(seed=seed)
    score, steps, end, r = 0.0, 0, False, 0
    while not end:
        obs, r, term, trunc, _ = env.step(action(net, obs))
        score, steps, end = score + r, steps + 1, term or trunc
        if stop():
            return None
    return score, steps, "LANDED" if term and r > 0 else "CRASHED" if term else "TIMEOUT"


def main():
    if "-h" in sys.argv or "--help" in sys.argv:
        sys.exit(__doc__)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    first = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    here = os.path.dirname(os.path.abspath(__file__))
    net = load(sys.argv[3] if len(sys.argv) > 3 else os.path.join(here, "build/train_50mhz_seed0.log"))

    env, results = gym.make("LunarLander-v3"), []
    for seed in range(first, first + n):
        results.append((*play(env, net, seed), seed))
        print(f"\repisode {len(results)}/{n}", end="", flush=True)
    env.close()
    scores = [r[0] for r in results]
    print(f"\rGymnasium LunarLander-v3, {n} episodes: mean score {np.mean(scores):.1f}, 200 or more: {np.mean(np.array(scores) >= 200):.0%}")
    for name in ("LANDED", "CRASHED", "TIMEOUT"):
        print(f"  {name:<8}{sum(r[2] == name for r in results):>5}")
    score, steps, result, seed = max(results)
    print(f"BEST: seed {seed}, score {score:.1f}, {steps} steps, {result}", flush=True)

    import pygame
    env, closed = gym.make("LunarLander-v3", render_mode="human"), []

    def stop():
        if pygame.event.get(pygame.QUIT):
            closed.append(1)
        return bool(closed)

    print("Playing the best episode; close the window or press Ctrl-C to stop", flush=True)
    while not closed:
        shown = play(env, net, seed, stop)
        if shown and shown[:2] != (score, steps):
            print(f"warning: this replay scored {shown[0]:.1f}, not {score:.1f}")
        for _ in range(100):                           # hold the last picture for 2 seconds
            if stop():
                break
            pygame.time.wait(20)
    env.close()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print()
