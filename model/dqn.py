import argparse
import csv
import os
import time
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn

from lander import Lander

HIDDEN = 64            # 8 -> 64 -> 64 -> 4, the network planned for the FPGA
GAMMA = 0.99
LR = 5e-4
BATCH = 64
BUFFER = 100_000
TRAIN_EVERY = 4        # environment steps per gradient update
TAU = 1e-3             # target network: target += TAU * (online - target)
EPS_MIN, EPS_DECAY = 0.01, 0.995


def make_env(name):
    return Lander() if name == "ours" else gym.make("LunarLander-v3")


def make_net():
    return nn.Sequential(nn.Linear(8, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, HIDDEN), nn.ReLU(),
                         nn.Linear(HIDDEN, 4))


class Replay:
    def __init__(self):
        self.s = np.zeros((BUFFER, 8), np.float32)
        self.a = np.zeros((BUFFER, 1), np.int64)
        self.r = np.zeros((BUFFER, 1), np.float32)
        self.s2 = np.zeros((BUFFER, 8), np.float32)
        self.done = np.zeros((BUFFER, 1), np.float32)
        self.n = 0

    def add(self, s, a, r, s2, done):
        i = self.n % BUFFER
        self.s[i], self.a[i], self.r[i], self.s2[i], self.done[i] = s, a, r, s2, done
        self.n += 1

    def sample(self, rng):
        i = rng.integers(0, min(self.n, BUFFER), size=BATCH)
        return [torch.from_numpy(v[i]) for v in (self.s, self.a, self.r, self.s2, self.done)]


def greedy(net, s):
    with torch.no_grad():
        return int(net(torch.from_numpy(s)).argmax())


def update(net, target, opt, batch):
    s, a, r, s2, done = batch
    with torch.no_grad():
        y = r + GAMMA * (1 - done) * target(s2).max(1, keepdim=True)[0]
    loss = nn.functional.mse_loss(net(s).gather(1, a), y)
    opt.zero_grad()
    loss.backward()
    opt.step()
    with torch.no_grad():
        for p, t in zip(net.parameters(), target.parameters()):
            t += TAU * (p - t)


def evaluate(net, env_name, episodes=100):
    env, returns = make_env(env_name), []
    for ep in range(episodes):
        s, _ = env.reset(seed=100_000 + ep)
        total, end = 0.0, False
        while not end:
            s, r, term, trunc, _ = env.step(greedy(net, s))
            total, end = total + r, term or trunc
        returns.append(total)
    return np.array(returns)


def report(net):
    for name in ("gym", "ours"):
        r = evaluate(net, name)
        print(f"eval on {name:4s}: mean {r.mean():7.1f}  std {r.std():6.1f}  "
              f"episodes >= 200: {(r >= 200).mean():.0%}", flush=True)


def train(args):
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env, net, target, mem = make_env(args.env), make_net(), make_net(), Replay()
    target.load_state_dict(net.state_dict())
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    out = os.path.join(args.out, f"dqn_{args.env}_seed{args.seed}")
    os.makedirs(args.out, exist_ok=True)

    eps, steps, solved = 1.0, 0, None
    recent, start = deque(maxlen=100), time.time()
    with open(out + ".csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["episode", "return", "avg100", "steps", "seconds"])
        for ep in range(1, args.episodes + 1):
            s, _ = env.reset(seed=args.seed if ep == 1 else None)
            total, end = 0.0, False
            while not end:
                a = int(rng.integers(4)) if rng.random() < eps else greedy(net, s)
                s2, r, term, trunc, _ = env.step(a)
                mem.add(s, a, r, s2, term)        # a time-out is not a real ending
                s, total, end, steps = s2, total + r, term or trunc, steps + 1
                if steps % TRAIN_EVERY == 0 and mem.n >= BATCH:
                    update(net, target, opt, mem.sample(rng))
            eps = max(EPS_MIN, eps * EPS_DECAY)
            recent.append(total)
            avg = float(np.mean(recent))
            log.writerow([ep, round(float(total), 2), round(avg, 2), steps,
                          round(time.time() - start, 1)])
            if solved is None and len(recent) == 100 and avg >= 200:
                solved = ep
            if ep % 100 == 0:
                print(f"episode {ep:4d}  avg100 {avg:7.1f}  eps {eps:.2f}  "
                      f"steps {steps}  {time.time() - start:.0f}s", flush=True)
    np.savez(out + ".npz", **{k: v.numpy() for k, v in net.state_dict().items()})
    print(f"first avg100 >= 200 at episode: {solved}\nsaved {out}.npz", flush=True)
    report(net)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--env", choices=["gym", "ours"], default="gym")
    p.add_argument("--episodes", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="results")
    p.add_argument("--eval", metavar="FILE")
    args = p.parse_args()
    torch.set_num_threads(1)                      # faster for a network this small
    if args.eval:
        net = make_net()
        net.load_state_dict({k: torch.from_numpy(v) for k, v in np.load(args.eval).items()})
        report(net)
    else:
        train(args)
