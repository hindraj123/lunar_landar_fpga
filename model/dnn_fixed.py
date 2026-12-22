"""Fixed-point model of the DQN network: the exact integer maths the FPGA will do.

    python3 model/dnn_fixed.py [weights.npz]

Number formats (signed integers):
  data     16 bits, DATA_FRAC fractional bits  (observations, hidden activations)
  weights  16 bits, W_FRAC fractional bits
  product  32 bits, DATA_FRAC + W_FRAC fractional bits
  sum      48 bits (the DSP accumulator), same fractional bits as the product
Each hidden layer: sum + bias, round, shift back to data format, saturate, ReLU.
The output layer is not saturated: argmax uses the full sum, so large Q values
cannot overflow.
"""
import sys

import gymnasium as gym
import numpy as np

DATA_BITS, W_BITS, ACC_BITS = 16, 16, 48
DATA_FRAC, W_FRAC = 10, 12


def to_fixed(x, frac, bits):
    """Float -> signed integer with `frac` fractional bits, saturated to `bits`."""
    lim = 2 ** (bits - 1)
    return np.clip(np.round(np.asarray(x) * 2 ** frac), -lim, lim - 1).astype(np.int64)


def shift_round(x, s):
    """Arithmetic shift right by s with round-half-up, as the hardware does it."""
    return (x + (1 << (s - 1))) >> s


def quantize(params, data_frac=DATA_FRAC, w_frac=W_FRAC):
    """Weights and biases for each layer. Biases are stored at the product's scale."""
    layers = []
    for i in range(3):
        w = to_fixed(params[f"{2 * i}.weight"], w_frac, W_BITS)
        b = to_fixed(params[f"{2 * i}.bias"], data_frac + w_frac, ACC_BITS)
        layers.append((w, b))
    return layers


def forward_fixed(obs, layers, data_frac=DATA_FRAC, w_frac=W_FRAC, stats=None):
    """Bit-exact network forward pass. obs: float array (N, 8). Returns integer Q (N, 4)."""
    lim = 2 ** (DATA_BITS - 1)
    x = to_fixed(obs, data_frac, DATA_BITS)
    for i, (w, b) in enumerate(layers):
        acc = x @ w.T + b                          # MACs in the PEs (exact integers)
        if stats is not None:
            stats[f"layer{i + 1} max |sum| bits"] = int(np.abs(acc).max()).bit_length() + 1
        if i == 2:
            return acc                             # Q values, scale 2^(data_frac + w_frac)
        y = shift_round(acc, w_frac)               # back to data format
        if stats is not None:
            stats[f"layer{i + 1} saturated"] = float(np.mean(np.abs(y) >= lim))
        x = np.maximum(np.clip(y, -lim, lim - 1), 0)   # saturate, ReLU


def forward_float(obs, params):
    x = np.asarray(obs, np.float64)
    for i in range(3):
        x = x @ params[f"{2 * i}.weight"].T + params[f"{2 * i}.bias"]
        if i < 2:
            x = np.maximum(x, 0)
    return x


def play(policy, episodes, seed0):
    """Returns per-episode returns and every observation seen."""
    env, returns, seen = gym.make("LunarLander-v3"), [], []
    for ep in range(episodes):
        s, _ = env.reset(seed=seed0 + ep)
        total, end = 0.0, False
        while not end:
            seen.append(s)
            s, r, term, trunc, _ = env.step(int(policy(s[None])[0]))
            total, end = total + r, term or trunc
        returns.append(total)
    return np.array(returns), np.array(seen)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/dqn_gym_seed0.npz"
    params = {k: v.astype(np.float64) for k, v in np.load(path).items()}
    print(f"weights: {path}")
    for k, v in params.items():
        print(f"  {k:9s} {str(v.shape):9s} max |value| {np.abs(v).max():7.3f}")

    float_policy = lambda o: forward_float(o, params).argmax(1)
    float_ret, obs = play(float_policy, 20, 200_000)
    q = forward_float(obs, params)
    print(f"\n{len(obs)} observations from 20 episodes (float policy)")
    print(f"  max |observation| {np.abs(obs).max():.2f}   max |Q| {np.abs(q).max():.1f}")

    print("\n data_frac  w_frac   same action   max Q error")
    for df in (6, 8, 10, 12):
        for wf in (8, 10, 12, 13):
            qi = forward_fixed(obs, quantize(params, df, wf), df, wf)
            qf = qi / 2.0 ** (df + wf)
            same = np.mean(qi.argmax(1) == q.argmax(1))
            print(f"  {df:5d}  {wf:7d}   {same:10.2%}   {np.abs(qf - q).max():10.3f}")

    stats, layers = {}, quantize(params)
    qi = forward_fixed(obs, layers, stats=stats)
    print(f"\nchosen format: data Q{DATA_BITS - DATA_FRAC}.{DATA_FRAC}, "
          f"weights Q{W_BITS - W_FRAC}.{W_FRAC}")
    for k, v in stats.items():
        print(f"  {k:26s} {v}")
    print(f"  same action: {np.mean(qi.argmax(1) == q.argmax(1)):.2%}")

    fixed_policy = lambda o: forward_fixed(o, layers).argmax(1)
    fixed_ret, _ = play(fixed_policy, 20, 200_000)
    print("\n20 episodes, same seeds    mean return   landed (>= 200)")
    for name, r in (("float", float_ret), ("fixed", fixed_ret)):
        print(f"  {name:24s} {r.mean():10.1f}   {np.mean(r >= 200):8.0%}")


if __name__ == "__main__":
    main()
