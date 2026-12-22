"""Test vectors for rtl/pe.v, with expected results from the fixed-point model.

    python3 model/gen_pe_vectors.py   -> tb/vectors/pe_vectors.txt

Real cases: neurons of the trained network on observations from Gymnasium.
Synthetic cases (labelled in the file): random lengths and full-range values,
to exercise saturation and negative ReLU inputs.

File format: first line = number of cases. Each case:
  n relu bias expected_y expected_sum
  then n lines: x w
"""
import os

import numpy as np

from dnn_fixed import DATA_FRAC, W_FRAC, forward_float, play, quantize, to_fixed

OUT = "tb/vectors/pe_vectors.txt"


def expected(xs, ws, bias, relu):
    s = int(np.dot(np.asarray(xs, dtype=object), np.asarray(ws, dtype=object))) + int(bias)
    y = (s + (1 << (W_FRAC - 1))) >> W_FRAC
    y = min(max(y, -32768), 32767)
    return (max(y, 0) if relu else y), s


def main():
    rng = np.random.default_rng(0)
    params = {k: v.astype(np.float64) for k, v in np.load("results/dqn_gym_seed0.npz").items()}
    layers = quantize(params)
    _, obs = play(lambda o: forward_float(o, params).argmax(1), 3, 300_000)
    cases = []

    # Real: every layer of the trained network
    for o in obs[rng.choice(len(obs), 400, replace=False)]:
        x = to_fixed(o, DATA_FRAC, 16)
        for li, (w, b) in enumerate(layers):
            relu = li < 2
            for j in rng.choice(w.shape[0], min(2, w.shape[0]), replace=False):
                y, s = expected(x, w[j], b[j], relu)
                cases.append((x, w[j], b[j], relu, y, s, "real"))
            acc = x @ w.T + b
            x = np.maximum(np.clip((acc + (1 << (W_FRAC - 1))) >> W_FRAC, -32768, 32767), 0)

    # Synthetic: random lengths and extreme values
    for _ in range(400):
        n = int(rng.integers(1, 65))
        x = rng.integers(-32768, 32768, n)
        w = rng.integers(-32768, 32768, n)
        b = int(rng.integers(-2 ** 40, 2 ** 40))
        relu = bool(rng.integers(2))
        y, s = expected(x, w, b, relu)
        cases.append((x, w, b, relu, y, s, "synthetic"))

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(f"{len(cases)}\n")
        for x, w, b, relu, y, s, _ in cases:
            f.write(f"{len(x)} {int(relu)} {int(b)} {y} {s}\n")
            for xi, wi in zip(x, w):
                f.write(f"{int(xi)} {int(wi)}\n")
    real = sum(c[-1] == "real" for c in cases)
    sat = sum(abs(c[4]) == 32767 or c[4] == -32768 for c in cases)
    neg = sum(c[3] and c[4] == 0 for c in cases)
    print(f"{len(cases)} cases ({real} real, {len(cases) - real} synthetic): "
          f"{sat} saturate, {neg} clipped to 0 by ReLU -> {OUT}")


if __name__ == "__main__":
    main()
