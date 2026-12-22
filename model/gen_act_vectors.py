"""Test vectors for rtl/act_engine.v, with expected results from the fixed-point model.

    python3 model/gen_act_vectors.py [N_PE]   -> tb/vectors/act_npe<N_PE>.txt

Real cases: Gymnasium observations with the trained network.
Synthetic cases: random observations over the full 16-bit range.

File format:
  number of memory writes, then one per line: is_bias pe addr value
  number of cases, then one per line: 8 observations, 4 Q sums, action
"""
import os
import sys

import numpy as np

from dnn_fixed import DATA_FRAC, forward_fixed, forward_float, play, quantize, to_fixed


def memory_writes(layers, n_pe):
    """Where each weight and bias goes: pass p, PE i holds neuron p*n_pe + i."""
    writes, w_addr, b_addr = [], 0, 0
    for w, b in layers:
        assert np.abs(b).max() < 2 ** 31, "bias does not fit in 32 bits"
        n_out, n_in = w.shape
        for first in range(0, n_out, n_pe):
            for pe in range(min(n_pe, n_out)):
                writes += [(0, pe, w_addr + k, w[first + pe, k]) for k in range(n_in)]
                writes.append((1, pe, b_addr, b[first + pe]))
            w_addr += n_in
            b_addr += 1
    return writes


def main():
    n_pe = int(sys.argv[1]) if len(sys.argv) > 1 else 32
    rng = np.random.default_rng(0)
    params = {k: v.astype(np.float64) for k, v in np.load("results/dqn_gym_seed0.npz").items()}
    layers = quantize(params)
    _, seen = play(lambda o: forward_float(o, params).argmax(1), 3, 300_000)

    real = to_fixed(seen[rng.choice(len(seen), 400, replace=False)], DATA_FRAC, 16)
    synthetic = rng.integers(-32768, 32768, (400, 8))
    obs = rng.permutation(np.concatenate([real, synthetic]))
    stats = {}
    q = forward_fixed(obs / 2.0 ** DATA_FRAC, layers, stats=stats)

    out = f"tb/vectors/act_npe{n_pe}.txt"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    writes = memory_writes(layers, n_pe)
    with open(out, "w") as f:
        f.write(f"{len(writes)}\n")
        f.writelines(" ".join(str(int(v)) for v in row) + "\n" for row in writes)
        f.write(f"{len(obs)}\n")
        for o, qi in zip(obs, q):
            f.write(" ".join(str(int(v)) for v in (*o, *qi, qi.argmax())) + "\n")
    print(f"{len(real)} real + {len(synthetic)} synthetic cases -> {out}")
    print(f"  actions 0-3: {np.bincount(q.argmax(1), minlength=4)}, saturated activations: "
          f"{stats['layer1 saturated']:.1%} / {stats['layer2 saturated']:.1%}")


if __name__ == "__main__":
    main()
