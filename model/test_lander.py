"""Compare model/lander.py with the real Gymnasium LunarLander (Box2D)."""
import copy
import math

import gymnasium as gym
import numpy as np
import pytest

from lander import COM, SCALE, Lander


def paired(seed):
    """Real environment and ours, starting from the same state and terrain."""
    env = gym.make("LunarLander-v3")
    env.reset(seed=seed)
    u, b = env.unwrapped, Lander()
    b.reset(seed=seed)
    p = u.lander
    b.th, b.om = p.angle, p.angularVelocity
    b.x = p.position.x - COM * math.sin(b.th)
    b.y = p.position.y + COM * math.cos(b.th)
    b.vx, b.vy = p.linearVelocity
    b.ground = [q[0][1] for q in u.sky_polys] + [u.sky_polys[-1][1][1]]
    b.prev_shaping = u.prev_shaping
    return env, b


def flight_error(seed, policy, steps=40):
    env, b = paired(seed)
    rng = np.random.default_rng(seed)
    err_obs, err_rew = np.zeros(6), 0.0
    for _ in range(steps):
        a = int(rng.integers(4)) if policy == "random" else policy
        noise = copy.deepcopy(env.unwrapped.np_random).uniform(-1, 1, size=2) / SCALE
        o, r, term, _, _ = env.step(a)
        o2, r2, term2, _, _ = b.step(a, noise)
        if term or term2 or o[6:].any() or o2[6:].any():
            break
        err_obs = np.maximum(err_obs, np.abs(o - o2)[:6])
        err_rew = max(err_rew, abs(r - r2))
    return err_obs, err_rew


@pytest.mark.parametrize("policy", [0, 1, 2, 3, "random"])
def test_free_flight_matches_box2d(policy):
    errs = [flight_error(s, policy) for s in range(20)]
    obs = np.max([e[0] for e in errs], axis=0)
    rew = max(e[1] for e in errs)
    print(policy, "max obs error", obs.round(4), "max reward error", round(rew, 3))
    assert obs.max() < 0.1


def drop(speed):
    """Drop level onto the pad. Returns the final reward and resting height."""
    b = Lander()
    b.reset(seed=0)
    b.x, b.y, b.vx, b.vy, b.th, b.om = 10.0, 3.92 + COM, 0.0, -speed, 0.0, 0.0
    for _ in range(300):
        o, r, term, _, _ = b.step(0)
        if term:
            return r, o[1] * 6.6667 + 0.6


def test_landing_limit_matches_box2d():
    # Measured in Box2D with the legs extended: 2.0 m/s lands, 2.5 m/s crashes,
    # and a landed lander rests 0.59 above the helipad line.
    reward, height = drop(2.0)
    assert reward == 100.0 and abs(height - 0.59) < 0.02
    assert drop(2.5)[0] == -100.0
