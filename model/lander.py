"""LunarLander without Box2D, written so it can later become a hardware PE.

Same actions, observation, reward and episode rules as Gymnasium LunarLander-v3
(discrete, no wind). Free flight follows the same equations as Box2D. Ground
contact is an approximation: one rigid body on two force-limited leg springs.
"""
import math
import numpy as np

FPS, SCALE = 50, 30.0
DT = 1.0 / FPS
W, H = 600 / SCALE, 400 / SCALE
GRAVITY = -10.0
MAIN_POWER, SIDE_POWER = 13.0, 0.6
HELIPAD_Y = H / 4
LEG_DOWN = 18 / SCALE
MAX_STEPS = 1000

# Lander + both legs as one rigid body (measured from Box2D)
MASS, INERTIA = 4.958889, 0.912259
COM = 0.088738            # centre of mass above the body origin

# Contact model
BODY = [(x / SCALE, y / SCALE) for x, y in
        [(-14, 17), (-17, 0), (-17, -10), (17, -10), (17, 0), (14, 17)]]
LEGS = [(0.90, -0.64), (-0.90, -0.64)]   # leg 0 is on the +x side, as in Gymnasium
LEG_K, LEG_C, LEG_FMAX = 1600.0, 130.0, 50.0   # limit calibrated on Box2D drops
FRICTION = math.sqrt(0.1 * 0.2)
SUBSTEPS = 4
SLEEP_V, SLEEP_W, SLEEP_STEPS = 0.01, math.radians(2), 25


class Lander:
    def reset(self, seed=None):
        if seed is not None or not hasattr(self, "rng"):
            self.rng = np.random.default_rng(seed)
        h = self.rng.uniform(0, H / 2, size=12)
        h[3:8] = HELIPAD_Y
        self.ground = [0.33 * (h[i - 1] + h[i] + h[i + 1]) for i in range(11)]

        # Random starting push, applied to the lander body for one time step
        fx, fy = self.rng.uniform(-1000, 1000, size=2)
        self.x, self.y = W / 2, H + COM          # position of the centre of mass
        self.vx, self.vy = fx * DT / MASS, fy * DT / MASS
        self.th = 0.0
        self.om = -(0.101307 - COM) * fx * DT / INERTIA
        self.contact = [0.0, 0.0]
        self.prev_shaping = None
        self.still = self.steps = 0
        obs = self.step(0)[0]
        self.steps = 0
        return obs, {}

    def _ground(self, x):
        """Ground height and slope below x."""
        i = min(max(int(x / 2.0), 0), 9)
        slope = (self.ground[i + 1] - self.ground[i]) / 2.0
        return self.ground[i] + slope * (x - 2.0 * i), slope

    def _impulse(self, jx, jy, rx, ry):
        """Apply impulse J at offset r from the centre of mass."""
        self.vx += jx / MASS
        self.vy += jy / MASS
        self.om += (rx * jy - ry * jx) / INERTIA

    def _engines(self, action, noise):
        s, c = math.sin(self.th), math.cos(self.th)
        d0, d1 = noise
        ox0, oy0 = COM * s, -COM * c             # body origin relative to the COM
        if action == 2:
            a = 4 / SCALE + 2 * d0
            ox, oy = s * a - c * d1, -c * a - s * d1
            self._impulse(-ox * MAIN_POWER, -oy * MAIN_POWER, ox0 + ox, oy0 + oy)
        elif action in (1, 3):
            b = 3 * d1 + (action - 2) * 12 / SCALE
            ox, oy = s * d0 - c * b, -c * d0 - s * b
            self._impulse(-ox * SIDE_POWER, -oy * SIDE_POWER,
                          ox0 + ox - s * 17 / SCALE, oy0 + oy + c * 14 / SCALE)

    def _legs(self, dt):
        """Leg forces for one substep. Returns which legs touch the ground."""
        s, c = math.sin(self.th), math.cos(self.th)
        touch, forces = [0.0, 0.0], []
        for k, (lx, ly) in enumerate(LEGS):
            rx, ry = c * lx - s * (ly - COM), s * lx + c * (ly - COM)
            gy, slope = self._ground(self.x + rx)
            n = 1.0 / math.sqrt(1.0 + slope * slope)
            nx, ny = -slope * n, n                # ground normal
            depth = (gy - (self.y + ry)) * n
            if depth <= 0:
                continue
            touch[k] = 1.0
            px, py = self.vx - self.om * ry, self.vy + self.om * rx
            vn, vt = px * nx + py * ny, px * ny - py * nx
            fn = min(max(LEG_K * depth - LEG_C * vn, 0.0), LEG_FMAX)
            ft = -min(max(LEG_C * vt, -FRICTION * fn), FRICTION * fn)
            forces.append((fn * nx + ft * ny, fn * ny - ft * nx, rx, ry))
        for fx, fy, rx, ry in forces:
            self._impulse(fx * dt, fy * dt, rx, ry)
        return touch

    def _crashed(self):
        s, c = math.sin(self.th), math.cos(self.th)
        for bx, by in BODY:
            px = self.x + c * bx - s * (by - COM)
            py = self.y + s * bx + c * (by - COM)
            if py <= self._ground(px)[0]:
                return True
        return False

    def step(self, action, noise=None):
        if noise is None:
            noise = self.rng.uniform(-1, 1, size=2) / SCALE
        self._engines(action, noise)

        # Physics: update velocity first, then position (same order as Box2D)
        near = self.y < max(self.ground) + 1.6    # below this, contact is possible
        n = SUBSTEPS if near else 1
        dt, crash = DT / n, False
        self.contact = [0.0, 0.0]
        for _ in range(n):
            self.vy += GRAVITY * dt
            if near:
                self.contact = self._legs(dt)
            self.x += self.vx * dt
            self.y += self.vy * dt
            self.th += self.om * dt
            crash = crash or (near and self._crashed())

        x = self.x + COM * math.sin(self.th)      # back to the body origin
        y = self.y - COM * math.cos(self.th)
        obs = [(x - W / 2) / (W / 2),
               (y - (HELIPAD_Y + LEG_DOWN)) / (H / 2),
               self.vx * (W / 2) / FPS,
               self.vy * (H / 2) / FPS,
               self.th,
               20.0 * self.om / FPS,
               self.contact[0], self.contact[1]]

        # Reward: exactly the Gymnasium formula
        shaping = (-100 * math.sqrt(obs[0] ** 2 + obs[1] ** 2)
                   - 100 * math.sqrt(obs[2] ** 2 + obs[3] ** 2)
                   - 100 * abs(obs[4]) + 10 * obs[6] + 10 * obs[7])
        reward = 0.0 if self.prev_shaping is None else shaping - self.prev_shaping
        self.prev_shaping = shaping
        if action == 2:
            reward -= 0.30
        elif action in (1, 3):
            reward -= 0.03

        # Landed = not moving for 0.5 s (Box2D puts the body to sleep)
        slow = math.hypot(self.vx, self.vy) < SLEEP_V and abs(self.om) < SLEEP_W
        self.still = self.still + 1 if slow and any(self.contact) else 0
        terminated = False
        if crash or abs(obs[0]) >= 1.0:
            terminated, reward = True, -100.0
        elif self.still >= SLEEP_STEPS:
            terminated, reward = True, 100.0
        self.steps += 1
        return (np.array(obs, dtype=np.float32), reward, terminated,
                self.steps >= MAX_STEPS, {})
