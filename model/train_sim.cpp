// Fast DQN + physics simulator used to choose the optimizer and the training
// number formats before writing RTL. Same algorithm as model/dqn.py and the same
// physics as model/lander.py.
//
//   g++ -O3 -march=native -ffast-math -o train_sim model/train_sim.cpp
//   ./train_sim key=value ...
//
// Quantities are floats rounded and saturated to a fixed-point grid (float has a
// 24-bit mantissa, enough for the 16-bit values; master weights use double).
//   opt=adam|sgd  lr=  mom=  seed=  episodes=
//   q=0|1         quantize the forward and backward data paths
//   df= wf=       fraction bits of data and weights (16-bit words)
//   gf=           fraction bits of the back-propagated error (16-bit words)
//   mf=           fraction bits of the 32-bit master weights
//   rs=           reward scale (keeps Q values and errors small)
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
using namespace std;

static map<string, string> opts;
static double num(const char *k, double d) { return opts.count(k) ? atof(opts[k].c_str()) : d; }

// ---------------- Physics (model/lander.py) ----------------
struct Lander {
    static constexpr double SC = 30, DT = 0.02, HP = 400 / SC / 4, MASS = 4.958889, INER = 0.912259, COM = 0.088738;
    mt19937_64 rng;
    double g[11], x, y, vx, vy, th, om, c0, c1, prev; int still, steps; bool has;
    double uni(double a, double b) { return uniform_real_distribution<double>(a, b)(rng); }
    void imp(double jx, double jy, double rx, double ry) {
        vx += jx / MASS; vy += jy / MASS; om += (rx * jy - ry * jx) / INER;
    }
    double ground(double px, double *sl = nullptr) {
        int i = min(max(int(px / 2), 0), 9);
        double s = (g[i + 1] - g[i]) / 2; if (sl) *sl = s;
        return g[i] + s * (px - 2 * i);
    }
    void reset(float *o) {
        double h[12]; for (auto &v : h) v = uni(0, 400 / SC / 2);
        for (int i = 3; i < 8; i++) h[i] = HP;
        for (int i = 0; i < 11; i++) g[i] = 0.33 * (h[(i + 11) % 12] + h[i] + h[i + 1]);
        double fx = uni(-1000, 1000), fy = uni(-1000, 1000);
        x = 10; y = 400 / SC + COM; vx = fx * DT / MASS; vy = fy * DT / MASS; th = 0;
        om = -(0.101307 - COM) * fx * DT / INER; c0 = c1 = 0; has = false; still = 0;
        float r; bool t; step(0, o, r, t); steps = 0;
    }
    void legs(double dt) {
        double s = sin(th), c = cos(th), F[2][4]; int n = 0; c0 = c1 = 0;
        for (int k = 0; k < 2; k++) {
            double lx = k ? -0.9 : 0.9, ly = -0.64 - COM, rx = c * lx - s * ly, ry = s * lx + c * ly, sl;
            double gy = ground(x + rx, &sl), nn = 1 / sqrt(1 + sl * sl), nx = -sl * nn, ny = nn;
            double d = (gy - (y + ry)) * nn; if (d <= 0) continue;
            (k ? c1 : c0) = 1;
            double px = vx - om * ry, py = vy + om * rx, vn = px * nx + py * ny, vt = px * ny - py * nx;
            double fn = min(max(1600 * d - 130 * vn, 0.0), 50.0), mu = sqrt(0.02) * fn;
            double ft = -min(max(130 * vt, -mu), mu);
            F[n][0] = fn * nx + ft * ny; F[n][1] = fn * ny - ft * nx; F[n][2] = rx; F[n++][3] = ry;
        }
        for (int i = 0; i < n; i++) imp(F[i][0] * dt, F[i][1] * dt, F[i][2], F[i][3]);
    }
    bool crashed() {
        static const double B[6][2] = {{-14, 17}, {-17, 0}, {-17, -10}, {17, -10}, {17, 0}, {14, 17}};
        double s = sin(th), c = cos(th);
        for (auto &b : B) {
            double bx = b[0] / SC, by = b[1] / SC - COM;
            if (y + s * bx + c * by <= ground(x + c * bx - s * by)) return true;
        }
        return false;
    }
    // returns true on time-out
    bool step(int a, float *o, float &rew, bool &term) {
        double d0 = uni(-1, 1) / SC, d1 = uni(-1, 1) / SC, s = sin(th), c = cos(th), ox0 = COM * s, oy0 = -COM * c;
        if (a == 2) {
            double m = 4 / SC + 2 * d0, ox = s * m - c * d1, oy = -c * m - s * d1;
            imp(-ox * 13, -oy * 13, ox0 + ox, oy0 + oy);
        } else if (a) {
            double b = 3 * d1 + (a - 2) * 12 / SC, ox = s * d0 - c * b, oy = -c * d0 - s * b;
            imp(-ox * .6, -oy * .6, ox0 + ox - s * 17 / SC, oy0 + oy + c * 14 / SC);
        }
        bool near = y < *max_element(g, g + 11) + 1.6, crash = false; int n = near ? 4 : 1; double dt = DT / n;
        c0 = c1 = 0;
        for (int i = 0; i < n; i++) {
            vy -= 10 * dt; if (near) legs(dt);
            x += vx * dt; y += vy * dt; th += om * dt; crash = crash || (near && crashed());
        }
        double X = x + COM * sin(th), Y = y - COM * cos(th);
        double v[8] = {(X - 10) / 10, (Y - HP - .6) / (200 / SC), vx * 10 / 50, vy * (200 / SC) / 50, th, 20 * om / 50, c0, c1};
        for (int i = 0; i < 8; i++) o[i] = v[i];
        double sh = -100 * sqrt(v[0] * v[0] + v[1] * v[1]) - 100 * sqrt(v[2] * v[2] + v[3] * v[3]) - 100 * fabs(v[4]) + 10 * c0 + 10 * c1;
        rew = has ? sh - prev : 0; prev = sh; has = true;
        rew -= a == 2 ? .3 : a ? .03 : 0;
        still = hypot(vx, vy) < .01 && fabs(om) < 2 * M_PI / 180 && (c0 || c1) ? still + 1 : 0;
        term = false;
        if (crash || fabs(v[0]) >= 1) term = true, rew = -100; else if (still >= 25) term = true, rew = 100;
        return ++steps >= 1000;
    }
};

// ---------------- Network ----------------
static const int B = 64, L[4] = {8, 64, 64, 4};
static bool Q; static int DF, WF, GF, MF;
static inline float rnd(float v, float scale) {   // round and saturate to 16 bits
    float t = floorf(v * scale + 0.5f);
    return min(max(t, -32768.f), 32767.f) / scale;
}
struct Net {
    vector<float> w[3], b[3];                      // what the PEs see
    vector<double> mw[3], mb[3];                   // master copy
    void view() {
        for (int l = 0; l < 3; l++) {
            for (size_t i = 0; i < mw[l].size(); i++) w[l][i] = Q ? rnd(mw[l][i], 1 << WF) : mw[l][i];
            for (size_t i = 0; i < mb[l].size(); i++) b[l][i] = mb[l][i];
        }
    }
    void init(mt19937_64 &r) {
        for (int l = 0; l < 3; l++) {
            double k = 1 / sqrt(L[l]); uniform_real_distribution<double> u(-k, k);
            mw[l].resize(L[l] * L[l + 1]); mb[l].resize(L[l + 1]); w[l].resize(mw[l].size()); b[l].resize(L[l + 1]);
            for (auto &v : mw[l]) v = u(r); for (auto &v : mb[l]) v = u(r);
        }
        view();
    }
};
// h[0] input ... h[3] output, each N x L[l]
static void forward(const Net &n, int N, float (*h)[B * 64]) {
    for (int l = 0; l < 3; l++) for (int s = 0; s < N; s++) {
        const float *x = h[l] + s * L[l]; float *y = h[l + 1] + s * L[l + 1];
        for (int o = 0; o < L[l + 1]; o++) {
            float a = n.b[l][o]; const float *w = &n.w[l][o * L[l]];
            for (int i = 0; i < L[l]; i++) a += w[i] * x[i];
            y[o] = l == 2 ? a : max(Q ? rnd(a, 1 << DF) : a, 0.f);
        }
    }
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; i++) { char *e = strchr(argv[i], '='); if (e) opts[string(argv[i], e)] = e + 1; }
    Q = num("q", 0); DF = num("df", 10); WF = num("wf", 12); GF = num("gf", 12); MF = num("mf", 26);
    const bool sgd = opts["opt"] == "sgd"; const double lr = num("lr", sgd ? 1e-2 : 5e-4), mom = num("mom", .9);
    const double RS = num("rs", 1), TAU = num("tau", 1e-3), EPSA = num("eps", 1e-8); const float GAM = .99f;
    const int EP = num("episodes", 1000), CAP = 100000; const int seed = num("seed", 0);
    mt19937_64 rng(seed + 1000); Lander env; env.rng.seed(seed);
    Net net, tgt; net.init(rng); tgt = net;
    vector<double> m[3], v[3], mb[3], vb[3]; vector<float> gw[3], gb[3];
    for (int l = 0; l < 3; l++) {
        m[l].assign(net.mw[l].size(), 0); v[l] = m[l]; mb[l].assign(L[l + 1], 0); vb[l] = mb[l];
        gw[l].resize(m[l].size()); gb[l].resize(L[l + 1]);
    }
    vector<float> S(CAP * 8), S2(CAP * 8), R(CAP); vector<char> A(CAP), D(CAP);
    static float h[4][B * 64], t[4][B * 64], d[4][B * 64], one[4][B * 64];
    long cnt = 0, steps = 0, upd = 0; double eps = 1, b1t = 1, b2t = 1, mxE = 0, mxG = 0, mxW = 0, mxQ = 0;
    vector<double> rets; int solved = -1; const double MS = ldexp(1, MF);
    auto greedy = [&](const float *o) {
        for (int i = 0; i < 8; i++) one[0][i] = Q ? rnd(o[i], 1 << DF) : o[i];
        forward(net, 1, one); return int(max_element(one[3], one[3] + 4) - one[3]);
    };
    for (int ep = 1; ep <= EP; ep++) {
        float s[8], s2[8], r; bool term, end = false; double tot = 0; env.reset(s);
        while (!end) {
            int a = uniform_real_distribution<>(0, 1)(rng) < eps ? int(rng() % 4) : greedy(s);
            bool to = env.step(a, s2, r, term); int i = cnt++ % CAP;
            for (int k = 0; k < 8; k++) { S[i * 8 + k] = Q ? rnd(s[k], 1 << DF) : s[k]; S2[i * 8 + k] = Q ? rnd(s2[k], 1 << DF) : s2[k]; }
            A[i] = a; R[i] = r * RS; D[i] = term; tot += r; end = term || to; memcpy(s, s2, sizeof s); steps++;
            if (steps % 4 || cnt < B) continue;
            // ---- one training update ----
            upd++;
            int ix[B]; for (int j = 0; j < B; j++) {
                ix[j] = rng() % min<long>(cnt, CAP);
                memcpy(h[0] + j * 8, &S[ix[j] * 8], 32); memcpy(t[0] + j * 8, &S2[ix[j] * 8], 32);
            }
            forward(net, B, h); forward(tgt, B, t); memset(d[3], 0, sizeof d[3]);
            for (int j = 0; j < B; j++) {
                float mx = *max_element(t[3] + j * 4, t[3] + j * 4 + 4);
                float e = h[3][j * 4 + A[ix[j]]] - (R[ix[j]] + (D[ix[j]] ? 0 : GAM * mx));
                mxE = max(mxE, (double)fabs(e)); mxQ = max(mxQ, (double)fabs(mx));
                d[3][j * 4 + A[ix[j]]] = Q ? rnd(e, 1 << DF) : e;   // the factor 2/B is applied in the update
            }
            for (int l = 2; l >= 0; l--) {
                int I = L[l], O = L[l + 1]; fill(gw[l].begin(), gw[l].end(), 0); fill(gb[l].begin(), gb[l].end(), 0);
                memset(d[l], 0, sizeof d[l]);
                for (int j = 0; j < B; j++) for (int o = 0; o < O; o++) {
                    float e = d[l + 1][j * O + o]; if (e == 0) continue;
                    gb[l][o] += e; float *g = &gw[l][o * I], *x = h[l] + j * I, *p = d[l] + j * I; const float *w = &net.w[l][o * I];
                    for (int i = 0; i < I; i++) g[i] += e * x[i];
                    if (l) for (int i = 0; i < I; i++) p[i] += e * w[i];
                }
                if (l) for (int k = 0; k < B * I; k++) d[l][k] = h[l][k] > 0 ? (Q ? rnd(d[l][k], 1 << GF) : d[l][k]) : 0;
            }
            b1t *= .9; b2t *= .999;
            double a1 = 1 / (1 - b1t), a2 = 1 / (1 - b2t);
            auto apply = [&](vector<double> &p, vector<float> &g, vector<double> &m, vector<double> &v) {
                for (size_t i = 0; i < p.size(); i++) {
                    double gr = g[i] * (2.0 / B), st; mxG = max(mxG, fabs(gr));
                    if (sgd) { m[i] = mom * m[i] + gr; st = lr * m[i]; }
                    else { m[i] += .1 * (gr - m[i]); v[i] += .001 * (gr * gr - v[i]); st = lr * m[i] * a1 / (sqrt(v[i] * a2) + EPSA); }
                    p[i] -= st;
                    if (Q) p[i] = min(max(floor(p[i] * MS + .5) / MS, -8.), 8 - 1 / MS);
                    mxW = max(mxW, fabs(p[i]));
                }
            };
            for (int l = 0; l < 3; l++) { apply(net.mw[l], gw[l], m[l], v[l]); apply(net.mb[l], gb[l], mb[l], vb[l]); }
            for (int l = 0; l < 3; l++) {
                auto mix = [&](vector<double> &a, vector<double> &b) { for (size_t i = 0; i < a.size(); i++) { a[i] += TAU * (b[i] - a[i]); if (Q) a[i] = floor(a[i] * MS + .5) / MS; } };
                mix(tgt.mw[l], net.mw[l]); mix(tgt.mb[l], net.mb[l]);
            }
            net.view(); tgt.view();
        }
        eps = max(.01, eps * .995); rets.push_back(tot);
        int n = min<int>(100, rets.size()); double av = 0; for (int k = 0; k < n; k++) av += rets[rets.size() - 1 - k] / n;
        if (solved < 0 && n == 100 && av >= 200) solved = ep;
    }
    double last = 0; for (int k = 0; k < 100; k++) last += rets[EP - 1 - k] / 100;
    double sum = 0, ok = 0; const int NE = 200; env.rng.seed(999);
    for (int e = 0; e < NE; e++) {
        float s[8], r; bool term, end = false; double tot = 0; env.reset(s);
        while (!end) { int a = greedy(s); bool to = env.step(a, s, r, term); tot += r; end = term || to; }
        sum += tot / NE; ok += (tot >= 200) / (double)NE;
    }
    for (int i = 1; i < argc; i++) printf("%s ", argv[i]);
    printf("| solved@%d last100 %.0f | eval %.0f ok %.0f%% | steps %ld upd %ld | max err %.1f Q %.1f grad %.1f w %.2f\n",
           solved, last, sum, ok * 100, steps, upd, mxE, mxQ, mxG, mxW);
}
