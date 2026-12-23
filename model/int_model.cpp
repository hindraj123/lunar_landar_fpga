// Integer-only reference model of the complete training loop (physics, acting,
// replay, SGD, target network). The RTL has to reproduce this bit for bit.
//
//   g++ -O3 -march=native -o int_model model/int_model.cpp
//   ./int_model seed=0 [episodes=1000] [clip=4096] [eps=65536] [out=weights.txt] [log=returns.txt] [cap=131072]
//   ./int_model vec=1 npe=32     test vectors for rtl/opt_lane.v, rtl/optimizer.v and (npe=32) rtl/dnn_engine.v
//
// Formats (fraction bits): physics 32-bit F=20; data 16-bit 10; weights 16-bit 12;
// master weights, biases, target 32-bit 28; momentum 32-bit 24; hidden error 16-bit 12.
// Rewards are divided by 32. Learning rate 1/32, momentum 7/8, tau 1/1024.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
using namespace std;
typedef int32_t i32; typedef int64_t i64; typedef uint32_t u32; typedef uint64_t u64;

// ---------------- Arithmetic available in hardware ----------------
static const int F = 20;
static constexpr i32 fx(double v) { return i32(v * (1 << F) + (v < 0 ? -.5 : .5)); }
static inline i32 mul(i32 a, i32 b) { return i32(((i64)a * b + (1 << (F - 1))) >> F); }
// CORDIC, circular, 20 iterations, one per clock in rtl/cordic.v. Angles in radians
// (Q.20), |theta| <= 3 pi. Rotation mode gives sin and cos; vectoring mode gives the
// magnitude sqrt(a^2 + b^2). The iterations keep 6 guard bits (FI = 26) and round
// once at the output. Constants: PI, PI/2, 2 PI, 1/K and atan(2^-i) in Q.26,
// K = prod sqrt(1 + 4^-i). Shifts round down (arithmetic), as in the hardware.
static const int CN = 20, GB = 6, FI = F + GB;
static const i64 PI_I = 210828714, HALF_I = 105414357, TWO_PI_I = 421657428, INVK_I = 40752055;
static const i32 PI_F = 3294199, HALF_F = 1647099;   // PI and PI/2 in Q.20 (inputs)
static const i64 ATAN_I[CN] = {52707179, 31114864, 16440240, 8345322, 4188855, 2096470, 1048491, 524277,
                               262143, 131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512, 256, 128};
static long cordic_range = 0;                      // inputs outside the range (must stay 0)
static void sincos_cordic(i32 th, i32 &s, i32 &c) {
    if (th > 3 * PI_F || th < -3 * PI_F) cordic_range++;
    i64 t = (i64)th << GB;
    if (t > PI_I) t -= TWO_PI_I; else if (t < -PI_I) t += TWO_PI_I;     // into (-PI, PI]
    bool flip = false;                                                    // fold into [-PI/2, PI/2]
    if (t > HALF_I) { t -= PI_I; flip = true; } else if (t < -HALF_I) { t += PI_I; flip = true; }
    i64 x = INVK_I, y = 0, z = t;
    for (int i = 0; i < CN; i++) {
        bool pos = z >= 0;
        i64 nx = pos ? x - (y >> i) : x + (y >> i), ny = pos ? y + (x >> i) : y - (x >> i);
        z = pos ? z - ATAN_I[i] : z + ATAN_I[i]; x = nx; y = ny;
    }
    i64 xr = flip ? -x : x, yr = flip ? -y : y;
    c = i32((xr + (1 << (GB - 1))) >> GB); s = i32((yr + (1 << (GB - 1))) >> GB);
}
static i32 hyp(i32 a, i32 b) {                     // sqrt(a^2 + b^2)
    if (a < -(1 << 28) || a >= (1 << 28) || b < -(1 << 28) || b >= (1 << 28)) cordic_range++;
    i64 x = (a < 0 ? -(i64)a : a) << GB, y = (b < 0 ? -(i64)b : b) << GB;
    for (int i = 0; i < CN; i++) {
        bool pos = y < 0;
        i64 nx = pos ? x - (y >> i) : x + (y >> i), ny = pos ? y + (x >> i) : y - (x >> i);
        x = nx; y = ny;
    }
    return i32((x * INVK_I + (1ll << 31)) >> (2 * FI - F));   // x = K * magnitude (Q.26); Q.26 x Q.26 -> Q.20, rounded
}
static i32 recip(i32 a) { return i32((1ull << (2 * F)) / (u32)a); }
static inline i64 rsh(i64 v, int s) { return (v + (1ll << (s - 1))) >> s; }
static inline i32 sat(i64 v, i64 hi) { return i32(v > hi ? hi : v < -hi - 1 ? -hi - 1 : v); }
static i32 isin(i32 th, bool cosine) { i32 s, c; sincos_cordic(th, s, c); return cosine ? c : s; }
struct Rng { u32 s; u32 next() { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; } };  // xorshift32
static i32 pm1(Rng &r) { return i32(r.next()) >> (31 - F); }   // uniform in [-1, 1)

// ---------------- Physics ----------------
struct Lander {
    Rng *rng; i32 g[11], sl[10], nn[10], gmax, x, y, vx, vy, th, om, prev; int c0, c1, still, steps; bool has;
    static constexpr double SC = 30, DT = .02, MASS = 4.958889, INER = .912259, COM = .088738;
    static constexpr i32 HP = fx(400. / 120);
    void imp(i32 jx, i32 jy, i32 rx, i32 ry) {
        vx += mul(jx, fx(1 / MASS)); vy += mul(jy, fx(1 / MASS));
        om += mul(mul(rx, jy) - mul(ry, jx), fx(1 / INER));
    }
    int seg(i32 px) { return min(max(px >> (F + 1), 0), 9); }
    i32 ground(i32 px, int i) { return g[i] + mul(sl[i], px - (i << (F + 1))); }
    void reset(i32 *o) {
        i32 h[12]; for (auto &v : h) v = mul(i32(rng->next() >> (32 - F)), fx(20. / 3));
        for (int i = 3; i < 8; i++) h[i] = HP;
        gmax = 0;
        for (int i = 0; i < 11; i++) { g[i] = mul(h[i ? i - 1 : 11] + h[i] + h[i + 1], fx(.33)); gmax = max(gmax, g[i]); }
        for (int i = 0; i < 10; i++) { sl[i] = (g[i + 1] - g[i]) >> 1; nn[i] = recip(hyp(1 << F, sl[i])); }
        i32 fxr = pm1(*rng), fyr = pm1(*rng);
        x = fx(10); y = fx(400 / SC + COM); vx = mul(fxr, fx(1000 * DT / MASS)); vy = mul(fyr, fx(1000 * DT / MASS));
        th = 0; om = mul(fxr, fx(-(0.101307 - COM) * 1000 * DT / INER)); has = false; still = 0;
        i32 r; bool t; step(0, o, r, t); steps = 0;
    }
    bool step(int a, i32 *o, i32 &rew, bool &term) {
        const i32 COMF = fx(COM);
        i32 d0 = mul(pm1(*rng), fx(1 / SC)), d1 = mul(pm1(*rng), fx(1 / SC)), s = isin(th, 0), c = isin(th, 1);
        i32 ox0 = mul(COMF, s), oy0 = -mul(COMF, c);
        if (a == 2) {
            i32 m = fx(4 / SC) + 2 * d0, ox = mul(s, m) - mul(c, d1), oy = -mul(c, m) - mul(s, d1);
            imp(-13 * ox, -13 * oy, ox0 + ox, oy0 + oy);
        } else if (a) {
            i32 b = 3 * d1 + (a == 3 ? fx(12 / SC) : -fx(12 / SC)), ox = mul(s, d0) - mul(c, b), oy = -mul(c, d0) - mul(s, b);
            imp(-mul(ox, fx(.6)), -mul(oy, fx(.6)), ox0 + ox - mul(s, fx(17 / SC)), oy0 + oy + mul(c, fx(14 / SC)));
        }
        bool near = y < gmax + fx(1.6), crash = false; i32 dt = near ? fx(DT / 4) : fx(DT); c0 = c1 = 0;
        for (int n = near ? 4 : 1; n; n--) {
            vy -= 10 * dt;
            if (near) {
                s = isin(th, 0); c = isin(th, 1); i32 J[2][4]; int hit[2] = {0, 0};
                for (int k = 0; k < 2; k++) {
                    i32 lx = k ? fx(-.9) : fx(.9), ly = fx(-.64 - COM), rx = mul(c, lx) - mul(s, ly), ry = mul(s, lx) + mul(c, ly);
                    int i = seg(x + rx); i32 d = mul(ground(x + rx, i) - (y + ry), nn[i]); if (d <= 0) continue;
                    hit[k] = 1; i32 nx = -mul(sl[i], nn[i]), ny = nn[i], px = vx - mul(om, ry), py = vy + mul(om, rx);
                    i32 vn = mul(px, nx) + mul(py, ny), vt = mul(px, ny) - mul(py, nx);
                    i32 fn = min(max(1600 * min(d, fx(1)) - 130 * vn, 0), fx(50)), mu = mul(fn, fx(.1414213562));
                    i32 ft = -min(max(130 * vt, -mu), mu);
                    J[k][0] = mul(mul(fn, nx) + mul(ft, ny), dt); J[k][1] = mul(mul(fn, ny) - mul(ft, nx), dt); J[k][2] = rx; J[k][3] = ry;
                }
                for (int k = 0; k < 2; k++) if (hit[k]) imp(J[k][0], J[k][1], J[k][2], J[k][3]);
                c0 = hit[0]; c1 = hit[1];
            }
            x += mul(vx, dt); y += mul(vy, dt); th += mul(om, dt);
            if (near) {
                static const double BD[6][2] = {{-14, 17}, {-17, 0}, {-17, -10}, {17, -10}, {17, 0}, {14, 17}};
                s = isin(th, 0); c = isin(th, 1);
                for (auto &b : BD) {
                    i32 bx = fx(b[0] / SC), by = fx(b[1] / SC - COM), px = x + mul(c, bx) - mul(s, by);
                    if (y + mul(s, bx) + mul(c, by) <= ground(px, seg(px))) crash = true;
                }
            }
        }
        i32 X = x + mul(COMF, isin(th, 0)), Y = y - mul(COMF, isin(th, 1));
        i32 v[6] = {mul(X - fx(10), fx(.1)), mul(Y - HP - fx(.6), fx(.15)), mul(vx, fx(.2)), mul(vy, fx(20. / 150)), th, mul(om, fx(.4))};
        for (int i = 0; i < 6; i++) o[i] = sat(rsh(v[i], F - 10), 32767);
        o[6] = c0 << 10; o[7] = c1 << 10;
        i32 sh = -100 * (hyp(v[0], v[1]) + hyp(v[2], v[3]) + abs(v[4])) + fx(10) * (c0 + c1);
        rew = has ? sh - prev : 0; prev = sh; has = true;
        rew -= a == 2 ? fx(.3) : a ? fx(.03) : 0;
        still = hyp(vx, vy) < fx(.01) && abs(om) < fx(.034906585) && (c0 || c1) ? still + 1 : 0;
        term = false;
        if (crash || abs(v[0]) >= fx(1)) term = true, rew = fx(-100); else if (still >= 25) term = true, rew = fx(100);
        return ++steps >= 1000;
    }
};

// ---------------- Network ----------------
#ifndef HIDDEN
#define HIDDEN 64                                  // tb/accel_loop.cpp also uses smaller networks
#endif
static const int B = 64, L[4] = {8, HIDDEN, HIDDEN, 4};
struct Net { vector<i32> mw[3], mb[3], w[3];       // master copies, 16-bit view
    void view() { for (int l = 0; l < 3; l++) for (size_t i = 0; i < w[l].size(); i++) w[l][i] = sat(rsh(mw[l][i], 16), 32767); } };
static i64 out[B * 4];                             // Q values, 22 fraction bits
static void forward(const Net &n, int N, i32 (*h)[B * 64]) {
    for (int l = 0; l < 3; l++) for (int s = 0; s < N; s++) {
        const i32 *x = h[l] + s * L[l];
        for (int o = 0; o < L[l + 1]; o++) {
            i64 a = n.mb[l][o] >> 6; const i32 *w = &n.w[l][o * L[l]];
            for (int i = 0; i < L[l]; i++) a += (i64)w[i] * x[i];
            if (l == 2) out[s * 4 + o] = a; else h[l + 1][s * L[l + 1] + o] = max(sat(rsh(a, 12), 32767), 0);
        }
    }
}
static void init_net(Net &net, Rng &rng) {
    for (int l = 0; l < 3; l++) {
        i32 k = i32((1 << 28) / sqrt(L[l]));
        auto init = [&](vector<i32> &v, int n) { v.resize(n); for (auto &p : v) p = i32(((i64)i32(rng.next()) * k) >> 31); };
        init(net.mw[l], L[l] * L[l + 1]); init(net.mb[l], L[l + 1]); net.w[l].resize(net.mw[l].size());
    }
}
static int argmax(const i64 *q) { return int(max_element(q, q + 4) - q); }

struct Sample { i32 s[8], s2[8], r; int a; bool done; };

// ---------------- Optimizer (rtl/opt_lane.v) ----------------
// g: gradient summed over the batch; the shift takes it to 24 fraction bits, including the factor 2/64
static bool opt_step(i32 &p, i32 &mo, i32 &t, i64 g, bool out_layer) {   // returns true if the momentum saturated
    i64 v = (i64)mo - rsh(mo, 3) + rsh(g, out_layer ? 1 : 3); mo = sat(v, INT32_MAX);
    p = sat((i64)p - rsh(mo, 1), INT32_MAX);
    t += i32(rsh((i64)p - t, 10));
    return mo != v;
}
// Test vectors: LANE single updates; UNIT the first updates of a training run, laid out for npe PEs
struct Vectors {
    static const int UPDATES = 4, REAL_AT = 20000;     // real lane cases come from this update
    static const int ENGINE = 5;                       // engine updates after it: 3 real batches, then 2 synthetic ones
    int npe; FILE *lane, *unit, *engine = nullptr; i64 n = 0; vector<Sample> fake; vector<i64> g[3];
    static FILE *open(string p) { FILE *f = fopen(p.c_str(), "w"); if (!f) { perror(p.c_str()); exit(1); } return f; }
    Vectors(int npe) : npe(npe), lane(open("tb/vectors/opt_lane.txt")), unit(open("tb/vectors/opt_npe" + to_string(npe) + ".txt")) {
        for (int l = 0; l < 3; l++) g[l].resize((L[l] + 1) * L[l + 1]);
    }
    // calls fn(layer, address, first neuron, input index or -1 for the bias)
    template <class T> void rows(T fn) {
        int wa = 0, ba = 0; for (int l = 0; l < 3; l++) for (int o = 0; o < L[l + 1]; o += npe) { wa += L[l]; ba++; }
        for (int l = 2, W = wa; l >= 0; l--) {           // the order the backward pass produces them
            int np = (L[l + 1] + npe - 1) / npe; wa -= np * L[l]; ba -= np;
            for (int p = 0; p < np; p++) { for (int i = 0; i < L[l]; i++) fn(l, wa + p * L[l] + i, p * npe, i); fn(l, W + ba + p, p * npe, -1); }
        }
    }
    static i32 at(const vector<i32> *w, const vector<i32> *b, int l, int o, int i) { return i < 0 ? b[l][o] : w[l][o * L[l] + i]; }
    void state(FILE *f, const Net &n, const Net &t, const vector<i32> *m, const vector<i32> *mb) {
        fprintf(f, "%d\n", 72 * 64 + 4 * 64 + 132);
        rows([&](int l, int a, int first, int i) { for (int k = 0; k < min(npe, L[l + 1]); k++) { int o = first + k;
            fprintf(f, "%d %d %d %d %d\n", k, a, at(n.mw, n.mb, l, o, i), at(m, mb, l, o, i), at(t.mw, t.mb, l, o, i)); } });
    }
    void lane_case(bool ol, i64 g, i32 p, i32 mo, i32 t) {
        fprintf(lane, "%d %lld %d %d %d", ol, (long long)g, p, mo, t); opt_step(p, mo, t, g, ol);
        fprintf(lane, " %d %d %d %d %d\n", p, mo, t, sat(rsh(p, 16), 32767), sat(rsh(t, 16), 32767));
    }
    // Batch of random samples; every value uses up to `bits` bits
    void random_batch(Rng &r, int bits) {
        fake.resize(B); auto any = [&] { return i32(r.next()) >> (32 - bits) >> (r.next() % 6); };
        for (auto &e : fake) { for (int i = 0; i < 8; i++) e.s[i] = any(), e.s2[i] = any(); e.r = any(); e.a = r.next() >> 30; e.done = r.next() >> 31; }
    }
    void synthetic(Rng r) {                             // all magnitudes, up to the full range of every input
        auto any = [&](int bits) { i64 v = i64((u64)r.next() << 32 | r.next()) >> (64 - bits); return v >> (r.next() % bits); };
        for (int k = 0; k < 5000; k++) { bool ol = r.next() >> 31; i64 g = any(48); i32 p = i32(any(32)), mo = i32(any(32)); lane_case(ol, g, p, mo, i32(any(32))); }
        const i32 E[] = {INT32_MIN, INT32_MIN + 1, -1, 0, 1, INT32_MAX - 1, INT32_MAX};
        const i64 G[] = {-(1ll << 47), -5, -4, -1, 0, 1, 3, 4, (1ll << 47) - 1};
        for (int ol = 0; ol < 2; ol++) for (i64 g : G) for (i32 p : E) for (i32 mo : E) for (i32 t : E) lane_case(ol, g, p, mo, t);
    }
};

int main(int argc, char **argv) {
    map<string, string> op; for (int i = 1; i < argc; i++) if (char *e = strchr(argv[i], '=')) op[string(argv[i], e)] = e + 1;
    auto num = [&](const char *k, int d) { return op.count(k) ? atoi(op[k].c_str()) : d; };
    const int EP = num("episodes", 1000), CLIP = num("clip", 4096), CAP = num("cap", 1 << 17);
    if (op.count("cordic")) {                      // test vectors for rtl/cordic.v and their error
        FILE *f = fopen("tb/vectors/cordic.txt", "w"); Rng r{0xC0D1Cu};
        auto unif = [&](i32 m) { return i32(r.next() % (2u * m)) - m; };                   // uniform in [-m, m)
        double es = 0, ec = 0, eh = 0; int n = 0;
        auto rot = [&](i32 th) {
            i32 s, c; sincos_cordic(th, s, c); double v = th / double(1 << F);
            es = max(es, fabs(s / double(1 << F) - sin(v))); ec = max(ec, fabs(c / double(1 << F) - cos(v)));
            fprintf(f, "0 %d 0 %d %d\n", th, c, s); n++;
        };
        auto vec = [&](i32 a, i32 b) {
            i32 h = hyp(a, b); double v = hypot(a / double(1 << F), b / double(1 << F));
            eh = max(eh, fabs(h / double(1 << F) - v)); fprintf(f, "1 %d %d %d 0\n", a, b, h); n++;
        };
        const i32 TH[] = {0, 1, -1, PI_F, -PI_F, HALF_F, -HALF_F, HALF_F + 1, -HALF_F - 1, PI_F + 1, -PI_F - 1, 3 * PI_F, -3 * PI_F};
        for (i32 th : TH) rot(th);
        for (int k = 0; k < 20000; k++) rot(unif(3 * PI_F));
        const i32 V[] = {0, 1, -1, (1 << 28) - 1, -(1 << 28)};
        for (i32 a : V) for (i32 b : V) vec(a, b);
        for (int k = 0; k < 20000; k++) { i32 ma = 1 << (1 + r.next() % 27), mb2 = 1 << (1 + r.next() % 27); vec(unif(ma), unif(mb2)); }
        fclose(f);
        printf("cordic: %d cases, max error sin %.2e cos %.2e magnitude %.2e (LSB %.2e), range violations %ld\n",
               n, es, ec, eh, 1.0 / (1 << F), cordic_range);
        return 0;
    }
    Rng rng{0x9E3779B9u * u32(num("seed", 0) + 1)}; if (!rng.s) rng.s = 1;
    Lander env; env.rng = &rng; Net net, tgt; vector<i32> m[3], mb[3];
    init_net(net, rng);
    for (int l = 0; l < 3; l++) { m[l].assign(net.mw[l].size(), 0); mb[l].assign(L[l + 1], 0); }
    net.view(); tgt = net;
    Vectors *vec = op.count("vec") ? new Vectors(num("npe", 32)) : nullptr;
    if (vec) { vec->state(vec->unit, net, tgt, m, mb); int nr = 0; vec->rows([&](int, int, int, int) { nr++; }); fprintf(vec->unit, "%d %d\n", Vectors::UPDATES, nr); }
    vector<Sample> mem(CAP); static i32 h[4][B * 64], t[4][B * 64], d[4][B * 64], one[4][B * 64]; static i64 qo[B * 4];
    vector<i64> gw(64 * 64), gb(64); i64 cnt = 0, steps = 0, nclip = 0, msat = 0; u32 eps = num("eps", 65536); vector<double> rets; int solved = -1;
    auto greedy = [&](const i32 *o) { copy(o, o + 8, one[0]); forward(net, 1, one); return argmax(out); };
    FILE *lg = op.count("log") ? fopen(op["log"].c_str(), "w") : nullptr;   // return of every episode, Q.20
    for (int ep = 1; ep <= EP; ep++) {
        i32 s[8], s2[8], r; bool term, end = false; i64 tot = 0; env.reset(s);
        while (!end) {
            u32 u = rng.next(); int a = (u & 0xffff) < eps ? int(u >> 30) : greedy(s);
            bool to = env.step(a, s2, r, term); Sample &e = mem[cnt++ % CAP];
            copy(s, s + 8, e.s); copy(s2, s2 + 8, e.s2); e.r = sat(rsh(r, 15), 32767); e.a = a; e.done = term;
            tot += r; end = term || to; copy(s2, s2 + 8, s); steps++;
            if (steps % 4 || cnt < B) continue;
            const Sample *bt[B]; u32 n = u32(min<i64>(cnt, CAP));
            if (vec && vec->n > Vectors::REAL_AT + 3) vec->random_batch(rng, vec->n == Vectors::REAL_AT + 5 ? 16 : 13);
            for (int j = 0; j < B; j++) { bt[j] = &mem[((u64)rng.next() * n) >> 32]; if (vec && vec->fake.size()) bt[j] = &vec->fake[j]; copy(bt[j]->s, bt[j]->s + 8, h[0] + j * 8); copy(bt[j]->s2, bt[j]->s2 + 8, t[0] + j * 8); }
            forward(net, B, h); memcpy(qo, out, sizeof out); forward(tgt, B, t); memset(d[3], 0, sizeof d[3]);
            for (int j = 0; j < B; j++) {
                i64 mx = out[j * 4 + argmax(out + j * 4)], y = ((i64)bt[j]->r << 12) + (bt[j]->done ? 0 : mx - (mx >> 7) - (mx >> 9));   // gamma 0.9902
                i64 er = rsh(qo[j * 4 + bt[j]->a] - y, 12); if (llabs(er) >= CLIP) nclip++;
                d[3][j * 4 + bt[j]->a] = i32(min<i64>(max<i64>(er, -CLIP), CLIP));
            }
            for (int l = 2; l >= 0; l--) {
                int I = L[l], O = L[l + 1]; fill(gw.begin(), gw.end(), 0); fill(gb.begin(), gb.end(), 0); static i64 bp[B * 64]; memset(bp, 0, sizeof bp);
                for (int j = 0; j < B; j++) for (int o = 0; o < O; o++) {
                    i32 e = d[l + 1][j * O + o]; if (!e) continue; gb[o] += (i64)e << 10;
                    i64 *g = &gw[o * I], *p = bp + j * I; const i32 *x = h[l] + j * I, *w = &net.w[l][o * I];
                    for (int i = 0; i < I; i++) g[i] += (i64)e * x[i];
                    if (l) for (int i = 0; i < I; i++) p[i] += (i64)e * w[i];
                }
                if (l) for (int k = 0; k < B * I; k++) d[l][k] = h[l][k] > 0 ? sat(rsh(bp[k], l == 2 ? 10 : 12), 32767) : 0;
                if (vec) { copy(gw.begin(), gw.begin() + I * O, vec->g[l].begin()); copy(gb.begin(), gb.begin() + O, vec->g[l].begin() + I * O); }
                if (vec && vec->n == Vectors::REAL_AT) {
                    for (int k = 0; k < I * O; k++) vec->lane_case(l == 2, gw[k], net.mw[l][k], m[l][k], tgt.mw[l][k]);
                    for (int k = 0; k < O; k++) vec->lane_case(l == 2, gb[k], net.mb[l][k], mb[l][k], tgt.mb[l][k]);
                }
                for (int k = 0; k < I * O; k++) msat += opt_step(net.mw[l][k], m[l][k], tgt.mw[l][k], gw[k], l == 2);
                for (int k = 0; k < O; k++) msat += opt_step(net.mb[l][k], mb[l][k], tgt.mb[l][k], gb[k], l == 2);
            }
            net.view(); tgt.view();
            if (vec) {
                if (vec->n < Vectors::UPDATES) vec->rows([&](int l, int a, int first, int i) {
                    int lanes = min(vec->npe, L[l + 1]); fprintf(vec->unit, "%d %d %d\n", l == 2, a, lanes);
                    for (int k = 0; k < lanes; k++) { int o = first + k, j = o * L[l] + i;
                        fprintf(vec->unit, "%lld %d %d\n", (long long)vec->g[l][i < 0 ? L[l] * L[l + 1] + o : j],
                                i < 0 ? net.mb[l][o] >> 6 : net.w[l][j], i < 0 ? tgt.mb[l][o] >> 6 : tgt.w[l][j]); }
                });
                if (++vec->n == Vectors::UPDATES) { vec->state(vec->unit, net, tgt, m, mb); fclose(vec->unit); }
                if (vec->n == Vectors::REAL_AT + 1) {
                    vec->synthetic(rng); fclose(vec->lane); if (vec->npe != 32) return 0;
                    // Engine test: restart from these weights as the hardware does after loading them
                    for (int l = 0; l < 3; l++) { fill(m[l].begin(), m[l].end(), 0); fill(mb[l].begin(), mb[l].end(), 0); }
                    tgt = net; vec->engine = Vectors::open("tb/vectors/dnn_engine.txt");
                    vec->state(vec->engine, net, tgt, m, mb); fprintf(vec->engine, "%d\n", Vectors::ENGINE);
                } else if (vec->engine) {              // batch, state after it, then 20 acting cases
                    FILE *f = vec->engine;
                    for (int j = 0; j < B; j++) {
                        for (int i = 0; i < 8; i++) fprintf(f, "%d ", bt[j]->s[i]);
                        for (int i = 0; i < 8; i++) fprintf(f, "%d ", bt[j]->s2[i]);
                        fprintf(f, "%d %d %d\n", bt[j]->r, bt[j]->a, bt[j]->done);
                    }
                    vec->state(f, net, tgt, m, mb);
                    for (int j = 0; j < 20; j++) {
                        int a = greedy(bt[j]->s2); for (int i = 0; i < 8; i++) fprintf(f, "%d ", bt[j]->s2[i]);
                        fprintf(f, "%lld %lld %lld %lld %d\n", (long long)out[0], (long long)out[1], (long long)out[2], (long long)out[3], a);
                    }
                    int hs = 0, ds = 0; for (int l = 1; l < 3; l++) for (int k = 0; k < B * 64; k++) { hs += h[l][k] == 32767; ds += abs(d[l][k]) >= 32767; }
                    printf("engine update: clipped errors so far %lld, saturated activations %d, saturated errors %d, momentum sat %lld\n", (long long)nclip, hs, ds, (long long)msat);
                    const int first = Vectors::REAL_AT + 1 + Vectors::ENGINE;
                    if (vec->n == first) {             // second file: weights 4 times larger, 3 synthetic batches
                        fclose(f);
                        for (int l = 0; l < 3; l++) {
                            for (auto &v : net.mw[l]) v = sat((i64)v * 4, INT32_MAX); for (auto &v : net.mb[l]) v = sat((i64)v * 4, INT32_MAX);
                            fill(m[l].begin(), m[l].end(), 0); fill(mb[l].begin(), mb[l].end(), 0);
                        }
                        net.view(); tgt = net; vec->engine = Vectors::open("tb/vectors/dnn_engine_big.txt");
                        vec->state(vec->engine, net, tgt, m, mb); fprintf(vec->engine, "3\n");
                    } else if (vec->n == first + 3) { fclose(f); return 0; }
                }
            }
        }
        if (lg) fprintf(lg, "%lld\n", (long long)tot);
        eps = max(655u, eps - ((eps * 41) >> 13)); rets.push_back(tot / double(1 << F));
        if (rets.size() >= 100 && solved < 0) { double v = 0; for (int k = 0; k < 100; k++) v += rets[rets.size() - 1 - k] / 100; if (v >= 200) solved = ep; }
    }
    if (lg) fclose(lg);
    double last = 0; int nl = min(EP, 100); for (int k = 0; k < nl; k++) last += rets[EP - 1 - k] / nl;
    double sum = 0; int ok = 0; const int NE = 200; rng.s = 12345;
    for (int e = 0; e < NE; e++) {
        i32 s[8], r; bool term, end = false; i64 tot = 0; env.reset(s);
        while (!end) { int a = greedy(s); bool to = env.step(a, s, r, term); tot += r; end = term || to; }
        double v = tot / double(1 << F); sum += v / NE; ok += v >= 200;
    }
    for (int i = 1; i < argc; i++) printf("%s ", argv[i]);
    printf("| solved@%d last100 %.0f | eval %.0f ok %.0f%% | steps %lld | clipped %.3f%% momentum sat %lld | cordic range violations %ld\n", solved, last, sum, ok * 100. / NE,
           (long long)steps, 100. * nclip / max<double>(1, steps / 4 * B), (long long)msat, cordic_range);
    if (op.count("out")) { FILE *f = fopen(op["out"].c_str(), "w"); for (int l = 0; l < 3; l++) { for (i32 v : net.w[l]) fprintf(f, "%d\n", v); for (i32 v : net.mb[l]) fprintf(f, "%d\n", v); } fclose(f); }
    return 0;
}
