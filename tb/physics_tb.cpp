// Testbench for rtl/physics.v: plays episodes with the integer model and the RTL
// side by side and compares every output of every step and the random generator.
//
//   verilator --cc --exe --build -O3 -Wno-fatal -Wno-lint -CFLAGS -O3 --top-module physics -Mdir <dir> \
//     $PWD/rtl/{physics,physics_rom,cordic}.v $PWD/tb/physics_tb.cpp && <dir>/Vphysics [seed] [episodes]
#include "Vphysics.h"
#include "verilated.h"
#define main model_main
#include "../model/int_model.cpp"
#undef main

static Vphysics *d; static Rng hw; static i64 cycles = 0;
static void tick() {                               // the generator behaves as in rtl/control.v
    d->clk = 0; d->eval(); bool st = d->rng_step; d->clk = 1; d->eval();
    if (st) hw.next(); d->rng = hw.s; d->eval(); cycles++;
}
static int run(bool reset, int a) {
    d->start = 1; d->reset_episode = reset; d->action = a; d->eval(); tick(); d->start = 0; d->action = ~a; int n = 1;
    while (!d->done && n < 20000) { tick(); n++; } return n;
}
// Simple hand-written pilot (as in Gymnasium's demo), so that many episodes reach the ground
static int pilot(const i32 *q) {
    double s[8]; for (int i = 0; i < 8; i++) s[i] = q[i] / 1024.;
    double ang = min(max(s[0] * .5 + s[2], -.4), .4), hover = .55 * fabs(s[0]);
    double at = (ang - s[4]) * .5 - s[5], ht = (hover - s[1]) * .5 - s[3] * .5;
    if (s[6] || s[7]) at = 0, ht = -s[3] * .5;
    return ht > fabs(at) && ht > .05 ? 2 : at < -.05 ? 3 : at > .05 ? 1 : 0;
}
int main(int argc, char **argv) {
    int seed = argc > 1 ? atoi(argv[1]) : 0, EP = argc > 2 ? atoi(argv[2]) : 100;
    d = new Vphysics; Rng rng{u32(seed + 1) * 2654435761u}, pick{u32(seed + 7) * 40503u}; hw = rng; d->rng = hw.s;
    d->rst = 1; tick(); tick(); d->rst = 0; tick();
    Lander env; env.rng = &rng; i64 steps = 0, bad = 0, near = 0, contact = 0; int crash = 0, landed = 0, timeout = 0, flew = 0, cmin = 1 << 30, cmax = 0, creset = 0;
    i64 total = 0; int hist[4] = {};
    auto check = [&](const i32 *o, const i32 *old, i32 r, bool term, bool over, const char *what) {
        bool e = d->reward != (u32)r || i32(int16_t(d->reward_q)) != sat(rsh(r, 15), 32767) || d->term != term || d->over != over || hw.s != rng.s || !d->done;
        for (int i = 0; i < 8; i++) {
            e |= i32(int16_t(d->obs[i / 2] >> (16 * (i & 1)))) != o[i];
            if (old) e |= i32(int16_t(d->prev_obs[i / 2] >> (16 * (i & 1)))) != old[i];
        }
        if (e && ++bad <= 5) {
            printf("%s, step %lld: reward %d (%d) term %d (%d) over %d (%d) rng %08x (%08x) obs", what, (long long)steps, i32(d->reward), r, d->term, term, d->over, over, hw.s, rng.s);
            for (int i = 0; i < 8; i++) printf(" %d (%d)", i32(int16_t(d->obs[i / 2] >> (16 * (i & 1)))), o[i]); puts("");
        }
    };
    for (int ep = 0; ep < EP && bad < 5; ep++) {
        i32 s[8], s2[8], r; bool term = false, over = false; int mode = ep % 4;       // 0, 1: pilot; 2: pilot with random actions; 3: random or hovering
        env.reset(s); creset = run(true, ep); check(s, nullptr, d->reward, d->term, d->over, "reset");
        while (!over && bad < 5) {
            u32 u = pick.next(); int a = pilot(s);
            if (mode == 2 && u % 4 == 0) a = u >> 30;
            if (mode == 3) a = ep % 8 == 3 ? int(u >> 30) : s[3] < 0 ? 2 : pilot(s) == 2 ? 0 : pilot(s);
            bool nr = env.y < env.gmax + fx(1.6), to = env.step(a, s2, r, term); over = term || to;
            int c = run(false, a); steps++; hist[a]++; near += nr; contact += env.c0 || env.c1; total += c; cmin = min(cmin, c); cmax = max(cmax, c);
            check(s2, s, r, term, over, "step"); copy(s2, s2 + 8, s);
            if (over) { if (term && r > 0) landed++; else if (to && !term) timeout++; else if (abs(s2[0]) >= 1024) flew++; else crash++; }
        }
    }
    printf("Physics seed %d: %lld steps (%lld near the ground, %lld in contact), actions %d/%d/%d/%d, episodes: %d landed, %d crashed, %d flew off, %d timed out; "
           "clocks per step %d-%d, mean %.0f, reset %d; range violations %ld; %lld errors -> %s\n", seed, (long long)steps, (long long)near, (long long)contact,
           hist[0], hist[1], hist[2], hist[3], landed, crash, flew, timeout, cmin, cmax, total / double(steps), creset, cordic_range, (long long)bad, bad || !steps ? "FAIL" : "PASS");
    return bad != 0;
}
