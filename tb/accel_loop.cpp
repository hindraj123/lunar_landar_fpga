// Whole training run: rtl/lander_accel.v executes programs/dqn.asm. Only the replay
// buffer is played by this file. The final weights must equal
// those of model/int_model.cpp for the same seed.
//
//   python3 scripts/assemble.py programs/dqn.asm dqn.hex H=64 EPISODES=10 EPS0=32768
//   verilator --cc --exe --build -O3 -Wno-fatal -Wno-lint -CFLAGS "-O3 -DHIDDEN=64" --top-module lander_accel \
//     -Mdir <dir> $PWD/rtl/{mac,pe,opt_lane,optimizer,dnn_engine,control,accel,\
//     cordic,physics,physics_rom,lander_accel}.v $PWD/tb/accel_loop.cpp
//   <dir>/Vlander_accel dqn.hex 10 32768 [seed]          (episodes and eps as given to the assembler)
#include "Vlander_accel.h"
#include "verilated.h"
#define main model_main
#include "../model/int_model.cpp"
#undef main

static Vlander_accel *d; static i64 cycles = 0;
static void tick() { d->clk = 0; d->eval(); d->clk = 1; d->eval(); d->clk = 0; d->eval(); cycles++; }
template <class T> static void pack(T &w, const i32 *s) { for (int i = 0; i < 4; i++) w[i] = (u32(s[2 * i]) & 0xffff) | u32(s[2 * i + 1]) << 16; }

int main(int argc, char **argv) {
    if (argc < 4) { puts("usage: Vlander_accel program.hex episodes eps [seed]"); return 2; }
    const string ep = argv[2], eps = argv[3], sd = argc > 4 ? argv[4] : "0", ref = string(argv[1]) + ".ref";
    d = new Vlander_accel; d->rst = 1; tick(); tick(); d->rst = 0;
    FILE *f = fopen(argv[1], "r"); if (!f) { perror(argv[1]); return 2; }
    unsigned long long word; d->prog_we = 1;
    for (int a = 0; a < 256 && fscanf(f, "%llx", &word) == 1; a++) { d->prog_addr = a; d->prog_data = word; tick(); }
    d->prog_we = 0; fclose(f);

    Rng rng{0x9E3779B9u * u32(atoi(sd.c_str()) + 1)}; Net net; init_net(net, rng);
    // fn(layer, PE, address, neuron, input or -1 for the bias)
    auto each = [&](auto fn) {
        int wa = 0, ba = 208;
        for (int l = 0; l < 3; l++) for (int p = 0; p * 32 < L[l + 1]; p++, wa += L[l], ba++)
            for (int k = 0; k < 32 && p * 32 + k < L[l + 1]; k++) { for (int i = 0; i < L[l]; i++) fn(l, k, wa + i, p * 32 + k, i); fn(l, k, ba, p * 32 + k, -1); }
    };
    d->wr_en = 1;
    each([&](int l, int k, int a, int o, int i) { d->wr_pe = k; d->wr_addr = a; d->wr_data = i < 0 ? net.mb[l][o] : net.mw[l][o * L[l] + i]; tick(); });
    d->wr_en = 0; d->seed_we = 1; d->seed = rng.s; tick(); d->seed_we = 0; tick(); tick();

    vector<Sample> mem(1 << 17); i64 cnt = 0, episodes = 0, ncmd[4] = {};
    auto value = [](const auto &w, int i) { return i32(int16_t(w[i / 2] >> (16 * (i & 1)))); };
    cycles = 0; d->start_pc = 0; d->start = 1; tick(); d->start = 0;
    while (!d->done) {
        if (d->replay_start) {
            int cmd = d->replay_cmd; ncmd[cmd & 3]++; rng.s = d->rng; Rng before = rng; tick();
            if (cmd == 2) {
                Sample &e = mem[cnt++ % mem.size()]; for (int i = 0; i < 8; i++) e.s[i] = value(d->prev_obs, i), e.s2[i] = value(d->obs, i);
                e.r = int16_t(d->reward_q); e.a = d->action; e.done = d->term; episodes += d->over;
            } else if (cmd == 3) {
                u32 n = u32(min<i64>(cnt, mem.size()));
                for (int j = 0; j < B; j++) {
                    const Sample &e = mem[((u64)rng.next() * n) >> 32]; d->ld_valid = 1; d->ld_idx = j;
                    d->ld_next = 0; pack(d->ld_obs, e.s); d->ld_reward = e.r; d->ld_action = e.a; d->ld_done = e.done; tick();
                    d->ld_next = 1; pack(d->ld_obs, e.s2); tick();
                }
                d->ld_valid = 0;
            } else { printf("unknown ext command %d -> FAIL\n", cmd); return 1; }
            d->replay_rng_step = 1; while (before.s != rng.s) { before.next(); tick(); } d->replay_rng_step = 0;
            d->replay_done = 1; tick(); d->replay_done = 0;
        } else tick();
    }
    i64 run = cycles;
    string a1 = "seed=" + sd, a2 = "episodes=" + ep, a3 = "eps=" + eps, a4 = "out=" + ref; char *av[] = {argv[0], &a1[0], &a2[0], &a3[0], &a4[0]};
    model_main(5, av);
    vector<i32> want; int v; f = fopen(ref.c_str(), "r"); while (f && fscanf(f, "%d", &v) == 1) want.push_back(v);
    int base[3], n = 0, bad = 0, moved = 0; for (int l = 0; l < 3; l++) { base[l] = n; n += (L[l] + 1) * L[l + 1]; }
    int checked = 0;
    each([&](int l, int k, int a, int o, int i) {
        d->rd_pe = k; d->rd_addr = a; for (int c = 0; c < 4; c++) tick();
        i32 got = i32(d->rd_data), first = i < 0 ? net.mb[l][o] : net.mw[l][o * L[l] + i]; moved += got != first;
        size_t at = base[l] + (i < 0 ? L[l] * L[l + 1] + o : o * L[l] + i); checked++;
        bad += at >= want.size() || (i < 0 ? got : sat(rsh(got, 16), 32767)) != want[at];
    });
    bool ok = !bad && checked == n && (int)want.size() == n && episodes == atoi(ep.c_str()) && ncmd[3] > 0 && moved > n / 2;
    printf("Training run in RTL, network 8-%d-%d-4: %lld episodes, %lld steps, %lld updates, %lld clocks (DRAM not timed); "
           "%d parameters compared, %d changed by training, %d wrong -> %s\n", HIDDEN, HIDDEN, (long long)episodes, (long long)ncmd[2],
           (long long)ncmd[3], (long long)run, checked, moved, bad, ok ? "PASS" : "FAIL");
    return !ok;
}
