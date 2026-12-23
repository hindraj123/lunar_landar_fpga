// Complete system in simulation: the ARM driver sw/lander.c trains and evaluates on
// rtl/lander_axi.v through its AXI registers. This file plays the bus and the DRAM, with
// random delays, and checks the AXI rules. Weights and the return of every episode must
// equal those of model/int_model.cpp. Run it with scripts/sim_axi.sh.
//
//   Vlander_axi train.hex eval.hex episodes eps seed replay_log2 eval_episodes
#include "Vlander_axi.h"
#include "verilated.h"
#include "../sw/lander.h"
#define main model_main
#include "../model/int_model.cpp"
#undef main
#include <deque>

static const u32 BASE = 0x10000000;
static Vlander_axi *d; static i64 cycles = 0, bursts_w = 0, bursts_r = 0, load_clocks = 0; static int errors = 0;
static int fail_read = -1;                         // read burst that gets an error response
static Rng noise{0xBADC0DE};
static void check(bool ok, const char *what) { if (!ok && errors++ < 10) printf("clock %lld: %s\n", (long long)cycles, what); }

// ---------------- DRAM: 64-bit words, reads answered in order ----------------
struct Dram {
    vector<u64> mem; struct Read { u32 addr; i64 ready; bool bad; }; deque<Read> reads; deque<u32> aw; deque<pair<u64, bool>> w; deque<i64> b;
    int beat = 0, wbeat = 0; bool pv_aw = 0, pv_w = 0, pv_ar = 0, pl = 0; u32 pa_aw = 0, pa_ar = 0; u64 pd = 0;
    bool in_range(u32 a) { return a >= BASE && a + 40 <= BASE + mem.size() * 8 && a % 64 == 0; }
    void drive() {                                 // inputs for the next clock edge
        u32 n = noise.next();
        d->m_axi_awready = (n & 3) != 0; d->m_axi_wready = (n >> 2 & 3) != 0; d->m_axi_arready = (n >> 4 & 3) != 0 && reads.size() < 8;
        bool rv = !reads.empty() && reads[0].ready <= cycles && (n >> 6 & 7) != 0;
        d->m_axi_rvalid = rv; d->m_axi_rlast = rv && beat == 4; d->m_axi_rresp = rv && reads[0].bad ? 2 : 0;
        d->m_axi_rdata = rv ? mem[(reads[0].addr - BASE) / 8 + beat] : 0xDEADBEEFDEADBEEFull;
        d->m_axi_bvalid = !b.empty() && b[0] <= cycles; d->m_axi_bresp = 0;
    }
    void sample() {                                // just before the clock edge
        if (pv_aw) check(d->m_axi_awvalid && d->m_axi_awaddr == pa_aw, "AW changed before AWREADY");
        if (pv_ar) check(d->m_axi_arvalid && d->m_axi_araddr == pa_ar, "AR changed before ARREADY");
        if (pv_w)  check(d->m_axi_wvalid && d->m_axi_wdata == pd && d->m_axi_wlast == pl, "W changed before WREADY");
        pv_aw = d->m_axi_awvalid && !d->m_axi_awready; pa_aw = d->m_axi_awaddr;
        pv_ar = d->m_axi_arvalid && !d->m_axi_arready; pa_ar = d->m_axi_araddr;
        pv_w  = d->m_axi_wvalid && !d->m_axi_wready; pd = d->m_axi_wdata; pl = d->m_axi_wlast;
        if (d->m_axi_awvalid && d->m_axi_awready) { check(in_range(d->m_axi_awaddr) && d->m_axi_awlen == 4, "bad AW"); aw.push_back(d->m_axi_awaddr); }
        if (d->m_axi_wvalid && d->m_axi_wready) { check(d->m_axi_wlast == (wbeat == 4), "WLAST"); w.push_back({d->m_axi_wdata, d->m_axi_wlast}); wbeat = (wbeat + 1) % 5; }
        if (d->m_axi_bvalid) { check(d->m_axi_bready, "BREADY"); b.pop_front(); }
        if (d->m_axi_rvalid) { check(d->m_axi_rready, "RREADY"); if (++beat == 5) { beat = 0; reads.pop_front(); } }
        if (d->m_axi_arvalid && d->m_axi_arready) {
            check(in_range(d->m_axi_araddr) && d->m_axi_arlen == 4, "bad AR");
            check(aw.empty() && w.empty() && b.empty(), "read while a write is unfinished");
            reads.push_back({d->m_axi_araddr, cycles + 20 + noise.next() % 20, bursts_r++ == fail_read});
        }
        if (!aw.empty() && w.size() >= 5) {        // memory changes only now, just before the response
            if (in_range(aw[0])) for (int i = 0; i < 5; i++) mem[(aw[0] - BASE) / 8 + i] = w[i].first;
            aw.pop_front(); w.erase(w.begin(), w.begin() + 5); b.push_back(cycles + 10 + noise.next() % 30); bursts_w++;
        }
    }
};
static Dram dram;
static void tick() {
    dram.drive(); d->aclk = 0; d->eval(); dram.sample();
    load_clocks += !dram.reads.empty(); d->aclk = 1; d->eval(); cycles++;
}

// ---------------- Bus functions used by the driver ----------------
void reg_write(uint32_t offset, uint32_t value) {
    bool aw = true, w = true; int lag = noise.next() % 3, n = 0;   // address and data may arrive apart
    d->s_axi_awaddr = offset; d->s_axi_wdata = value; d->s_axi_wstrb = 15; d->s_axi_bready = 1;
    while ((aw || w) && n < 100) {
        d->s_axi_awvalid = aw && n >= lag; d->s_axi_wvalid = w; d->eval();
        bool ta = d->s_axi_awvalid && d->s_axi_awready, tw = d->s_axi_wvalid && d->s_axi_wready; tick(); aw &= !ta; w &= !tw; n++;
    }
    d->s_axi_awvalid = d->s_axi_wvalid = 0; d->eval();
    while (!d->s_axi_bvalid && n < 100) { tick(); n++; }
    tick(); check(n < 100, "register write hangs");
}
uint32_t reg_read(uint32_t offset) {
    int n = 0; d->s_axi_araddr = offset; d->s_axi_arvalid = 1; d->s_axi_rready = 0; d->eval();
    while (!d->s_axi_arready && n < 100) { tick(); n++; }
    tick(); d->s_axi_arvalid = 0;
    while (!d->s_axi_rvalid && n < 100) { tick(); n++; }
    u32 v = d->s_axi_rdata; for (int k = noise.next() % 3; k; k--) { tick(); check(d->s_axi_rvalid && d->s_axi_rdata == v, "R changed before RREADY"); }
    d->s_axi_rready = 1; tick(); d->s_axi_rready = 0; check(n < 100, "register read hangs"); return v;
}

static vector<unsigned long long> load_hex(const char *p) {
    vector<unsigned long long> v; unsigned long long w; FILE *f = fopen(p, "r"); if (!f) { perror(p); exit(2); }
    while (fscanf(f, "%llx", &w) == 1) v.push_back(w); fclose(f); return v;
}
static lander_status wait_done() { lander_status s; do { for (int k = 0; k < 500; k++) tick(); lander_get_status(&s); } while (!(s.status & LANDER_DONE)); return s; }

int main(int argc, char **argv) {
    if (argc < 8) { puts("usage: Vlander_axi train.hex eval.hex episodes eps seed replay_log2 eval_episodes"); return 2; }
    const string prog = argv[1], ep = argv[3], eps = argv[4], sd = argv[5]; const int LOG2 = atoi(argv[6]), EP = atoi(argv[3]), NE = atoi(argv[7]);
    dram.mem.assign(size_t(8) << LOG2, 0);
    d = new Vlander_axi; d->aresetn = 0; for (int k = 0; k < 5; k++) tick(); d->aresetn = 1; for (int k = 0; k < 5; k++) tick();
    check(reg_read(REG_ID) == LANDER_ID, "ID register");

    // Training
    auto code = load_hex(argv[1]); lander_program(code.data(), code.size());
    vector<i32> first((L[1] + 64) * (L[2] + 64)), last(first.size());
    u32 rng = lander_init_weights(HIDDEN, 0x9E3779B9u * u32(atoi(argv[5]) + 1)); int n = lander_read_weights(HIDDEN, first.data());
    lander_start(rng, BASE); check(reg_read(REG_CTRL) == LANDER_BUSY, "busy after start");
    reg_write(REG_WEIGHT_DATA, 12345); reg_write(REG_SEED, 1); reg_write(REG_PROG_HI, 0);     // must be ignored now
    lander_status s = wait_done(); lander_read_weights(HIDDEN, last.data());
    i64 want_cycles = s.cycles;

    vector<string> a = {"model", "seed=" + sd, "episodes=" + ep, "eps=" + eps, "cap=" + to_string(1 << LOG2), "out=" + prog + ".ref", "log=" + prog + ".log"};
    vector<char *> av; for (auto &x : a) av.push_back(&x[0]); model_main(av.size(), av.data());
    int bad = 0, moved = 0, at = 0; Net net; FILE *f = fopen((prog + ".ref").c_str(), "r");
    for (int l = 0; l < 3; l++) for (int bias = 0; bias < 2; bias++) {
        auto &v = bias ? net.mb[l] : net.mw[l]; v.resize(bias ? L[l + 1] : L[l] * L[l + 1]); if (!bias) net.w[l].resize(v.size());
        for (auto &p : v) { p = last[at]; int want; bool got = fscanf(f, "%d", &want) == 1; bad += !got || (bias ? p : sat(rsh(p, 16), 32767)) != want; moved += p != first[at++]; }
    }
    fclose(f); net.view();
    int bad_log = 0; u32 before = 0; f = fopen((prog + ".log").c_str(), "r");
    for (int e = 0; e < EP; e++) { long long want; i32 r; u32 t; lander_log(e, &r, &t); bad_log += fscanf(f, "%lld", &want) != 1 || r != want >> 8 || t < before; before = t; }
    fclose(f);
    bool ok = !bad && at == n && moved > n / 2 && !bad_log && (int)s.episodes == EP && s.updates > 0 && bursts_w == s.steps
              && bursts_r == 64 * (i64)s.updates && !(s.status & LANDER_DRAM_ERROR) && (LOG2 > 12 || s.steps > 1u << LOG2);
    printf("Training over AXI, network 8-%d-%d-4: %u episodes, %u steps, %u updates, %lld clocks, %.0f clocks per batch load, buffer of %d%s; "
           "%d weights compared, %d changed, %d wrong; %d wrong returns -> %s\n", HIDDEN, HIDDEN, s.episodes, s.steps, s.updates, (long long)want_cycles,
           load_clocks / max(1., double(s.updates)), 1 << LOG2, s.steps > 1u << LOG2 ? " (wrapped)" : "", at, moved, bad, bad_log, ok ? "PASS" : "FAIL");

    // Evaluation with the trained weights
    code = load_hex(argv[2]); lander_program(code.data(), code.size()); lander_start(12345, BASE); s = wait_done();
    static i32 h[4][B * 64]; Rng r2{12345}; Lander env; env.rng = &r2; int bad_eval = 0; i64 steps = 0;
    for (int e = 0; e < NE; e++) {
        i32 o[8], r, got; u32 t; bool term, end = false; i64 tot = 0; env.reset(o);
        while (!end) { copy(o, o + 8, h[0]); forward(net, 1, h); bool to = env.step(argmax(out), o, r, term); tot += r; end = term || to; steps++; }
        lander_log(e, &got, &t); bad_eval += got != tot >> 8;
    }
    bool ok2 = !bad_eval && (int)s.episodes == NE && s.steps == steps && s.updates == 0;
    printf("Evaluation: %u episodes, %u steps, %d wrong returns -> %s\n", s.episodes, s.steps, bad_eval, ok2 ? "PASS" : "FAIL");

    // A DRAM error response must show up in the status, and be cleared by the next start
    code = load_hex(argv[1]); lander_program(code.data(), code.size()); fail_read = bursts_r + 3; lander_start(rng, BASE); s = wait_done(); bool e1 = s.status & LANDER_DRAM_ERROR;
    code = load_hex(argv[2]); lander_program(code.data(), code.size()); lander_start(12345, BASE); s = wait_done(); bool ok3 = e1 && !(s.status & LANDER_DRAM_ERROR);
    printf("DRAM error reporting -> %s\nAXI rule violations: %d -> %s\n", ok3 ? "PASS" : "FAIL", errors, errors ? "FAIL" : "PASS");
    return !(ok && ok2 && ok3 && !errors);
}
