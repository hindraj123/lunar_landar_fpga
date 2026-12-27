// Complete KC705 system in simulation: the RISC-V processor runs sw/main.c, and this file only
// supplies clock and reset and listens to the UART. Every return and weight in the text must
// equal those of model/int_model.cpp. Run it with kc705/sim.sh.
//   Vsoc work_prefix episodes eps replay_log2 eval_episodes uart_div
#include "Vsoc.h"
#include "verilated.h"
#define main model_main
#include "../model/int_model.cpp"
#undef main

static string q12(i64 r) {                         // as print_q12 in sw/main.c
    i64 a = r < 0 ? -r : r; char s[40];
    snprintf(s, sizeof s, "%s%lld.%03lld", r < 0 ? "-" : "", (long long)(a >> 12), (long long)((a & 4095) * 1000 >> 12)); return s;
}

int main(int argc, char **argv) {
    if (argc < 7) return 2;
    const string work = argv[1], ep = argv[2], eps = argv[3]; const int EP = atoi(argv[2]), LOG2 = atoi(argv[4]), NE = atoi(argv[5]), DIV = atoi(argv[6]);
    auto *d = new Vsoc; i64 clocks = 0; d->rst = 1;
    vector<string> lines(1); int wait = -1, bit = 0, byte = 0; bool finished = false;
    while (!finished && clocks < 400000000) {
        d->clk = 0; d->eval(); d->clk = 1; d->eval(); if (++clocks == 20) d->rst = 0;
        if (clocks < 40) continue;
        if (wait < 0) { if (!d->uart_tx) { wait = DIV + DIV / 2; bit = byte = 0; } }
        else if (--wait == 0) {
            if (bit < 8) { byte |= d->uart_tx << bit++; wait = DIV; }
            else {
                if (!d->uart_tx) { puts("bad stop bit"); return 1; }
                wait = -1;
                if (byte == '\n') {
                    string &l = lines.back(); if (!l.empty() && l.back() == '\r') l.pop_back();
                    if (l[0] == '#') { printf("uart: %s\n", l.c_str()); fflush(stdout); }
                    finished = l.rfind("# eval mean", 0) == 0 || l.find("error") != string::npos || l.find("not found") != string::npos;
                    lines.push_back("");
                } else lines.back() += char(byte);
            }
        }
    }
    printf("%lld clocks\n", (long long)clocks);

    vector<string> train, eval; vector<i32> w; int section = 0;
    for (auto &l : lines) {
        if (l.rfind("train_episode", 0) == 0) section = 1; else if (l.rfind("eval_episode", 0) == 0) section = 2;
        else if (l.rfind("w,", 0) == 0) w.push_back(atoi(l.c_str() + 2));
        else if (!l.empty() && isdigit(l[0])) { size_t c = l.find(','); (section == 1 ? train : eval).push_back(l.substr(c + 1, l.find(',', c + 1) - c - 1)); }
    }
    vector<string> a = {"model", "seed=0", "episodes=" + ep, "eps=" + eps, "cap=" + to_string(1 << LOG2), "out=" + work + ".ref", "log=" + work + ".log"};
    vector<char *> av; for (auto &x : a) av.push_back(&x[0]); model_main(av.size(), av.data());
    int bad = 0; size_t at = 0; Net net; FILE *f = fopen((work + ".ref").c_str(), "r");
    for (int l = 0; l < 3; l++) for (int bias = 0; bias < 2; bias++) {
        auto &v = bias ? net.mb[l] : net.mw[l]; v.resize(bias ? L[l + 1] : L[l] * L[l + 1]); if (!bias) net.w[l].resize(v.size());
        for (auto &p : v) { p = at < w.size() ? w[at] : 0; at++; int want; bad += fscanf(f, "%d", &want) != 1 || (bias ? p : sat(rsh(p, 16), 32767)) != want; }
    }
    fclose(f); net.view();
    int bad_train = 0, bad_eval = 0; f = fopen((work + ".log").c_str(), "r");
    for (auto &t : train) { long long want; bad_train += fscanf(f, "%lld", &want) != 1 || t != q12(want >> 8); }
    fclose(f);
    static i32 h[4][B * 64]; Rng r2{12345}; Lander env; env.rng = &r2;
    for (int e = 0; e < NE; e++) {
        i32 o[8], r; bool term, end = false; i64 tot = 0; env.reset(o);
        while (!end) { copy(o, o + 8, h[0]); forward(net, 1, h); bool to = env.step(argmax(out), o, r, term); tot += r; end = term || to; }
        bad_eval += e >= (int)eval.size() || eval[e] != q12(tot >> 8);
    }
    bool ok = finished && at == w.size() && !bad && (int)train.size() == EP && !bad_train && (int)eval.size() == NE && !bad_eval;
    printf("%zu weights, %d wrong; %zu training returns, %d wrong; %zu evaluation returns, %d wrong -> %s\n",
           w.size(), bad, train.size(), bad_train, eval.size(), bad_eval, ok ? "PASS" : "FAIL");
    return !ok;
}
