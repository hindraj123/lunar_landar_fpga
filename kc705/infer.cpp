// Inference in the terminal with the weights in a training log from the board. Run it with
// kc705/infer.sh.   infer log episodes seed shown
#define main model_main
#include "../model/int_model.cpp"
#undef main
#include <unistd.h>

static const char *RESULT[] = {"LANDED", "CRASHED", "TIMEOUT on ground", "TIMEOUT in air"};
static const char *ENGINE[] = {"off", "left", "MAIN", "right"};

static void draw(const Lander &env, int ep, int step, int a, double score) {
    const int W = 80, H = 22; const double U = 1 << F, X = W / 20., Y = 1.5;    // characters per unit
    vector<string> s(H, string(W, ' '));
    auto put = [&](int x, int y, char c) { if (x >= 0 && x < W && y >= 0 && y < H) s[y][x] = c; };
    for (int x = 0; x < W; x++) {
        double p = x / X / 2; int i = min(int(p), 9); double g = env.g[i] / U + (env.g[i + 1] - env.g[i]) / U * (p - i);
        for (int y = max(0, H - 1 - int(g * Y)); y < H; y++) put(x, y, '#');
    }
    for (int x : {8, 12}) put(int(x * X), H - 2 - int(400. / 120 * Y), 'F');      // flags of the pad
    double th = env.th / U; int cx = lround(env.x / U * X), cy = H - 1 - lround(env.y / U * Y);
    const char *body = th > .35 ? "\\O\\" : th < -.35 ? "/O/" : "[O]";
    for (int i = 0; i < 3; i++) put(cx - 1 + i, cy, body[i]);
    if (a == 2) put(cx, cy + 1, 'v'); else if (a) put(cx + (a == 1 ? -2 : 2), cy, '*');
    printf("\033[HLanding %d   step %-4d   score %7.1f   engine %-5s\033[K\n", ep, step, score, ENGINE[a]);
    for (auto &l : s) printf("%s\033[K\n", l.c_str());
    fflush(stdout); usleep(40000);
}

int main(int argc, char **argv) {
    if (argc < 5) return 2;
    const int N = atoi(argv[2]), SHOW = atoi(argv[4]);
    vector<i32> w; char line[256]; FILE *f = fopen(argv[1], "r");
    if (!f) { printf("cannot open %s\n", argv[1]); return 1; }
    while (fgets(line, sizeof line, f)) if (!strncmp(line, "w,", 2)) w.push_back(atoi(line + 2));
    fclose(f);
    if (w.size() != 4996) { printf("%zu weights in the log, expected 4996\n", w.size()); return 1; }
    static Net net; size_t at = 0;
    for (int l = 0; l < 3; l++) for (int bias = 0; bias < 2; bias++) {
        auto &m = bias ? net.mb[l] : net.mw[l]; m.resize(bias ? L[l + 1] : L[l] * L[l + 1]);
        if (!bias) net.w[l].resize(m.size());
        for (auto &p : m) p = w[at++];
    }
    net.view();

    static i32 h[4][B * 64]; Rng rng{(uint32_t)strtoul(argv[3], 0, 10)}; Lander env; env.rng = &rng;
    vector<string> rows; int count[4] = {0}, good = 0; double sum = 0;
    if (SHOW) printf("\033[2J");
    for (int e = 1; e <= N; e++) {
        i32 o[8], r; bool term, end = false; i64 total = 0; int k = 0; env.reset(o);
        while (!end) {
            copy(o, o + 8, h[0]); forward(net, 1, h); int a = argmax(out);
            bool to = env.step(a, o, r, term); total += r; end = term || to; k++;
            if (e <= SHOW && (end || k % 4 == 0)) draw(env, e, k, a, total / double(1 << F));
        }
        int t = term ? r <= 0 : env.c0 || env.c1 ? 2 : 3; double score = total / double(1 << F);
        count[t]++; sum += score; good += score >= 200;
        snprintf(line, sizeof line, "%7d  %8.1f  %5d  %s", e, score, k, RESULT[t]);
        if (e <= 20) rows.push_back(line);
        if (e <= SHOW) { printf("  %s\033[K\n", RESULT[t]); fflush(stdout); usleep(1000000); }
    }
    if (SHOW) printf("\033[2J\033[H");
    printf("landing     score  steps  result\n");
    for (auto &l : rows) puts(l.c_str());
    if (N > 20) printf("    ... %d more\n", N - 20);
    printf("\n%d landings, mean score %.1f, 200 or more: %.1f%%\n", N, sum / N, 100. * good / N);
    for (int t = 0; t < 4; t++) printf("  %-18s %5d  %5.1f%%\n", RESULT[t], count[t], 100. * count[t] / N);
}
