// Bare-metal program for the ZC702 (ARM) and the KC705 (MicroBlaze): one training run
// of 1000 episodes and 200 evaluation episodes in the accelerator; results go to the
// UART as text. The processor only starts the runs and prints.
// Address maps: scripts/build_zc702.tcl, scripts/build_kc705.tcl
#include "lander.h"
#include "dqn.h"
#include "eval.h"
#include "xil_cache.h"
#include "xil_io.h"
#include "xil_printf.h"

#define LANDER_BASE 0x43C00000u
#ifdef __MICROBLAZE__
#define REPLAY_BASE 0x80000000u                    // start of the DDR3; this program is in block RAM
#else
#define REPLAY_BASE 0x10000000u                    // 8 MB of DRAM, far above this program
#endif
#define REPLAY_SIZE (64u << 17)
#ifndef CLOCK_MHZ
#define CLOCK_MHZ   100                            // accelerator clock, both boards
#endif
#define HIDDEN      64
#ifndef SEED
#define SEED        0
#endif

void     reg_write(uint32_t offset, uint32_t value) { Xil_Out32(LANDER_BASE + offset, value); }
uint32_t reg_read(uint32_t offset) { return Xil_In32(LANDER_BASE + offset); }

static int32_t weights[8 * 64 + 64 * 64 + 64 * 4 + 64 + 64 + 4];

static void print_q12(int32_t v) {                 // xil_printf has no %f
    uint32_t a = v < 0 ? 0u - (uint32_t)v : (uint32_t)v;
    xil_printf("%s%d.%03d", v < 0 ? "-" : "", (int)(a >> 12), (int)(((a & 4095) * 1000) >> 12));
}

static int wait_and_report(const char *name) {
    lander_status s;
    uint32_t shown = 0;
    do {
        lander_get_status(&s);
        if (s.episodes >= shown + 100) {
            shown = s.episodes;
            xil_printf("# %s: %d episodes, %d steps\r\n", name, (int)s.episodes, (int)s.steps);
        }
    } while (!(s.status & LANDER_DONE) && !(s.status & LANDER_DRAM_ERROR));
    if (s.status & LANDER_DRAM_ERROR) { xil_printf("# DRAM error\r\n"); return 0; }
    xil_printf("# %s done: %d episodes, %d steps, %d updates, %d ms\r\n", name, (int)s.episodes, (int)s.steps,
               (int)s.updates, (int)(s.cycles / (CLOCK_MHZ * 1000)));
    int64_t sum = 0;
    xil_printf("%s_episode,return,time_us\r\n", name);
    for (uint32_t e = 0; e < s.episodes && e < LANDER_LOG_SIZE; e++) {
        int32_t r; uint32_t t;
        lander_log(e, &r, &t);
        sum += r;
        xil_printf("%d,", (int)e + 1); print_q12(r);
        xil_printf(",%u\r\n", (unsigned)((uint64_t)t * 256 / CLOCK_MHZ));
    }
    xil_printf("# %s mean return ", name); print_q12(s.episodes ? (int32_t)(sum / (int64_t)s.episodes) : 0);
    xil_printf("\r\n");
    return 1;
}

int main(void) {
    if (reg_read(REG_ID) != LANDER_ID) { xil_printf("# accelerator not found\r\n"); return 1; }
    // The accelerator writes DRAM past the caches: leave no old cache lines for this region
    Xil_DCacheFlushRange(REPLAY_BASE, REPLAY_SIZE);

    uint32_t rng = 0x9E3779B9u * (SEED + 1u);      // as in model/int_model.cpp
    lander_program(dqn, sizeof dqn / sizeof dqn[0]);
    rng = lander_init_weights(HIDDEN, rng);
    lander_start(rng, REPLAY_BASE);
    if (!wait_and_report("train")) return 1;

    int n = lander_read_weights(HIDDEN, weights);
    xil_printf("# %d weights, 28 fraction bits\r\n", n);
    for (int i = 0; i < n; i++) xil_printf("w,%d\r\n", (int)weights[i]);

    lander_program(eval, sizeof eval / sizeof eval[0]);
    lander_start(12345, REPLAY_BASE);
    return !wait_and_report("eval");
}
