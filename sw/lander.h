// Driver for rtl/lander_axi.v (register list there). The user of the driver supplies
// reg_write and reg_read: sw/main.c on the board, tb/axi_loop.cpp in simulation.
#ifndef LANDER_H
#define LANDER_H
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

enum { LANDER_ID = 0x4C4C0001, LANDER_BUSY = 1, LANDER_DONE = 2, LANDER_DRAM_ERROR = 4, LANDER_LOG_SIZE = 2048 };
enum { REG_CTRL = 0x00, REG_SEED = 0x04, REG_PROG_ADDR = 0x08, REG_PROG_LO = 0x0C, REG_PROG_HI = 0x10,
       REG_WEIGHT_ADDR = 0x14, REG_WEIGHT_DATA = 0x18, REG_REPLAY_BASE = 0x1C, REG_EPISODES = 0x20,
       REG_STEPS = 0x24, REG_UPDATES = 0x28, REG_CYCLES_LO = 0x2C, REG_CYCLES_HI = 0x30, REG_LOG_ADDR = 0x34,
       REG_LOG_RETURN = 0x38, REG_LOG_TIME = 0x3C, REG_ID = 0x40 };

void     reg_write(uint32_t offset, uint32_t value);
uint32_t reg_read(uint32_t offset);

typedef struct { uint32_t status, episodes, steps, updates; uint64_t cycles; } lander_status;

// All of these only while the accelerator is not busy, except lander_get_status and lander_log.
// hidden: neurons per hidden layer, at most 64, as given to the assembler (H).
void     lander_program(const unsigned long long *words, int n);
uint32_t lander_init_weights(int hidden, uint32_t rng);      // random weights; returns the next generator state
void     lander_start(uint32_t rng, uint32_t replay_base);   // rng must not be 0
void     lander_get_status(lander_status *s);
void     lander_log(uint32_t episode, int32_t *ret_q12, uint32_t *time_256clk);
// Master weights, 28 fraction bits. Per layer: weights [neuron][input], then biases.
int      lander_read_weights(int hidden, int32_t *out);      // returns how many
#ifdef __cplusplus
}
#endif
#endif
