#include "lander.h"

enum { PES = 32, BIAS_BASE = 208 };

// Neuron n of a layer is in PE n % 32; its weights start at w + inputs * (n / 32)
static uint32_t weight_at(int w, int inputs, int n, int i) { return (uint32_t)(n % PES) << 16 | (uint32_t)(w + inputs * (n / PES) + i); }
static uint32_t bias_at(int b, int n) { return (uint32_t)(n % PES) << 16 | (uint32_t)(BIAS_BASE + b + n / PES); }

static uint32_t xorshift(uint32_t *s) { *s ^= *s << 13; *s ^= *s >> 17; *s ^= *s << 5; return *s; }

static uint32_t isqrt(uint64_t v) {                // floor of the square root
    uint64_t r = 0;
    for (uint64_t bit = 1ull << 31; bit; bit >>= 1) if ((r | bit) * (r | bit) <= v) r |= bit;
    return (uint32_t)r;
}

void lander_program(const unsigned long long *words, int n) {
    reg_write(REG_PROG_ADDR, 0);
    for (int i = 0; i < n; i++) {
        reg_write(REG_PROG_LO, (uint32_t)words[i]);
        reg_write(REG_PROG_HI, (uint32_t)(words[i] >> 32));
    }
}

uint32_t lander_init_weights(int hidden, uint32_t rng) {
    const int size[4] = {8, hidden, hidden, 4};
    for (int l = 0, w = 0, b = 0; l < 3; l++) {
        int in = size[l], out = size[l + 1], passes = (out + PES - 1) / PES;
        int64_t k = isqrt((1ull << 56) / (uint32_t)in);          // uniform in +-1/sqrt(inputs)
        for (int n = 0; n < out; n++) for (int i = 0; i < in; i++) {
            reg_write(REG_WEIGHT_ADDR, weight_at(w, in, n, i));
            reg_write(REG_WEIGHT_DATA, (uint32_t)(((int32_t)xorshift(&rng) * k) >> 31));
        }
        for (int n = 0; n < out; n++) {
            reg_write(REG_WEIGHT_ADDR, bias_at(b, n));
            reg_write(REG_WEIGHT_DATA, (uint32_t)(((int32_t)xorshift(&rng) * k) >> 31));
        }
        w += in * passes;
        b += passes;
    }
    return rng;
}

void lander_start(uint32_t rng, uint32_t replay_base) {
    reg_write(REG_REPLAY_BASE, replay_base);
    reg_write(REG_SEED, rng);
    reg_write(REG_CTRL, 1);
}

void lander_get_status(lander_status *s) {
    s->status   = reg_read(REG_CTRL);
    s->episodes = reg_read(REG_EPISODES);
    s->steps    = reg_read(REG_STEPS);
    s->updates  = reg_read(REG_UPDATES);
    s->cycles   = reg_read(REG_CYCLES_LO);         // also latches CYCLES_HI
    s->cycles  |= (uint64_t)reg_read(REG_CYCLES_HI) << 32;
}

void lander_log(uint32_t episode, int32_t *ret_q12, uint32_t *time_256clk) {
    reg_write(REG_LOG_ADDR, episode % LANDER_LOG_SIZE);
    *ret_q12     = (int32_t)reg_read(REG_LOG_RETURN);
    *time_256clk = reg_read(REG_LOG_TIME);
}

int lander_read_weights(int hidden, int32_t *out_words) {
    const int size[4] = {8, hidden, hidden, 4};
    int count = 0;
    for (int l = 0, w = 0, b = 0; l < 3; l++) {
        int in = size[l], out = size[l + 1], passes = (out + PES - 1) / PES;
        for (int n = 0; n < out; n++) for (int i = 0; i < in; i++) {
            reg_write(REG_WEIGHT_ADDR, weight_at(w, in, n, i));
            out_words[count++] = (int32_t)reg_read(REG_WEIGHT_DATA);
        }
        for (int n = 0; n < out; n++) {
            reg_write(REG_WEIGHT_ADDR, bias_at(b, n));
            out_words[count++] = (int32_t)reg_read(REG_WEIGHT_DATA);
        }
        w += in * passes;
        b += passes;
    }
    return count;
}
