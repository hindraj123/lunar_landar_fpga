// What a C library would provide: text output on the UART, 64-bit division, memory functions
#include <stdarg.h>
#include <stddef.h>
#include "xil_io.h"
#include "xil_printf.h"

#define UART 0xF0000000u

static void put(char c) { while (Xil_In32(UART) & 1) {} Xil_Out32(UART, (uint8_t)c); }

void xil_printf(const char *f, ...) {
    va_list a;
    va_start(a, f);
    for (; *f; f++) {
        if (*f != '%') { put(*f); continue; }
        int width = 0;
        while (*++f >= '0' && *f <= '9') width = width * 10 + *f - '0';
        if (*f == 's') { for (const char *s = va_arg(a, const char *); *s; s++) put(*s); continue; }
        if (*f != 'd' && *f != 'u') { put(*f); continue; }
        uint32_t v = va_arg(a, uint32_t);
        if (*f == 'd' && (int32_t)v < 0) { put('-'); v = 0u - v; }
        char digit[10];
        int n = 0;
        do { digit[n++] = (char)('0' + v % 10); v /= 10; } while (v);
        for (; width > n; width--) put('0');       // the only padding used is %0Nd
        while (n) put(digit[--n]);
    }
    va_end(a);
}

uint64_t __udivdi3(uint64_t n, uint64_t d) {
    uint64_t q = 0, r = 0;
    for (int i = 63; i >= 0; i--) {
        r = r << 1 | (n >> i & 1);
        if (r >= d) { r -= d; q |= 1ull << i; }
    }
    return q;
}
int64_t __divdi3(int64_t n, int64_t d) {
    uint64_t q = __udivdi3(n < 0 ? 0 - (uint64_t)n : (uint64_t)n, d < 0 ? 0 - (uint64_t)d : (uint64_t)d);
    return (n < 0) != (d < 0) ? (int64_t)(0 - q) : (int64_t)q;
}
void *memset(void *p, int v, size_t n) { for (volatile char *c = p; n--; ) *c++ = (char)v; return p; }
void *memcpy(void *p, const void *s, size_t n) {
    volatile char *c = p;
    for (const char *t = s; n--; ) *c++ = *t++;
    return p;
}
