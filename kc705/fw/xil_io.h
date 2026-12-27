// Stand-ins for the Xilinx library, so that sw/main.c also runs on the RISC-V processor
#ifndef XIL_IO_H
#define XIL_IO_H
#include <stdint.h>
static inline void     Xil_Out32(uint32_t a, uint32_t v) { *(volatile uint32_t *)a = v; }
static inline uint32_t Xil_In32(uint32_t a) { return *(volatile uint32_t *)a; }
#endif
