# LunarLander training accelerator: architecture

Agreed design decisions and status as of 2026-12-22. Numbers marked "estimate"
are hand calculations or Yosys results, to be replaced by simulation and Vivado
reports.

## Status

| Part | Files | Status |
|---|---|---|
| MAC and PE | `rtl/mac.v`, `rtl/pe.v` | passes simulation (2,800 cases) |
| Acting engine | `rtl/pe_bank.v`, `rtl/act_engine.v` | passes simulation (800 cases each for 16, 32 and 64 PEs) |
| Fixed-point physics model | | next |
| Physics pipeline, replay buffer, training engine, instruction control | | not started |
| Vivado build and board test | | not started |

Simulation results are compared bit for bit with `model/dnn_fixed.py`. The
acting engine uses a simple fixed controller for now; the instruction-driven
control unit below comes later.

Acting engine, one observation to one action (time assumes 100 MHz, which
Vivado has not confirmed yet):

| PEs | Cycles (simulated) | Time |
|---|---|---|
| 16 | 372 | 3.72 us |
| 32 | 228 | 2.28 us |
| 64 | 156 | 1.56 us |

Resources of the 32-PE acting engine on the board's XC7Z020 (Yosys estimate):

| Resource | Used | Available |
|---|---|---|
| DSP | 32 | 220 |
| 18 Kb BRAM | 32 | 280 |
| Flip-flops | about 4,000 | 106,400 |
| LUTs | about 9,000 | 53,200 |

## Goal

Train a DQN agent on LunarLander for 1000 episodes entirely in the FPGA
logic, and benchmark it against a CPU.

## System

```
   ARM (PS): boot, settings, start, read results
     | AXI
+----v---------------- FPGA logic (PL) ------------------+
|                      action                            |
|      +---------------------------------+               |
|      v                                 |               |
|  Physics PEs -- observation --> DNN engine            |
|  (many landers)                 32 PEs (MACs)         |
|      |                            ^      ^             |
|      | s, a, r, s', done          |      v             |
|      |                            |   BRAM: weights,   |
|      |                            |   activations      |
+------+----------------------------+--------------------+
       v                            | training batch
   DRAM: replay buffer -------------+
```

1. Physics, neural network and training all run in the FPGA logic.
2. The ARM processor only boots the board, starts a run and reads results.
   It is not in the training loop.
3. Communication between ARM and logic uses AXI (the board is a
   Xilinx ZC702, Zynq-7000 XC7Z020).

## Neural network

- DQN, network 8 -> 64 -> 64 -> 4, ReLU, about 5,000 weights.
- Fully connected layers only (LunarLander has no images).
- Same reward as Gymnasium LunarLander-v3.

## DNN engine

- 32 PEs to start. The PE count is a Verilog parameter; 64 PEs will also be
  built and compared (speed, resources, power).
- 64 hidden neurons on 32 PEs: each PE computes two neurons, so each layer
  runs in two passes.
- Each PE has its own BRAM bank holding its rows of W (rows i and i+32).
  The same banks also serve the backward pass (W transposed): reading one
  address from every bank gives one column.
- All PEs receive the same control signals (SIMD style), from the control
  unit described below.
- Dataflow:
  - Acting (one observation): output stationary. Each PE keeps its running
    sum; weights and inputs flow in.
  - Training (batch of 64): weight stationary. Each weight is read once and
    used for all 64 samples. Each PE keeps 64 partial sums in a small
    accumulator RAM (LUTRAM), not registers (registers would not fit).

## Control unit (instruction driven)

Decided 2026-12-22: the accelerator runs a small program instead of a fixed
FSM, so the network size and training algorithm can change without
rebuilding the FPGA design.

```
 ARM --AXI--> Instruction memory (BRAM)
                     |
               +-----v-----+
               |   FETCH   |  program counter
               +-----+-----+
               +-----v-----+
               |  DECODE   |  opcode and fields
               +-----+-----+
               +-----v-----+
               | SEQUENCER |  runs one instruction for hundreds of cycles:
               +--+--+--+--+  addresses, PE enables, pass and batch counters
        +---------+  |  +----------+
        v            v             v
  Weight scratchpad  PEs    Activation scratchpad
        ^                          ^
        +------- DMA <-------------+---- DRAM (replay buffer)
```

- Each instruction does a large amount of work (for example a whole layer
  over a whole batch), so fetch and decode cost almost nothing in speed.
- One instruction runs at a time, in order. No caches and no speculation:
  the program states exactly what moves where, so on-chip memory is plain
  scratchpad BRAM.
- The DMA engine can fill one half of a double buffer while the PEs use the
  other half, so replay batches load during training.
- The ARM writes the program and the settings (seed, learning rate, epsilon
  schedule) into the accelerator, then starts it.

### Instruction set (first version, to be refined)

Fixed 64-bit instructions. Field widths are decided when the decoder is
written.

| Instruction | Operation |
|---|---|
| `MATMUL dst, w, src, rows, cols, mode` | One layer on the PEs, bias included. Modes: forward, transposed (backward), weight gradient. Batch size from a register. |
| `ACT dst, src, fn` | Round, saturate and apply ReLU (or pass through). |
| `RELU_GRAD dst, grad, act` | Zero the gradient where the activation was 0. |
| `TD_ERROR dst, q, q_next, batch` | DQN error: Q(s,a) - (r + gamma * (1 - done) * max Q_target(s')). |
| `SELECT_ACTION dst, q` | Argmax, or a random action with probability epsilon (LFSR). |
| `ENV_STEP` | Run the physics pipeline one step for all landers. |
| `STORE_SAMPLE` | Write (s, a, r, s', done) to the replay buffer in DRAM. |
| `LOAD_BATCH dst, size` | DMA a random batch from the replay buffer into a scratchpad. |
| `UPDATE w, grad, lr` | Apply the gradients to the weights (optimizer still open). |
| `SYNC_TARGET tau` | Blend the online weights into the target network. |
| `SET reg, value` / `ADD reg, value` | Counters: steps, episodes, epsilon. |
| `BRANCH_IF cond, addr` | Conditions such as "step not a multiple of 4", "episodes < 1000". |
| `HALT` | End of program; the ARM reads the results. |

### DQN training as a program (sketch)

```
loop:     ENV_STEP
          MATMUL h1, W1, obs, 64, 8, forward     ; acting, one observation
          ACT    h1, h1, relu
          MATMUL h2, W2, h1, 64, 64, forward
          ACT    h2, h2, relu
          MATMUL q,  W3, h2, 4, 64, forward
          SELECT_ACTION act, q
          STORE_SAMPLE
          BRANCH_IF step_mod_4_not_0, loop
          LOAD_BATCH batch, 64
          ...                                    ; forward online and target,
          TD_ERROR ...                           ; backward, gradients
          UPDATE W1..W3, grads, lr
          SYNC_TARGET tau
          BRANCH_IF episodes_lt_1000, loop
          HALT
```

## Memory

| Data | Size at 16 bits | Location |
|---|---|---|
| Weights, target network, gradients, optimizer values | tens of KB | BRAM |
| Activations | a few KB | BRAM |
| Replay buffer, 100,000 steps | about 4 MB | DRAM |

Rule: data the PEs use every cycle goes in BRAM; large data used once per
batch goes in DRAM. The next batch is loaded while the current one trains.

## Physics

- Structure follows FPGA-Gym (github.com/Selinaee/FPGA_Gym): many landers
  share one pipeline, each with saved state; finished landers are reset
  automatically.
- Python reference model: `model/lander.py` (matches Box2D in free flight and
  landing limit; see `model/test_lander.py`).
- sin/cos: lookup table in BRAM (accuracy to be checked in Python first).
- Square root (reward): CORDIC or the Vivado square-root IP.
- Random numbers (engine noise, exploration): LFSR. Seeds make runs repeatable.

## Build stages and benchmark

Decided 2026-12-22: the final design is a 100% accelerator (the training loop
never uses the CPU), built in stages. Each stage runs on the board, and the
earlier stages become the benchmark baselines.

| Version | Physics | Acting | Training | Role |
|---|---|---|---|---|
| A. CPU only | ARM | ARM | ARM | baseline |
| B. FPGA-Gym style | FPGA | ARM | ARM | stage 1; same split as FPGA-Gym, on our board |
| B2. | FPGA | FPGA | ARM | stage 2 |
| C. Full accelerator | FPGA | FPGA | FPGA | stage 3; the final design |

Also compared: the Mac (1000 episodes in 45-66 s). B against C shows what
moving training into the FPGA gains, on the same board and task.

Measurements for every version:

- time for 1000 episodes, and time to reach an average return of 200
- environment steps per second
- energy per run (power x time)
- resources: DSP, BRAM, LUT, flip-flops
- final return of the trained policy in the real Gymnasium LunarLander

FPGA-Gym figures are taken only from their paper, and compared per DSP and per
watt because their board differs. Optional: a CartPole step unit, to compare
environment throughput on the same task.

## Estimates

Best case, all PEs busy every cycle, 100 MHz:

| PEs | Training maths for 1000 episodes (estimate) |
|---|---|
| 32 | about 47 s |
| 64 | about 24 s |

A full run will take longer (acting, physics, idle PEs). Reference: the Mac
trained 1000 episodes in 45-66 s, with two to four runs at once.

## Open questions

- Optimizer: Adam or SGD with momentum.
- Number format for training. For the forward pass, `model/dnn_fixed.py`
  shows data Q6.10 and weights Q4.12 (16 bits each) choose the same action as
  floating point 98.7% of the time; the largest sum used 30 bits.
- Final instruction encoding and field widths.
- Cause of extra time-outs in `model/lander.py` compared with Box2D.
