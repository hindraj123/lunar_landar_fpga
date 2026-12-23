; Evaluation: greedy episodes with the weights already in the accelerator, no training.
; Same order of random numbers as the evaluation in model/int_model.cpp (seed 12345).
.include network.inc
EPISODES = 200
RESET = 0
STEP  = 1
ep   = "r2"
t    = "r4"
act  = "r13"
best = "r14"
flag = "r15"

    mov  ep, 0
episode:
    ext  RESET
loop:
.include act.inc
    mov  act, best
    ext  STEP
    and  t, flag, 3            ; terminal state or time limit
    beq  t, 0, loop
    add  ep, ep, 1
    blt  ep, EPISODES, episode
    halt
