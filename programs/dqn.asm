; Complete DQN training run. Same order of random numbers as model/int_model.cpp.
.include network.inc
EPISODES = 1000
EPS0     = 65536           ; exploration probability x 65536
; ext commands
RESET = 0                  ; new episode, first observation
STEP  = 1                  ; one physics step with the action in r13
STORE = 2                  ; write (s, a, r, s', done) to the replay buffer
BATCH = 3                  ; load 64 random samples
; registers
eps  = "r1"
ep   = "r2"
step = "r3"
t    = "r4"
u    = "r5"
act  = "r13"
best = "r14"
flag = "r15"               ; bit 0: terminal state, bit 1: episode over

    mov  eps, EPS0
    mov  ep, 0
    mov  step, 0
episode:
    ext  RESET
loop:
    rand u
    and  t, u, 0xffff
    bge  t, eps, greedy
    shr  act, u, 30
    jmp  physics
greedy:
.include act.inc
    mov  act, best
physics:
    ext  STEP
    ext  STORE
    add  step, step, 1
    and  t, step, 3        ; train every 4 steps, once 64 samples exist
    bne  t, 0, next
    blt  step, 64, next
    ext  BATCH
.include train.inc
next:
    and  t, flag, 2
    beq  t, 0, loop
    mulshr t, eps, 41, 13  ; eps = max(0.01, 0.995 eps)
    sub  eps, eps, t
    max  eps, eps, 655
    add  ep, ep, 1
    blt  ep, EPISODES, episode
    halt
