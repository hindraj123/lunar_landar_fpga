; Network 8 -> H -> H -> 4 (H up to 64) and where everything is stored
H   = 64
P   = (H + 31) // 32       ; passes per hidden layer
W1  = 0                    ; weights: inputs x passes per layer
W2  = W1 + 8 * P
W3  = W2 + H * P
B1  = 0
B2  = B1 + P
B3  = B2 + P
; activation rows
H1  = 0
H2  = 128
S   = 256                  ; batch: s, then s' (fixed by the loading hardware)
SN  = 320
AO  = 384                  ; acting: observation and hidden layers
A1  = 386
A2  = 388
; error rows
D1  = 0
D2  = 128
D3  = 256
