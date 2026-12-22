; Used by tb/dnn_engine_tb.v: one update at address 0, one action at address 32
.include network.inc
.include train.inc
    halt
.org 32
.include act.inc
    halt
