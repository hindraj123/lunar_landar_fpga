; one DQN update on the loaded batch (the target network is blended by the optimizer)
    fwd  in=8 out=H w=W1 b=B1 h=SN to=H1 target
    fwd  in=H out=H w=W2 b=B2 h=H1 to=H2 target
    fwd  in=H out=4 w=W3 b=B3 h=H2 target last
    fwd  in=8 out=H w=W1 b=B1 h=S  to=H1
    fwd  in=H out=H w=W2 b=B2 h=H1 to=H2
    fwd  in=H out=4 w=W3 b=B3 h=H2 to=D3 last
    bwd  in=H out=4 w=W3 b=B3 h=H2 d=D3 to=D2 last
    grad in=H out=4 w=W3 b=B3 h=H2 d=D3 last
    bwd  in=H out=H w=W2 b=B2 h=H1 d=D2 to=D1
    grad in=H out=H w=W2 b=B2 h=H1 d=D2
    grad in=8 out=H w=W1 b=B1 h=S  d=D1
