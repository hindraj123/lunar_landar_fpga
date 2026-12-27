; best action for the current observation -> r14
    obs  AO
    fwd  in=8 out=H w=W1 b=B1 h=AO to=A1 single
    fwd  in=H out=H w=W2 b=B2 h=A1 to=A2 single
    fwd  in=H out=4 w=W3 b=B3 h=A2 single last
