// Testbench for rtl/act_engine.v: loads the weights, then checks the Q values
// and action of every case against the fixed-point model.
//
//   python3 model/gen_act_vectors.py 32
//   iverilog -g2012 -P act_engine_tb.N_PE=32 -o act_sim rtl/*.v tb/act_engine_tb.v && vvp act_sim
`timescale 1ns / 1ps
module act_engine_tb;
    parameter N_PE = 32;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;                        // 100 MHz

    reg                wr_weight = 0, wr_bias = 0, start = 0;
    reg         [7:0]  wr_pe = 0;
    reg         [15:0] wr_addr = 0;
    reg  signed [31:0] wr_data = 0;
    reg         [127:0] obs = 0;
    wire               busy, done;
    wire        [1:0]  action;
    wire        [191:0] q;

    act_engine #(.N_PE(N_PE)) dut (.clk(clk), .rst(rst),
        .wr_weight(wr_weight), .wr_bias(wr_bias), .wr_pe(wr_pe), .wr_addr(wr_addr),
        .wr_data(wr_data), .start(start), .obs(obs), .busy(busy), .done(done),
        .action(action), .q(q));

    integer fd, r, n, c, i, t_bias, t_pe, t_addr, t_val, t_act;
    integer cycles, min_cycles = 1000000, max_cycles = 0, errors = 0, checked = 0;
    reg signed [47:0] t_q;
    reg [191:0] exp_q;

    initial begin
        fd = $fopen($sformatf("tb/vectors/act_npe%0d.txt", N_PE), "r");
        if (fd == 0) begin $display("missing test vectors for N_PE=%0d", N_PE); $finish; end
        repeat (3) @(negedge clk);
        rst = 0;

        r = $fscanf(fd, "%d", n);
        for (i = 0; i < n; i = i + 1) begin
            r = $fscanf(fd, "%d %d %d %d", t_bias, t_pe, t_addr, t_val);
            @(negedge clk);
            wr_weight = !t_bias;
            wr_bias   = t_bias;
            wr_pe     = t_pe;
            wr_addr   = t_addr;
            wr_data   = t_val;
        end
        @(negedge clk);
        {wr_weight, wr_bias} = 0;

        r = $fscanf(fd, "%d", n);
        for (c = 0; c < n; c = c + 1) begin
            for (i = 0; i < 8; i = i + 1) begin
                r = $fscanf(fd, "%d", t_val);
                obs[i*16 +: 16] = t_val;
            end
            for (i = 0; i < 4; i = i + 1) begin
                r = $fscanf(fd, "%d", t_q);
                exp_q[i*48 +: 48] = t_q;
            end
            r = $fscanf(fd, "%d", t_act);

            start = 1;
            @(negedge clk);
            start  = 0;
            obs    = {4{$random}};               // the engine must have kept its own copy
            cycles = 1;
            while (done !== 1 && cycles < 5000) begin
                @(negedge clk);
                cycles = cycles + 1;
            end
            if (done !== 1 || q !== exp_q || action !== t_act[1:0]) begin
                errors = errors + 1;
                if (errors <= 5) $display("case %0d: done=%b action=%0d (expected %0d) q=%h (expected %h)",
                                          c, done, action, t_act, q, exp_q);
            end
            checked = checked + 1;
            if (cycles < min_cycles) min_cycles = cycles;
            if (cycles > max_cycles) max_cycles = cycles;
        end
        $display("Acting engine, %0d PEs: %0d checked, %0d errors, %0d-%0d cycles per action -> %s",
                 N_PE, checked, errors, min_cycles, max_cycles,
                 (errors == 0 && checked == n && n > 0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
