// Testbench for rtl/accel.v (control unit and DNN engine) running
// programs/test.asm: complete training updates on real and synthetic
// batches. After each one, every master weight, momentum and target weight is
// compared with the integer model, then 20 acting cases use the new weights.
//
//   ./int_model vec=1 npe=32        (see model/int_model.cpp)
//   python3 scripts/assemble.py programs/test.asm programs/test.hex
//   $ verilator --binary --timing -Wno-fatal -Wno-lint --top-module dnn_engine_tb -Mdir <dir> \
//     rtl/{mac,pe,opt_lane,optimizer,dnn_engine,control,accel}.v tb/dnn_engine_tb.v \
//     && <dir>/Vdnn_engine_tb && <dir>/Vdnn_engine_tb +file=tb/vectors/dnn_engine_big.txt
// The second file starts from weights 4 times larger, to exercise saturation.
`timescale 1ns / 1ps
module dnn_engine_tb;
    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg                wr_en = 0, ld_valid = 0, ld_next = 0, ld_done = 0, start = 0, prog_we = 0, seed_we = 0;
    reg                ext_done = 0, ext_rng_step = 0;
    reg  [3:0]         ext_flags = 0;
    reg  [7:0]         prog_addr = 0, start_pc = 0, rd_addr = 0;
    reg  [4:0]         rd_pe = 0;
    reg  [31:0]        seed = 0;
    reg  [63:0]        prog_data = 0, prog [0:255];
    reg  [7:0]         wr_pe = 0;
    reg  [15:0]        wr_addr = 0;
    reg  signed [31:0] wr_data = 0;
    reg  [5:0]         ld_idx = 0;
    reg  [127:0]       ld_obs = 0, obs = 0;
    reg  [1:0]         ld_action = 0;
    reg  signed [15:0] ld_reward = 0;
    wire               busy, done;
    wire [1:0]         action, best_action;
    wire               ext_start;
    wire [3:0]         ext_cmd;
    wire [31:0]        rng, rd_data;
    wire [191:0]       q;
    accel dut (.*);

    reg  [32*96-1:0] mem_row;
    reg  [7:0]       mem_addr = 0;
    genvar k;
    generate for (k = 0; k < 32; k = k + 1) begin : g_look
        always @* mem_row[k*96 +: 96] = dut.dnn.opt.g_lane[k].state[mem_addr];
    end endgenerate

    integer fd, r, n, u, i, m, updates, errors = 0, bad, states = 0, acts = 0, cycles, train_cycles = 0, act_cycles = 0;
    integer t_pe, t_addr, t_v, t_a, t_d;
    reg signed [31:0] t_p, t_mo, t_t;
    reg signed [47:0] t_q;
    string name;
    reg [127:0] s0, s1;
    reg [191:0] exp_q;

    task wait_done;
        begin
            cycles = 1;
            while (!done && cycles < 200000) begin @(negedge clk); cycles = cycles + 1; end
            if (!done) begin $display("time-out -> FAIL"); $finish; end
        end
    endtask

    initial begin
        if (!$value$plusargs("file=%s", name)) name = "tb/vectors/dnn_engine.txt";
        fd = $fopen(name, "r");
        if (fd == 0) begin $display("missing test vectors"); $finish; end
        repeat (3) @(negedge clk);
        rst = 0;
        $readmemh("programs/test.hex", prog);
        for (i = 0; i < 64; i = i + 1) begin @(negedge clk); prog_we = 1; prog_addr = i[7:0]; prog_data = prog[i]; end
        @(negedge clk);
        prog_we = 0;
        r = $fscanf(fd, "%d", n);
        for (i = 0; i < n; i = i + 1) begin
            r = $fscanf(fd, "%d %d %d %d %d", t_pe, t_addr, t_p, t_mo, t_t);
            @(negedge clk);
            wr_en = 1; wr_pe = t_pe[7:0]; wr_addr = t_addr[15:0]; wr_data = t_p;
        end
        @(negedge clk);
        wr_en = 0;
        r = $fscanf(fd, "%d", updates);
        for (u = 0; u < updates; u = u + 1) begin
            for (i = 0; i < 64; i = i + 1) begin
                for (m = 0; m < 8; m = m + 1) begin r = $fscanf(fd, "%d", t_v); s0[m*16 +: 16] = t_v[15:0]; end
                for (m = 0; m < 8; m = m + 1) begin r = $fscanf(fd, "%d", t_v); s1[m*16 +: 16] = t_v[15:0]; end
                r = $fscanf(fd, "%d %d %d", t_v, t_a, t_d);
                @(negedge clk);
                ld_valid = 1; ld_next = 0; ld_idx = i[5:0]; ld_obs = s0;
                ld_reward = t_v[15:0]; ld_action = t_a[1:0]; ld_done = t_d[0];
                @(negedge clk);
                ld_next = 1; ld_obs = s1; ld_reward = 16'h5555; ld_action = ~ld_action; ld_done = !ld_done;
            end
            @(negedge clk);
            ld_valid = 0; start_pc = 0; start = 1;
            @(negedge clk);
            start = 0;
            wait_done;
            train_cycles = cycles;

            r = $fscanf(fd, "%d", n);
            bad = 0;
            for (i = 0; i < n; i = i + 1) begin
                r = $fscanf(fd, "%d %d %d %d %d", t_pe, t_addr, t_p, t_mo, t_t);
                mem_addr = t_addr[7:0];
                #0.001;
                if (r != 5 || mem_row[t_pe*96 +: 96] !== {t_p, t_mo, t_t}) begin
                    bad = bad + 1;
                    if (bad <= 3) $display("update %0d pe %0d addr %0d: got %h expected %h", u, t_pe, t_addr,
                                           mem_row[t_pe*96 +: 96], {t_p, t_mo, t_t});
                end
                states = states + 1;
            end
            errors = errors + bad;
            for (i = 0; i < 20; i = i + 1) begin
                for (m = 0; m < 8; m = m + 1) begin r = $fscanf(fd, "%d", t_v); s0[m*16 +: 16] = t_v[15:0]; end
                for (m = 0; m < 4; m = m + 1) begin r = $fscanf(fd, "%d", t_q); exp_q[m*48 +: 48] = t_q; end
                r = $fscanf(fd, "%d", t_a);
                @(negedge clk);
                obs = s0; start_pc = 32; start = 1;
                @(negedge clk);
                start = 0;
                wait_done;
                act_cycles = cycles;
                acts = acts + 1;
                if (r != 1 || q !== exp_q || best_action !== t_a[1:0]) begin
                    errors = errors + 1;
                    if (bad < 3) $display("update %0d act %0d: q %h expected %h", u, i, q, exp_q);
                    bad = bad + 1;
                end
            end
            $display("update %0d: %0d mismatches", u, bad);
        end
        $display("DNN engine: %0d updates (%0d parameter states), %0d acting cases, %0d errors, %0d cycles per update, %0d per action -> %s",
                 updates, states, acts, errors, train_cycles, act_cycles,
                 (errors == 0 && updates >= 3 && states == updates * 4996 && acts == updates * 20) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
