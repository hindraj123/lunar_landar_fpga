// Testbench for rtl/optimizer.v: replays the first updates of a training run.
// Checks every value sent to the PEs, then the whole memory at the end.
//
//   ./int_model vec=1 npe=32        (see model/int_model.cpp)
//   iverilog -g2012 -P optimizer_tb.N_PE=32 -o opt_sim rtl/opt*.v tb/optimizer_tb.v && vvp opt_sim
`timescale 1ns / 1ps
module optimizer_tb;
    parameter N_PE = 32;
    localparam PASSES = 64 / N_PE, N_WEIGHTS = PASSES * 72 + 64, N_BIASES = 2 * PASSES + 1;
    localparam DEPTH = N_WEIGHTS + N_BIASES;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;

    reg                 wr_en = 0, g_valid = 0, g_out_layer = 0;
    reg  [7:0]          wr_pe = 0;
    reg  [15:0]         wr_addr = 0, g_addr = 0;
    reg  signed [31:0]  wr_data = 0;
    reg  [N_PE-1:0]     g_mask = 0;
    reg  [N_PE*48-1:0]  grad = 0;
    wire                busy, up_valid, up_is_bias;
    wire [15:0]         up_addr;
    wire [N_PE-1:0]     up_mask;
    wire [N_PE*32-1:0]  up_online, up_target;

    optimizer #(.N_PE(N_PE), .N_WEIGHTS(N_WEIGHTS), .N_BIASES(N_BIASES)) dut (.clk(clk), .rst(rst),
        .wr_en(wr_en), .wr_pe(wr_pe), .wr_addr(wr_addr), .wr_data(wr_data),
        .g_valid(g_valid), .g_out_layer(g_out_layer), .g_addr(g_addr), .g_mask(g_mask), .grad(grad),
        .busy(busy), .up_valid(up_valid), .up_is_bias(up_is_bias), .up_addr(up_addr),
        .up_mask(up_mask), .up_online(up_online), .up_target(up_target));

    // Expected rows, written when sent and read when they come out
    reg [15:0]        e_addr [0:4095];
    reg [N_PE-1:0]    e_mask [0:4095];
    reg [N_PE*32-1:0] e_on [0:4095], e_tg [0:4095];
    integer head = 0, tail = 0, errors = 0, values = 0, j;
    always @(negedge clk) if (up_valid) begin
        if (tail >= head || up_mask !== e_mask[tail] || up_addr + (up_is_bias ? N_WEIGHTS : 0) !== e_addr[tail])
            errors = errors + 1;
        for (j = 0; j < N_PE; j = j + 1) if (e_mask[tail][j]) begin
            values = values + 1;
            if (up_online[j*32 +: 32] !== e_on[tail][j*32 +: 32] || up_target[j*32 +: 32] !== e_tg[tail][j*32 +: 32]) begin
                errors = errors + 1;
                if (errors <= 5) $display("addr %0d lane %0d: online %h (%h) target %h (%h)", up_addr, j,
                    up_online[j*32 +: 32], e_on[tail][j*32 +: 32], up_target[j*32 +: 32], e_tg[tail][j*32 +: 32]);
            end
        end
        tail = tail + 1;
    end

    // Final state of every lane, taken from inside the design
    reg  [N_PE*96-1:0] mem_row;
    reg  [15:0]        mem_addr;
    genvar k;
    generate for (k = 0; k < N_PE; k = k + 1) begin : g_look
        always @* mem_row[k*96 +: 96] = dut.g_lane[k].state[mem_addr];
    end endgenerate

    integer fd, r, n, i, u, rows, updates, lanes, t_ol, t_addr, t_pe, state_checked = 0;
    reg signed [47:0] t_g;
    reg signed [31:0] t_p, t_mo, t_t, t_on, t_tg;
    initial begin
        fd = $fopen($sformatf("tb/vectors/opt_npe%0d.txt", N_PE), "r");
        if (fd == 0) begin $display("missing test vectors for N_PE=%0d", N_PE); $finish; end
        repeat (3) @(negedge clk);
        rst = 0;
        r = $fscanf(fd, "%d", n);
        for (i = 0; i < n; i = i + 1) begin
            r = $fscanf(fd, "%d %d %d %d %d", t_pe, t_addr, t_p, t_mo, t_t);
            @(negedge clk);
            wr_en = 1; wr_pe = t_pe; wr_addr = t_addr; wr_data = t_p;
        end
        @(negedge clk) wr_en = 0;

        r = $fscanf(fd, "%d %d", updates, rows);
        for (u = 0; u < updates; u = u + 1) begin
            for (i = 0; i < rows; i = i + 1) begin
                @(negedge clk);
                while (u > 0 && ($random & 7) == 0) begin     // first update without gaps
                    g_valid = 0; g_addr = $random; grad = {N_PE*2{$random}};
                    @(negedge clk);
                end
                r = $fscanf(fd, "%d %d %d", t_ol, t_addr, lanes);
                g_valid = 1; g_out_layer = t_ol; g_addr = t_addr; g_mask = 0;
                for (j = 0; j < N_PE; j = j + 1) grad[j*48 +: 48] = {$random, $random};
                begin : fill
                    integer q;
                    for (q = 0; q < lanes; q = q + 1) begin
                        r = $fscanf(fd, "%d %d %d", t_g, t_on, t_tg);
                        g_mask[q] = 1; grad[q*48 +: 48] = t_g;
                        e_on[head][q*32 +: 32] = t_on; e_tg[head][q*32 +: 32] = t_tg;
                    end
                end
                e_addr[head] = t_addr; e_mask[head] = g_mask;
                head = head + 1;
            end
            @(negedge clk) g_valid = 0;
            while (busy) @(negedge clk);
        end
        repeat (2) @(negedge clk);

        r = $fscanf(fd, "%d", n);
        for (i = 0; i < n; i = i + 1) begin
            r = $fscanf(fd, "%d %d %d %d %d", t_pe, t_addr, t_p, t_mo, t_t);
            mem_addr = t_addr; #1;
            if (r != 5 || mem_row[t_pe*96 +: 96] !== {t_p, t_mo, t_t}) errors = errors + 1;
            state_checked = state_checked + 1;
        end
        $display("Optimizer, %0d PEs: %0d updates of %0d rows, %0d values and %0d final states checked, %0d errors -> %s",
                 N_PE, updates, rows, values, state_checked, errors,
                 (errors == 0 && tail == head && head == updates * rows && values == updates * n && n == 4996) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
