// Testbench for rtl/pe.v. Streams every case from tb/vectors/pe_vectors.txt
// back to back, with random idle cycles, and checks y and sum.
//
//   python3 model/gen_pe_vectors.py
//   iverilog -g2012 -o pe_sim rtl/mac.v rtl/pe.v tb/pe_tb.v && vvp pe_sim
`timescale 1ns / 1ps
module pe_tb;
    localparam MAX_CASES = 4096, MAX_PAIRS = 200000;

    reg clk = 0, rst = 1;
    always #5 clk = ~clk;                        // 100 MHz

    reg                in_valid = 0, in_first = 0, in_last = 0, relu = 0;
    reg  signed [15:0] x = 0, w = 0;
    reg  signed [47:0] bias = 0;
    wire signed [15:0] y;
    wire signed [47:0] sum;
    wire               out_valid;

    pe dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first),
            .in_last(in_last), .relu(relu), .x(x), .w(w), .bias(bias),
            .y(y), .sum(sum), .out_valid(out_valid));

    // Test vectors
    integer            n_cases, len [0:MAX_CASES-1], start [0:MAX_CASES-1];
    reg                c_relu [0:MAX_CASES-1];
    reg  signed [47:0] c_bias [0:MAX_CASES-1], exp_sum [0:MAX_CASES-1];
    reg  signed [15:0] exp_y [0:MAX_CASES-1], px [0:MAX_PAIRS-1], pw [0:MAX_PAIRS-1];

    integer fd, c, k, p, r, t1, t2;
    initial begin
        fd = $fopen("tb/vectors/pe_vectors.txt", "r");
        if (fd == 0) begin $display("missing tb/vectors/pe_vectors.txt"); $finish; end
        r = $fscanf(fd, "%d", n_cases);
        p = 0;
        for (c = 0; c < n_cases; c = c + 1) begin
            r = $fscanf(fd, "%d %d %d %d %d", len[c], t1, c_bias[c], t2, exp_sum[c]);
            c_relu[c] = t1;
            exp_y[c]  = t2;
            start[c]  = p;
            for (k = 0; k < len[c]; k = k + 1) begin
                r = $fscanf(fd, "%d %d", t1, t2);
                px[p] = t1;
                pw[p] = t2;
                p = p + 1;
            end
        end
        $fclose(fd);
    end

    // Checker: results come out in the same order the cases went in
    integer checked = 0, errors = 0;
    always @(negedge clk) if (out_valid) begin
        if (y !== exp_y[checked] || sum !== exp_sum[checked]) begin
            errors = errors + 1;
            if (errors <= 10)
                $display("case %0d: got y=%0d sum=%0d, expected y=%0d sum=%0d",
                         checked, y, sum, exp_y[checked], exp_sum[checked]);
        end
        checked = checked + 1;
    end

    // Driver: inputs change on the falling edge, so they are stable at the rising edge
    integer seed = 1;
    initial begin
        #1;
        repeat (3) @(negedge clk);
        rst = 0;
        for (c = 0; c < n_cases; c = c + 1)
            for (k = 0; k < len[c]; k = k + 1) begin
                while (($random(seed) & 7) == 0) begin   // idle cycle about 1 in 8
                    @(negedge clk);
                    in_valid = 0;
                    x = $random(seed);
                    w = $random(seed);
                end
                @(negedge clk);
                in_valid = 1;
                in_first = (k == 0);
                in_last  = (k == len[c] - 1);
                x = px[start[c] + k];
                w = pw[start[c] + k];
                bias = c_bias[c];
                relu = c_relu[c];
            end
        @(negedge clk);
        in_valid = 0;
        repeat (10) @(negedge clk);
        $display("PE test: %0d cases, %0d checked, %0d errors -> %s", n_cases, checked,
                 errors, (errors == 0 && checked == n_cases) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
