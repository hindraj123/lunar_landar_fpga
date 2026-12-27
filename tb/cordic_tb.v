// Testbench for rtl/cordic.v: one case per clock, both outputs compared with the
// integer model.
//
//   ./int_model cordic=1            (writes tb/vectors/cordic.txt, see model/int_model.cpp)
//   iverilog -g2012 -o cordic_sim rtl/cordic.v tb/cordic_tb.v && vvp cordic_sim
`timescale 1ns / 1ps
module cordic_tb;
    localparam LAT = 25;                         // N + 5 clock edges from input to output
    reg clk = 0;
    always #5 clk = ~clk;

    reg                vec = 0;
    reg  signed [31:0] din1 = 0, din2 = 0;
    wire signed [31:0] out1, out2;
    cordic dut (.clk(clk), .vec(vec), .din1(din1), .din2(din2), .out1(out1), .out2(out2));

    reg signed [31:0] e1 [0:LAT];                // expected outputs, delayed with the data
    reg signed [31:0] e2 [0:LAT];
    reg [LAT:0] exp_valid = 0;
    integer fd, r, i, mode, sent = 0, checked = 0, errors = 0, rot = 0, mag = 0;
    reg signed [31:0] a, b, x1, x2;

    initial begin
        fd = $fopen("tb/vectors/cordic.txt", "r");
        if (fd == 0) begin $display("missing test vectors"); $finish; end
        r = 5;
        while (r == 5 || |exp_valid) begin
            @(negedge clk);
            if (exp_valid[LAT-1]) begin          // LAT edges after its input
                checked = checked + 1;
                if (out1 !== e1[LAT-1] || out2 !== e2[LAT-1]) begin
                    errors = errors + 1;
                    if (errors <= 5)
                        $display("case %0d: got %0d %0d expected %0d %0d", checked, out1, out2, e1[LAT-1], e2[LAT-1]);
                end
            end
            for (i = LAT; i > 0; i = i - 1) begin e1[i] = e1[i-1]; e2[i] = e2[i-1]; end
            exp_valid = exp_valid << 1;
            if (r == 5) begin
                r = $fscanf(fd, "%d %d %d %d %d", mode, a, b, x1, x2);
                if (r == 5) begin
                    vec = mode[0]; din1 = a; din2 = b;
                    e1[0] = x1; e2[0] = x2; exp_valid[0] = 1;
                    sent = sent + 1; if (mode == 0) rot = rot + 1; else mag = mag + 1;
                end else begin
                    vec = 0; din1 = 0; din2 = 0;
                end
            end
        end
        $fclose(fd);
        if (errors == 0) $display("PASS: %0d cases (%0d sin/cos, %0d magnitude), all outputs bit-exact", checked, rot, mag);
        else $display("FAIL: %0d of %0d cases differ", errors, checked);
        $finish;
    end
endmodule
