// Testbench for rtl/opt_lane.v: one case per clock, every output compared with
// the integer model.
//
//   ./int_model vec=1 npe=32        (see model/int_model.cpp)
//   iverilog -g2012 -o lane_sim rtl/opt_lane.v tb/opt_lane_tb.v && vvp lane_sim
`timescale 1ns / 1ps
module opt_lane_tb;
    localparam LAT = 11;
    reg clk = 0;
    always #5 clk = ~clk;

    reg                out_layer = 0;
    reg  signed [47:0] grad = 0;
    reg  signed [31:0] p = 0, mo = 0, t = 0;
    wire signed [31:0] p_new, mo_new, t_new;
    wire signed [15:0] w_new, tw_new;
    opt_lane dut (.clk(clk), .out_layer(out_layer), .grad(grad), .p(p), .mo(mo), .t(t),
                  .p_new(p_new), .mo_new(mo_new), .t_new(t_new), .w_new(w_new), .tw_new(tw_new));

    reg [127:0] exp [0:LAT];                     // expected outputs, delayed with the data
    reg [LAT:0] exp_valid = 0;
    wire [127:0] got = {p_new, mo_new, t_new, w_new, tw_new};
    reg signed [31:0] ep, em, et, ew, etw;
    integer fd, r, i, sent = 0, checked = 0, errors = 0, mo_sat = 0, p_sat = 0, w_sat = 0;

    initial begin
        fd = $fopen("tb/vectors/opt_lane.txt", "r");
        if (fd == 0) begin $display("missing test vectors"); $finish; end
        r = 10;
        while (r == 10 || |exp_valid) begin
            @(negedge clk);
            if (exp_valid[LAT-1]) begin          // LAT edges after its input
                checked = checked + 1;
                if (got !== exp[LAT-1]) begin
                    errors = errors + 1;
                    if (errors <= 5) $display("case %0d: got %h expected %h", checked, got, exp[LAT-1]);
                end
            end
            for (i = LAT; i > 0; i = i - 1) exp[i] = exp[i-1];
            exp_valid = exp_valid << 1;
            if (r == 10) begin
                r = $fscanf(fd, "%d %d %d %d %d %d %d %d %d %d", out_layer, grad, p, mo, t, ep, em, et, ew, etw);
                if (r == 10) begin
                    exp[0] = {ep, em, et, ew[15:0], etw[15:0]};
                    exp_valid[0] = 1;
                    sent = sent + 1;
                    if (em == 32'sh7fffffff || em == 32'sh80000000) mo_sat = mo_sat + 1;
                    if (ep == 32'sh7fffffff || ep == 32'sh80000000) p_sat  = p_sat + 1;
                    if (ew == 32767 || ew == -32768)                w_sat  = w_sat + 1;
                end
            end
        end
        $display("Optimizer lane: %0d checked, %0d errors (at limit: momentum %0d, weight %0d, PE copy %0d) -> %s",
                 checked, errors, mo_sat, p_sat, w_sat, (errors == 0 && checked == sent && sent > 0) ? "PASS" : "FAIL");
        $finish;
    end
endmodule
