// Optimizer for one parameter per clock: SGD with momentum, then the target
// network blend. Bit-exact with opt_step() in model/int_model.cpp.
//
//   mo' = sat(mo - round(mo/8) + round(grad >> s))   momentum 7/8
//   p'  = sat(p - round(mo'/2))                      learning rate 1/32
//   t'  = t + round((p' - t) / 1024)                 tau 1/1024
//
//   p, t   master weight and target, 28 fractional bits
//   mo     momentum, 24 fractional bits
//   grad   gradient summed over the batch of 64. The shift s includes the 2/64 of
//          the loss: 1 for the output layer (20 fractional bits), 3 for hidden (22).
//
// Shifts and adds only (no DSP). Latency: 11 clock edges, one parameter per clock.
module opt_lane (
    input                    clk,
    input                    out_layer,
    input      signed [47:0] grad,
    input      signed [31:0] p, mo, t,
    output     signed [31:0] p_new, mo_new, t_new,
    output reg signed [15:0] w_new, tw_new     // Q4.12 copies for the PEs
);
    function signed [15:0] view(input signed [31:0] v);      // round(v >> 16), saturated
        reg signed [32:0] r;
        begin
            r    = v + 33'sd32768;
            view = (r[32] != r[31]) ? 16'sd32767 : r[31:16];
        end
    endfunction

    // Values that wait for a later stage: x_d[n] is valid after n edges
    reg signed [31:0] p_d [1:5], t_d [1:9], mo_d [4:11], pn_d [7:11];
    reg signed [31:0] t_10, t_11;

    reg signed [48:0] g_1, g_2;
    reg signed [31:0] mo_1, decay_1;
    reg signed [32:0] kept_2;
    reg signed [49:0] v_3;
    reg signed [32:0] step_5;
    reg signed [33:0] sum_6;
    reg signed [32:0] diff_8, blend_9;

    wire signed [48:0] g_wide    = grad;
    wire signed [32:0] mo_wide   = mo;
    wire signed [32:0] mo_4_wide = mo_d[4];
    wire signed [33:0] diff_wide = diff_8;

    integer i;
    always @(posedge clk) begin
        p_d[1] <= p;
        t_d[1] <= t;
        for (i = 2; i <= 5;  i = i + 1) p_d[i]  <= p_d[i-1];
        for (i = 2; i <= 9;  i = i + 1) t_d[i]  <= t_d[i-1];
        for (i = 5; i <= 11; i = i + 1) mo_d[i] <= mo_d[i-1];
        for (i = 8; i <= 11; i = i + 1) pn_d[i] <= pn_d[i-1];

        // 1-4: momentum
        g_1     <= out_layer ? (g_wide + 49'sd1) >>> 1 : (g_wide + 49'sd4) >>> 3;
        mo_1    <= mo;
        decay_1 <= (mo_wide + 33'sd4) >>> 3;
        g_2     <= g_1;
        kept_2  <= mo_1 - decay_1;
        v_3     <= kept_2 + g_2;
        mo_d[4] <= (v_3 > 50'sd2147483647)  ? 32'h7fffffff :
                   (v_3 < -50'sd2147483648) ? 32'h80000000 : v_3[31:0];
        // 5-7: weight
        step_5  <= (mo_4_wide + 33'sd1) >>> 1;
        sum_6   <= p_d[5] - step_5;
        pn_d[7] <= (sum_6 > 34'sd2147483647)  ? 32'h7fffffff :
                   (sum_6 < -34'sd2147483648) ? 32'h80000000 : sum_6[31:0];
        // 8-10: target. The blend lies between t and p', so it cannot overflow.
        diff_8  <= pn_d[7] - t_d[7];
        blend_9 <= (diff_wide + 34'sd512) >>> 10;
        t_10    <= t_d[9] + blend_9;
        // 11: copies for the PEs
        t_11    <= t_10;
        w_new   <= view(pn_d[10]);
        tw_new  <= view(t_10);
    end
    assign p_new  = pn_d[11];
    assign mo_new = mo_d[11];
    assign t_new  = t_11;
endmodule
