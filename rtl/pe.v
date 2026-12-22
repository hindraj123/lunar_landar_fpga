// Processing element: one neuron's dot product, then bias, rounding,
// saturation and optional ReLU. Bit-exact with model/dnn_fixed.py.
//
//   x     data,    Q6.10   (16-bit signed)
//   w     weight,  Q4.12   (16-bit signed)
//   bias  at the product scale, 22 fractional bits; give it on the in_last cycle
//   sum   acc + bias, full width (used for Q values)
//   y     round(sum >> 12), saturated to 16 bits, ReLU if relu was 1 on in_last
//
// Latency: y and sum are valid 5 clock edges after the in_last pair.
module pe #(parameter W_FRAC = 12) (
    input                    clk, rst,
    input                    in_valid, in_first, in_last, relu,
    input      signed [15:0] x, w,
    input      signed [47:0] bias,
    output reg signed [15:0] y,
    output reg signed [47:0] sum,
    output reg               out_valid
);
    // Stages 1-3: multiply-accumulate
    wire signed [47:0] acc;
    wire               acc_valid;
    mac u_mac (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first),
               .in_last(in_last), .a(x), .b(w), .acc(acc), .out_valid(acc_valid));

    // Bias and ReLU flag travel alongside the MAC pipeline
    reg signed [47:0] bias_1, bias_2, bias_3;
    reg               relu_1, relu_2, relu_3;

    // Stage 4: add bias, plus half an LSB for rounding
    reg signed [47:0] sum_4, rounded_4;
    reg               relu_4, valid_4;
    wire signed [47:0] shifted = rounded_4 >>> W_FRAC;

    always @(posedge clk) begin
        {bias_1, bias_2, bias_3} <= {bias, bias_1, bias_2};
        {relu_1, relu_2, relu_3} <= {relu, relu_1, relu_2};

        sum_4     <= acc + bias_3;
        rounded_4 <= acc + bias_3 + (48'sd1 <<< (W_FRAC - 1));
        relu_4    <= relu_3;
        valid_4   <= acc_valid && !rst;

        // Stage 5: saturate to 16 bits, then ReLU
        if (relu_4 && shifted < 0)  y <= 16'sd0;
        else if (shifted > 32767)   y <= 16'sd32767;
        else if (shifted < -32768)  y <= -16'sd32768;
        else                        y <= shifted[15:0];
        sum       <= sum_4;
        out_valid <= valid_4 && !rst;
    end
endmodule
