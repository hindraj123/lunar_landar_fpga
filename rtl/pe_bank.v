// One PE with its own weight and bias memories (its rows of W1, W2, W3).
// Memory reads take one clock, so in_* must arrive one cycle after w_addr/b_addr.
module pe_bank #(parameter N_WEIGHTS = 208, N_BIASES = 5) (
    input                    clk, rst,
    // Loading
    input                    wr_weight, wr_bias,
    input             [15:0] wr_addr,
    input      signed [31:0] wr_data,          // weight Q4.12, or bias with 22 fractional bits
    // Computing
    input             [15:0] w_addr, b_addr,
    input                    in_valid, in_first, in_last, relu,
    input      signed [15:0] x,
    output     signed [15:0] y,
    output     signed [47:0] sum,
    output                   out_valid
);
    localparam WA = $clog2(N_WEIGHTS), BA = $clog2(N_BIASES);

    reg signed [15:0] weights [0:N_WEIGHTS-1];
    reg signed [31:0] biases  [0:N_BIASES-1];
    reg signed [15:0] w;
    reg signed [31:0] bias;

    always @(posedge clk) begin
        if (wr_weight) weights[wr_addr[WA-1:0]] <= wr_data[15:0];
        if (wr_bias)   biases[wr_addr[BA-1:0]]  <= wr_data;
        w    <= weights[w_addr[WA-1:0]];
        bias <= biases[b_addr[BA-1:0]];
    end

    pe u_pe (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first),
             .in_last(in_last), .relu(relu), .x(x), .w(w),
             .bias({{16{bias[31]}}, bias}), .y(y), .sum(sum), .out_valid(out_valid));
endmodule
