// Pipelined MAC: acc = sum of a*b. Latency: 3 clock edges (a_reg, mult_reg, acc)
module mac (
    input                    clk, rst, in_valid, in_first, in_last,
    input      signed [15:0] a, b,
    output reg signed [47:0] acc,
    output reg               out_valid
);
    reg signed [15:0] a_reg, b_reg;
    reg signed [31:0] mult_reg;
    reg valid_1, first_1, last_1;
    reg valid_2, first_2, last_2;

    always @(posedge clk) begin
        // Data: multiply, then load (first pair) or add
        a_reg    <= a;
        b_reg    <= b;
        mult_reg <= a_reg * b_reg;
        if (valid_2) acc <= first_2 ? mult_reg : acc + mult_reg;

        // Control: delayed to match the data
        {valid_1, first_1, last_1} <= {in_valid && !rst, in_first, in_last};
        {valid_2, first_2, last_2} <= {valid_1  && !rst, first_1,  last_1};
        out_valid <= valid_2 && last_2 && !rst;
    end
endmodule
