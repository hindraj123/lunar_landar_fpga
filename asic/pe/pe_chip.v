// rtl/pe.v with unsigned ports: the timing tool of the chip flow (OpenSTA) cannot
// read "input signed" in the synthesized netlist. The bits and the logic are the same.
module pe_chip (
    input         clk, rst,
    input         in_valid, in_first, in_last, relu,
    input  [15:0] x, w,
    input  [47:0] bias,
    output [15:0] y,
    output [47:0] sum,
    output        out_valid
);
    pe u_pe (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(in_first), .in_last(in_last), .relu(relu),
             .x(x), .w(w), .bias(bias), .y(y), .sum(sum), .out_valid(out_valid));
endmodule
