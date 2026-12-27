// KC705 board: 200 MHz differential clock, PLL, reset button (SW7) and pins. System: soc.v
module top #(
    parameter CLOCK_DIV = 10,                  // clock = 1000 MHz / CLOCK_DIV
    parameter FIRMWARE  = "firmware.hex"
) (
    input  clk200_p, clk200_n,
    input  cpu_reset,
    output serial_tx,
    output led0,                               // blinks while the system runs
    output led1                                // on while text is being sent
);
    wire clk_in, clk_pll, clk, fb, locked, tx;
    IBUFDS ibuf (.I(clk200_p), .IB(clk200_n), .O(clk_in));
    PLLE2_ADV #(.CLKIN1_PERIOD(5.0), .DIVCLK_DIVIDE(1), .CLKFBOUT_MULT(5), .CLKOUT0_DIVIDE(CLOCK_DIV),
        .STARTUP_WAIT("FALSE")) pll (.CLKIN1(clk_in), .CLKFBIN(fb), .CLKFBOUT(fb), .CLKOUT0(clk_pll),
        .LOCKED(locked), .RST(1'b0), .PWRDWN(1'b0));
    BUFG buf_clk (.I(clk_pll), .O(clk));

    // Reset ends in step with the clock, 16 clocks after the PLL locks or the button is released
    reg [15:0] rst_shift = 16'hffff;
    always @(posedge clk or negedge locked)
        if (!locked) rst_shift <= 16'hffff;
        else         rst_shift <= {rst_shift[14:0], cpu_reset};
    reg rst = 1;
    always @(posedge clk) rst <= |rst_shift[15:1];

    soc #(.UART_DIV(1000000000 / CLOCK_DIV / 115200), .FIRMWARE(FIRMWARE)) system (.clk(clk), .rst(rst),
        .uart_tx(tx), .heartbeat(led0));
    assign serial_tx = tx;
    assign led1      = !tx;
endmodule
