// System for the Kintex-7, which has no ARM: a VexRiscv RISC-V processor (RV32IM) runs
// sw/main.c and controls the unchanged accelerator rtl/lander_axi.v.
//
//   0x00000000  RAM, 64 KB: program and data, loaded with the bitstream
//   0x43C00000  accelerator registers (same address as on the ZC702)
//   0xF0000000  UART: write a byte to send it; read bit 0 = busy
//
// The replay buffer is in block RAM (replay_ram.v): 2^REPLAY_LOG2 samples.
module soc #(
    parameter UART_DIV    = 868,               // clocks per bit
    parameter REPLAY_LOG2 = 14,
    parameter FIRMWARE    = "firmware.hex"
) (
    input      clk, rst,
    output     uart_tx,
    output reg heartbeat
);
    // ---------------- Processor ----------------
    wire        i_cyc, i_stb, d_cyc, d_stb, d_we;
    wire [29:0] i_adr, d_adr;                  // word addresses
    wire [31:0] d_wdata;
    wire [3:0]  d_sel;
    reg         i_ack;
    reg  [31:0] i_rdata;
    wire        d_ack;
    wire [31:0] d_rdata;
    VexRiscv cpu (.clk(clk), .reset(rst), .externalResetVector(32'd0), .timerInterrupt(1'b0),
        .softwareInterrupt(1'b0), .externalInterruptArray(32'd0),
        .iBusWishbone_CYC(i_cyc), .iBusWishbone_STB(i_stb), .iBusWishbone_ACK(i_ack), .iBusWishbone_WE(),
        .iBusWishbone_ADR(i_adr), .iBusWishbone_DAT_MISO(i_rdata), .iBusWishbone_DAT_MOSI(),
        .iBusWishbone_SEL(), .iBusWishbone_ERR(1'b0), .iBusWishbone_CTI(), .iBusWishbone_BTE(),
        .dBusWishbone_CYC(d_cyc), .dBusWishbone_STB(d_stb), .dBusWishbone_ACK(d_ack), .dBusWishbone_WE(d_we),
        .dBusWishbone_ADR(d_adr), .dBusWishbone_DAT_MISO(d_rdata), .dBusWishbone_DAT_MOSI(d_wdata),
        .dBusWishbone_SEL(d_sel), .dBusWishbone_ERR(1'b0), .dBusWishbone_CTI(), .dBusWishbone_BTE());

    wire d_req    = d_cyc && d_stb;
    wire is_ram   = d_adr[29:26] == 4'h0;
    wire is_accel = d_adr[29:26] == 4'h4;
    wire is_uart  = d_adr[29:26] == 4'hF;

    // ---------------- RAM: one port for instructions, one for data ----------------
    (* ram_style = "block" *) reg [31:0] ram [0:16383];
    initial $readmemh(FIRMWARE, ram);
    reg  [31:0] ram_q;
    reg         ram_ack;
    wire        ram_req = d_req && is_ram && !ram_ack;
    integer     k;
    always @(posedge clk) begin
        i_rdata <= ram[i_adr[13:0]];
        i_ack   <= i_cyc && i_stb && !i_ack && !rst;
        ram_ack <= ram_req && !rst;
        ram_q   <= ram[d_adr[13:0]];
        for (k = 0; k < 4; k = k + 1)
            if (ram_req && d_we && d_sel[k]) ram[d_adr[13:0]][8*k +: 8] <= d_wdata[8*k +: 8];
    end

    // ---------------- Accelerator registers: Wishbone to AXI4-Lite ----------------
    reg         valid, waiting, accel_ack;     // address offered; answer pending
    reg  [31:0] accel_q;
    wire        awready, arready, bvalid, rvalid;
    wire [31:0] rdata;
    always @(posedge clk) begin
        accel_ack <= 0;
        if (rst) {valid, waiting} <= 0;
        else if (waiting) begin
            if (d_we ? awready : arready) valid <= 0;
            if (d_we ? bvalid : rvalid) begin
                waiting   <= 0;
                accel_ack <= 1;
                accel_q   <= rdata;
            end
        end else if (d_req && is_accel && !accel_ack) {valid, waiting} <= 2'b11;
    end

    // ---------------- UART: 8 data bits, no parity, 1 stop bit ----------------
    reg  [9:0]  tx_shift;
    reg  [3:0]  tx_left;                       // bits left, 0 = idle
    reg  [15:0] tx_count;
    reg         uart_ack;
    assign uart_tx = tx_shift[0];
    always @(posedge clk) begin
        uart_ack <= d_req && is_uart && !uart_ack && !rst;
        if (rst) begin
            tx_shift <= 10'h3ff;
            tx_left  <= 0;
            tx_count <= 0;
        end else if (tx_left != 0) begin
            tx_count <= tx_count + 16'd1;
            if (tx_count == UART_DIV - 1) begin
                tx_count <= 0;
                tx_shift <= {1'b1, tx_shift[9:1]};
                tx_left  <= tx_left - 4'd1;
            end
        end else if (d_req && is_uart && d_we && !uart_ack) begin
            tx_shift <= {1'b1, d_wdata[7:0], 1'b0};
            tx_left  <= 10;
        end
    end

    // Any other address reads 0, so that a wrong pointer cannot stop the processor
    reg none_ack;
    always @(posedge clk) none_ack <= d_req && !is_ram && !is_accel && !is_uart && !none_ack && !rst;
    assign d_ack   = ram_ack || accel_ack || uart_ack || none_ack;
    assign d_rdata = ram_ack ? ram_q : accel_ack ? accel_q : uart_ack ? {31'd0, tx_left != 0} : 32'd0;

    reg [25:0] beat;
    always @(posedge clk) begin
        beat      <= rst ? 26'd0 : beat + 26'd1;
        heartbeat <= beat[25];
    end

    // ---------------- Accelerator and replay buffer ----------------
    wire [31:0] m_awaddr, m_araddr;
    wire [63:0] m_wdata, m_rdata;
    wire        m_awvalid, m_awready, m_wvalid, m_wready, m_bvalid, m_arvalid, m_arready, m_rvalid, m_rlast;
    lander_axi #(.REPLAY_LOG2(REPLAY_LOG2)) lander (.aclk(clk), .aresetn(!rst),
        .s_axi_awaddr({d_adr[4:0], 2'b00}), .s_axi_awprot(3'd0), .s_axi_awvalid(valid && d_we), .s_axi_awready(awready),
        .s_axi_wdata(d_wdata), .s_axi_wstrb(4'hf), .s_axi_wvalid(valid && d_we), .s_axi_wready(),
        .s_axi_bresp(), .s_axi_bvalid(bvalid), .s_axi_bready(1'b1),
        .s_axi_araddr({d_adr[4:0], 2'b00}), .s_axi_arprot(3'd0), .s_axi_arvalid(valid && !d_we), .s_axi_arready(arready),
        .s_axi_rdata(rdata), .s_axi_rresp(), .s_axi_rvalid(rvalid), .s_axi_rready(1'b1),
        .m_axi_awaddr(m_awaddr), .m_axi_awlen(), .m_axi_awsize(), .m_axi_awburst(), .m_axi_awcache(), .m_axi_awprot(),
        .m_axi_awvalid(m_awvalid), .m_axi_awready(m_awready), .m_axi_wdata(m_wdata), .m_axi_wstrb(), .m_axi_wlast(),
        .m_axi_wvalid(m_wvalid), .m_axi_wready(m_wready), .m_axi_bresp(2'b00), .m_axi_bvalid(m_bvalid), .m_axi_bready(),
        .m_axi_araddr(m_araddr), .m_axi_arlen(), .m_axi_arsize(), .m_axi_arburst(), .m_axi_arcache(), .m_axi_arprot(),
        .m_axi_arvalid(m_arvalid), .m_axi_arready(m_arready), .m_axi_rdata(m_rdata), .m_axi_rresp(2'b00),
        .m_axi_rlast(m_rlast), .m_axi_rvalid(m_rvalid), .m_axi_rready());
    replay_ram #(.LOG2(REPLAY_LOG2)) buffer (.clk(clk), .rst(rst), .awaddr(m_awaddr), .awvalid(m_awvalid),
        .awready(m_awready), .wdata(m_wdata), .wvalid(m_wvalid), .wready(m_wready), .bvalid(m_bvalid),
        .araddr(m_araddr), .arvalid(m_arvalid), .arready(m_arready), .rdata(m_rdata), .rlast(m_rlast), .rvalid(m_rvalid));
endmodule
