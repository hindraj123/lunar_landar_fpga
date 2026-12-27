// Top level for the Zynq: complete accelerator with AXI4-Lite registers for the ARM
// and an AXI4 master for the replay buffer in DRAM. Driver: sw/lander.c
//
//   0x00 CTRL         write: [0] start, [15:8] first instruction. Clears counters, log, replay buffer.
//                     read:  [0] busy, [1] done, [2] DRAM error
//   0x04 SEED         random number generator, not 0
//   0x08 PROG_ADDR    0x0C PROG_LO    0x10 PROG_HI: writes the instruction, then PROG_ADDR + 1
//   0x14 WEIGHT_ADDR  [23:16] PE, [15:0] address (see rtl/optimizer.v)
//   0x18 WEIGHT_DATA  write: initial weight (momentum becomes 0). read: master weight
//   0x1C REPLAY_BASE  byte address, multiple of 64; the buffer takes 64 << REPLAY_LOG2 bytes
//   0x20 EPISODES     0x24 STEPS      0x28 UPDATES
//   0x2C CYCLES_LO    0x30 CYCLES_HI: value at the last read of CYCLES_LO
//   0x34 LOG_ADDR     episode number from 0 (the log keeps the last 2048)
//   0x38 LOG_RETURN   signed, 12 fraction bits    0x3C LOG_TIME  clocks since start / 256
//   0x40 ID           0x4C4C0001
// Writes other than LOG_ADDR are ignored while busy.
module lander_axi #(
    parameter REPLAY_LOG2 = 17
) (
    (* X_INTERFACE_INFO = "xilinx.com:signal:clock:1.0 aclk CLK",
       X_INTERFACE_PARAMETER = "ASSOCIATED_BUSIF s_axi:m_axi, ASSOCIATED_RESET aresetn" *)
    input             aclk,
    (* X_INTERFACE_INFO = "xilinx.com:signal:reset:1.0 aresetn RST",
       X_INTERFACE_PARAMETER = "POLARITY ACTIVE_LOW" *)
    input             aresetn,
    // AXI4-Lite slave
    input      [6:0]  s_axi_awaddr,
    input      [2:0]  s_axi_awprot,
    input             s_axi_awvalid,
    output            s_axi_awready,
    input      [31:0] s_axi_wdata,
    input      [3:0]  s_axi_wstrb,             // ignored: whole words only
    input             s_axi_wvalid,
    output            s_axi_wready,
    output     [1:0]  s_axi_bresp,
    output reg        s_axi_bvalid,
    input             s_axi_bready,
    input      [6:0]  s_axi_araddr,
    input      [2:0]  s_axi_arprot,
    input             s_axi_arvalid,
    output            s_axi_arready,
    output reg [31:0] s_axi_rdata,
    output     [1:0]  s_axi_rresp,
    output reg        s_axi_rvalid,
    input             s_axi_rready,
    // AXI4 master
    output     [31:0] m_axi_awaddr,
    output     [7:0]  m_axi_awlen,
    output     [2:0]  m_axi_awsize,
    output     [1:0]  m_axi_awburst,
    output     [3:0]  m_axi_awcache,
    output     [2:0]  m_axi_awprot,
    output            m_axi_awvalid,
    input             m_axi_awready,
    output     [63:0] m_axi_wdata,
    output     [7:0]  m_axi_wstrb,
    output            m_axi_wlast,
    output            m_axi_wvalid,
    input             m_axi_wready,
    input      [1:0]  m_axi_bresp,
    input             m_axi_bvalid,
    output            m_axi_bready,
    output     [31:0] m_axi_araddr,
    output     [7:0]  m_axi_arlen,
    output     [2:0]  m_axi_arsize,
    output     [1:0]  m_axi_arburst,
    output     [3:0]  m_axi_arcache,
    output     [2:0]  m_axi_arprot,
    output            m_axi_arvalid,
    input             m_axi_arready,
    input      [63:0] m_axi_rdata,
    input      [1:0]  m_axi_rresp,
    input             m_axi_rlast,
    input             m_axi_rvalid,
    output            m_axi_rready
);
    localparam [4:0] CTRL = 0, SEED = 1, PROG_ADDR = 2, PROG_LO = 3, PROG_HI = 4, WEIGHT_ADDR = 5, WEIGHT_DATA = 6,
                     REPLAY_BASE = 7, EPISODES = 8, STEPS = 9, UPDATES = 10, CYCLES_LO = 11, CYCLES_HI = 12,
                     LOG_ADDR = 13, LOG_RETURN = 14, LOG_TIME = 15, ID = 16;
    reg  rst;
    always @(posedge aclk) rst <= !aresetn;
    wire busy, finished;

    // ---------------- Register writes ----------------
    wire write = s_axi_awvalid && s_axi_wvalid && !s_axi_bvalid && !rst;
    assign s_axi_awready = write;
    assign s_axi_wready  = write;
    assign s_axi_bresp   = 0;
    wire [4:0] wa = s_axi_awaddr[6:2];

    reg         start, seed_we, prog_we, wr_en;
    reg  [31:0] data;                          // value of the last write
    reg  [7:0]  start_pc, prog_addr, prog_at;
    reg  [31:0] prog_lo, replay_base;
    reg  [23:0] weight_addr;
    reg  [10:0] log_addr;
    always @(posedge aclk) begin
        {start, seed_we, prog_we, wr_en} <= 0;
        if (rst) s_axi_bvalid <= 0;
        else if (write) begin
            s_axi_bvalid <= 1;
            data         <= s_axi_wdata;
            if (wa == LOG_ADDR) log_addr <= s_axi_wdata[10:0];
            if (!busy && !start) case (wa)
                CTRL:        {start_pc, start} <= {s_axi_wdata[15:8], s_axi_wdata[0]};
                SEED:        seed_we     <= 1;
                PROG_ADDR:   prog_addr   <= s_axi_wdata[7:0];
                PROG_LO:     prog_lo     <= s_axi_wdata;
                PROG_HI:     begin
                                 prog_we   <= 1;
                                 prog_at   <= prog_addr;
                                 prog_addr <= prog_addr + 8'd1;
                             end
                WEIGHT_ADDR: weight_addr <= s_axi_wdata[23:0];
                WEIGHT_DATA: wr_en       <= 1;
                REPLAY_BASE: replay_base <= {s_axi_wdata[31:6], 6'd0};
                default: ;
            endcase
        end else if (s_axi_bready) s_axi_bvalid <= 0;
    end

    // ---------------- Counters and log ----------------
    wire               step_done, over, term, replay_start;
    wire [3:0]         replay_cmd;
    wire signed [31:0] reward;
    reg                done, replay_error_r;
    wire               replay_error;
    reg  [31:0]        episodes, steps, updates, cycles_hi;
    reg  [47:0]        cycles;
    reg  signed [43:0] total;                  // return of the current episode, 20 fraction bits
    reg                end_r;                  // the episode ended one clock ago
    (* ram_style = "block" *) reg [63:0] log_mem [0:2047];
    reg  [63:0]        log_q;
    always @(posedge aclk) begin
        if (end_r) log_mem[episodes[10:0]] <= {cycles[39:8], total[39:8]};
        log_q <= log_mem[log_addr];
        replay_error_r <= replay_error;
        end_r <= step_done && (over || term) && !rst;
        if (rst || start) begin
            {done, episodes, steps, updates, cycles, total} <= 0;
        end else begin
            if (finished) done <= 1;
            if (busy) cycles <= cycles + 48'd1;
            if (step_done) begin
                total <= total + reward;
                steps <= steps + 1;
            end
            if (end_r) begin
                total    <= 0;
                episodes <= episodes + 1;
            end
            if (replay_start && replay_cmd == 3) updates <= updates + 1;
        end
    end

    // ---------------- Register reads ----------------
    // The answer waits until a master weight or log entry has been read from its memory
    reg  [2:0]  wait_left;
    reg         reading;
    reg  [4:0]  ra;
    wire [31:0] rd_data;
    assign s_axi_arready = !reading && !s_axi_rvalid && !rst;
    assign s_axi_rresp   = 0;
    always @(posedge aclk) begin
        if (rst) {reading, s_axi_rvalid} <= 0;
        else if (s_axi_arready) begin
            reading   <= s_axi_arvalid;
            ra        <= s_axi_araddr[6:2];
            wait_left <= 7;
        end else if (reading) begin
            wait_left <= wait_left - 3'd1;
            if (wait_left == 0) begin
                reading      <= 0;
                s_axi_rvalid <= 1;
                if (ra == CYCLES_LO) cycles_hi <= {16'd0, cycles[47:32]};
                case (ra)
                    CTRL:        s_axi_rdata <= {29'd0, replay_error_r, done, busy || start};
                    PROG_ADDR:   s_axi_rdata <= {24'd0, prog_addr};
                    WEIGHT_ADDR: s_axi_rdata <= {8'd0, weight_addr};
                    WEIGHT_DATA: s_axi_rdata <= rd_data;
                    REPLAY_BASE: s_axi_rdata <= replay_base;
                    EPISODES:    s_axi_rdata <= episodes;
                    STEPS:       s_axi_rdata <= steps;
                    UPDATES:     s_axi_rdata <= updates;
                    CYCLES_LO:   s_axi_rdata <= cycles[31:0];
                    CYCLES_HI:   s_axi_rdata <= cycles_hi;
                    LOG_ADDR:    s_axi_rdata <= {21'd0, log_addr};
                    LOG_RETURN:  s_axi_rdata <= log_q[31:0];
                    LOG_TIME:    s_axi_rdata <= log_q[63:32];
                    ID:          s_axi_rdata <= 32'h4C4C0001;
                    default:     s_axi_rdata <= 0;
                endcase
            end
        end else if (s_axi_rready) s_axi_rvalid <= 0;
    end

    // ---------------- Accelerator and replay buffer ----------------
    wire         replay_done, replay_rng_step, ld_valid, ld_next, ld_done;
    wire [31:0]  rng;
    wire [127:0] prev_obs, obs, ld_obs;
    wire [1:0]   action, ld_action;
    wire [15:0]  reward_q, ld_reward;
    wire [5:0]   ld_idx;

    lander_accel core (.clk(aclk), .rst(rst), .prog_we(prog_we), .seed_we(seed_we), .wr_en(wr_en),
        .prog_addr(prog_at), .prog_data({data, prog_lo}), .seed(data), .wr_pe(weight_addr[23:16]),
        .wr_addr(weight_addr[15:0]), .wr_data(data), .start(start), .start_pc(start_pc), .busy(busy), .done(finished),
        .rd_pe(weight_addr[20:16]), .rd_addr(weight_addr[7:0]), .rd_data(rd_data),
        .replay_start(replay_start), .replay_cmd(replay_cmd), .replay_done(replay_done),
        .replay_rng_step(replay_rng_step), .rng(rng), .prev_obs(prev_obs), .obs(obs), .action(action),
        .reward_q(reward_q), .term(term), .ld_valid(ld_valid), .ld_next(ld_next), .ld_done(ld_done),
        .ld_idx(ld_idx), .ld_obs(ld_obs), .ld_action(ld_action), .ld_reward(ld_reward),
        .step_done(step_done), .reward(reward), .over(over));

    assign m_axi_awlen   = 4;                  // 5 words
    assign m_axi_awsize  = 3;                  // of 8 bytes
    assign m_axi_awburst = 1;
    assign m_axi_awcache = 4'b0011;
    assign m_axi_awprot  = 0;
    assign m_axi_wstrb   = 8'hff;
    assign m_axi_bready  = 1;
    assign m_axi_arlen   = 4;
    assign m_axi_arsize  = 3;
    assign m_axi_arburst = 1;
    assign m_axi_arcache = 4'b0011;
    assign m_axi_arprot  = 0;
    assign m_axi_rready  = 1;
    replay #(.LOG2(REPLAY_LOG2)) buffer (.clk(aclk), .rst(rst), .clear(start), .base(replay_base),
        .start(replay_start), .cmd(replay_cmd), .done(replay_done), .error(replay_error),
        .rng_step(replay_rng_step), .rng(rng), .prev_obs(prev_obs), .obs(obs), .action(action),
        .reward_q(reward_q), .term(term), .ld_valid(ld_valid), .ld_next(ld_next), .ld_done(ld_done),
        .ld_idx(ld_idx), .ld_obs(ld_obs), .ld_action(ld_action), .ld_reward(ld_reward),
        .awaddr(m_axi_awaddr), .awvalid(m_axi_awvalid), .awready(m_axi_awready), .wdata(m_axi_wdata),
        .wlast(m_axi_wlast), .wvalid(m_axi_wvalid), .wready(m_axi_wready), .bresp(m_axi_bresp),
        .bvalid(m_axi_bvalid), .araddr(m_axi_araddr), .arvalid(m_axi_arvalid), .arready(m_axi_arready),
        .rdata(m_axi_rdata), .rresp(m_axi_rresp), .rvalid(m_axi_rvalid));
endmodule
