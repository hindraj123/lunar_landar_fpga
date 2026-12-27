// Block RAM in place of DRAM for the replay buffer. AXI4 slave for exactly what
// rtl/replay.v does: bursts of 5 words of 64 bits at multiples of 64 bytes, and a master
// that is always ready for answers. Only the 5 used words of each 64 bytes are stored.
module replay_ram #(
    parameter LOG2 = 14                        // 2^LOG2 samples
) (
    input             clk, rst,
    input      [31:0] awaddr,
    input             awvalid,
    output            awready,
    input      [63:0] wdata,
    input             wvalid,
    output            wready,
    output reg        bvalid,
    input      [31:0] araddr,
    input             arvalid,
    output            arready,
    output     [63:0] rdata,
    output            rlast,
    output            rvalid
);
    reg             writing;
    reg [2:0]       w_beat;
    reg [LOG2-1:0]  w_at, r_at;
    reg [3:0]       r_phase;                   // 0 idle, 1-2 read the memories, 3-7 send
    reg [319:0]     shift;
    wire [319:0]    q;
    assign awready = !writing && !bvalid;
    assign wready  = writing;
    assign arready = r_phase == 0;
    assign rvalid  = r_phase >= 3;
    assign rlast   = r_phase == 7;
    assign rdata   = shift[63:0];

    always @(posedge clk) begin
        bvalid <= 0;
        if (rst) begin
            {writing, w_beat, r_phase} <= 0;
        end else begin
            if (awvalid && awready) begin
                writing <= 1;
                w_at    <= awaddr[6 +: LOG2];
            end
            if (wvalid && wready) begin
                w_beat <= w_beat + 3'd1;
                if (w_beat == 4) begin
                    w_beat  <= 0;
                    writing <= 0;
                    bvalid  <= 1;
                end
            end
            if (r_phase != 0) r_phase <= r_phase == 7 ? 4'd0 : r_phase + 4'd1;
            else if (arvalid) begin
                r_phase <= 1;
                r_at    <= araddr[6 +: LOG2];
            end
        end
        shift <= r_phase == 2 ? q : shift >> 64;
    end

    genvar i;
    generate for (i = 0; i < 5; i = i + 1) begin : word
        (* ram_style = "block" *) reg [63:0] mem [0:(1<<LOG2)-1];
        reg [63:0] mem_q;
        always @(posedge clk) begin
            if (wvalid && wready && w_beat == i) mem[w_at] <= wdata;
            mem_q <= mem[r_at];
        end
        assign q[64*i +: 64] = mem_q;
    end endgenerate
endmodule
