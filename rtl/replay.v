// Replay buffer in DRAM: AXI4 master, 64-bit data, one ID, bursts of 5.
//
// A sample takes 64 bytes, so no burst crosses a 4 KB boundary. 64-bit words:
//   0  {done [18], action [17:16], reward [15:0]}    1-2  s    3-4  s'    5-7  unused
//
// cmd 2 (store): the sample is copied and done follows at once; the write to DRAM
//   finishes in the background. The next command waits for its response.
// cmd 3 (load): 64 random samples to the DNN engine. Sample number = (random * count) >> 32.
// Addresses are requested while earlier samples arrive.
module replay #(
    parameter LOG2 = 17                        // 2^LOG2 samples
) (
    input                 clk, rst,
    input                 clear,               // empty the buffer
    input         [31:0]  base,                // byte address, multiple of 64
    input                 start,
    input         [3:0]   cmd,
    output reg            done,
    output reg            error,               // an AXI response was not OKAY (cleared by clear)
    output reg            rng_step,            // rng holds the new value one clock later
    input         [31:0]  rng,
    input         [127:0] prev_obs, obs,
    input         [1:0]   action,
    input         [15:0]  reward_q,
    input                 term,
    // To the DNN engine
    output reg            ld_valid, ld_next, ld_done,
    output reg    [5:0]   ld_idx,
    output reg    [127:0] ld_obs,
    output reg    [1:0]   ld_action,
    output reg    [15:0]  ld_reward,
    // AXI4 master
    output reg    [31:0]  awaddr,
    output reg            awvalid,
    input                 awready,
    output        [63:0]  wdata,
    output                wlast,
    output reg            wvalid,
    input                 wready,
    input         [1:0]   bresp,
    input                 bvalid,
    output reg    [31:0]  araddr,
    output reg            arvalid,
    input                 arready,
    input         [63:0]  rdata,
    input         [1:0]   rresp,
    input                 rvalid
);
    reg             want_store, want_load;
    reg             writing;                   // a store has no response yet
    reg [LOG2-1:0]  head;                      // next sample to write
    reg [LOG2:0]    count;                     // samples stored, at most 2^LOG2

    // ---------------- Store ----------------
    reg [319:0] shift;
    reg [2:0]   w_left;
    assign wdata = shift[63:0];
    assign wlast = w_left == 0;

    // ---------------- Load ----------------
    reg [2:0]         phase;                   // 0 idle, 1-5 compute an address, 6 request it
    reg [5:0]         n_req, n_got;
    reg [2:0]         beat;
    reg [31:0]        r;
    reg [LOG2+32:0]   m1, m2;
    reg [63:0]        low;

    always @(posedge clk) begin
        r  <= rng;
        m1 <= r * count;
        m2 <= m1;

        done     <= 0;
        rng_step <= 0;
        ld_valid <= 0;
        if (rst) begin
            {want_store, want_load, writing, awvalid, wvalid, arvalid, error} <= 0;
            {phase, beat, n_req, n_got, head, count} <= 0;
        end else begin
            if (start) begin
                want_store <= cmd == 2;
                want_load  <= cmd == 3;
                done       <= cmd != 2 && cmd != 3;
            end

            if (awready) awvalid <= 0;
            if (wvalid && wready) begin
                shift  <= shift >> 64;
                w_left <= w_left - 3'd1;
                if (wlast) wvalid <= 0;
            end
            if (bvalid) writing <= 0;
            if (want_store && !writing) begin
                want_store <= 0;
                writing    <= 1;
                done       <= 1;
                shift      <= {obs, prev_obs, 45'd0, term, action, reward_q};
                awaddr     <= base + {head, 6'd0};
                awvalid    <= 1;
                wvalid     <= 1;
                w_left     <= 4;
                head       <= head + 1'b1;
                if (!count[LOG2]) count <= count + 1'b1;
            end

            case (phase)
                0: if (want_load && !writing) begin
                       want_load <= 0;
                       rng_step  <= 1;
                       phase     <= 1;
                   end
                5: begin
                       araddr  <= base + {m2[32 +: LOG2], 6'd0};
                       arvalid <= 1;
                       phase   <= 6;
                   end
                6: if (arready) begin
                       arvalid  <= 0;
                       n_req    <= n_req + 6'd1;
                       rng_step <= n_req != 63;
                       phase    <= n_req != 63;
                   end
                default: phase <= phase + 3'd1;
            endcase

            if (rvalid) begin
                beat <= beat == 4 ? 3'd0 : beat + 3'd1;
                low  <= rdata;
                if (beat == 0) {ld_done, ld_action, ld_reward} <= rdata[18:0];
                if (beat == 2 || beat == 4) begin
                    ld_valid <= 1;
                    ld_next  <= beat == 4;
                    ld_idx   <= n_got;
                    ld_obs   <= {rdata, low};
                end
                if (beat == 4) begin
                    n_got <= n_got + 6'd1;
                    done  <= n_got == 63;
                end
            end

            if ((bvalid && bresp != 0) || (rvalid && rresp != 0)) error <= 1;
            else if (clear) error <= 0;
            if (clear) {head, count} <= 0;
        end
    end
endmodule
