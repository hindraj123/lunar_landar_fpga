// DNN engine: acting and training on one set of 32 PEs, one instruction per
// layer operation. Bit-exact with model/int_model.cpp. Batch of 64.
//
// Every operation is a dot product in the PEs; PE k works on neuron k (pass 0)
// or k+32 (pass 1, layers with more than 32 neurons). i = input index, j = sample, p = pass:
//   FWD   sum over i of x[j][i] * w[k][i]     one row of activations
//   BWD   sum over p of d[j][k] * w[k][i]     then an adder tree over the PEs
//   GRAD  sum over j of d[j][k] * x[j][i]     32 gradients, sent to the optimizer
//
// Instruction (up to 64 inputs and 64 neurons per layer):
//   [59:58] mode  0 FWD, 1 BWD, 2 GRAD      [57] use the target network
//   [56] one sample instead of 64            [55] output layer
//   [54:49] inputs - 1   [48:43] neurons - 1   [42:35] weight base   [34:32] bias base
//   [26:18] row of the layer's inputs        [17:9] row of the layer's errors
//   [8:0]   result row (FWD: activations; FWD output layer: errors; BWD: errors)
//
// FWD of the output layer ends in the TD unit: the target network gives
// y = r + 0.9902 max Q', the online network the error Q(s,a) - y, and a single
// sample the best action. GRAD sends its results to the optimizer, which
// overwrites the PE weights, so run BWD of a layer before its GRAD, and start a
// FWD only when opt_busy is 0.
//
// Load the batch (ld_*) and initial weights (wr_*) only while busy is 0.
module dnn_engine (
    input                     clk, rst,
    // Initial master weights, 28 fractional bits (address map: see optimizer.v)
    input                     wr_en,
    input              [7:0]  wr_pe,
    input              [15:0] wr_addr,
    input       signed [31:0] wr_data,
    // Batch: two writes per sample. ld_next=0: s with action, reward, done. ld_next=1: s'
    input                     ld_valid, ld_next,
    input              [5:0]  ld_idx,
    input             [127:0] ld_obs,          // 8 x Q6.10
    input              [1:0]  ld_action,
    input       signed [15:0] ld_reward,       // reward/32, 10 fractional bits
    input                     ld_done,
    // Master weights (while the optimizer is idle), valid 4 clocks after the address
    input              [4:0]  rd_pe,
    input              [7:0]  rd_addr,
    output reg         [31:0] rd_data,
    // Commands
    input                     start,           // only while busy is 0
    input              [59:0] op_in,
    input                     obs_we,          // write obs to row op_in[8:0]
    input             [127:0] obs,
    output reg                busy,
    output                    opt_busy,
    output reg         [1:0]  action,
    output            [191:0] q                // 4 x 48 bits, 22 fractional bits
);
    localparam N = 32, N_WEIGHTS = 208, N_BIASES = 8;
    localparam [1:0] FWD = 0, BWD = 1, GRAD = 2;
    localparam signed [47:0] CLIP = 4096;      // error limit, 10 fractional bits

    // ---------------- Sequencer ----------------
    // The instruction stays in op until its last result is written.
    reg  [59:0] op;
    wire [1:0]  mode    = op[59:58];
    wire        target  = op[57], single = op[56], out_layer = op[55];
    wire [6:0]  n_in    = op[54:49] + 7'd1;
    wire        two_in  = op[54];              // more than 32 inputs: two rows per sample
    wire        two_out = op[48];              // more than 32 neurons: two passes
    wire [4:0]  last_lane = op[47:43];         // last PE used in the last pass
    wire [7:0]  w_base  = op[42:35];
    wire [2:0]  b_base  = op[34:32];
    wire [8:0]  h_row   = op[26:18], d_row = op[17:9], r_row = op[8:0];

    function [8:0] row_of(input [8:0] base, input two, input [5:0] sample, input half);
        row_of = base + (two ? {2'b00, sample, half} : {3'b000, sample});
    endfunction

    reg        issuing;
    reg  [4:0] drain;
    reg  [5:0] j;
    reg  [6:0] i;
    reg        p;
    reg  [7:0] w_ptr, w_col;                   // weight address; BWD: address in pass 0
    // GRAD has one extra input index, for the bias
    wire       at_bias = mode == GRAD && i == n_in;
    wire       j_last = single || j == 63;
    wire       i_last = i == ((mode == GRAD) ? n_in : n_in - 7'd1);
    wire       p_last = p == two_out;
    wire       first  = (mode == FWD) ? i == 0 : (mode == BWD) ? !p     : j == 0;
    wire       last   = (mode == FWD) ? i_last : (mode == BWD) ? p_last : j_last;
    wire       unit_busy;
    reg        up_valid_r, up_valid_r2;         // write-back still on its way to the PEs
    assign opt_busy = unit_busy || up_valid_r || up_valid_r2;

    always @(posedge clk) begin
        if (rst) begin
            busy    <= 0;
            issuing <= 0;
        end else if (!busy) begin
            if (start) begin
                busy    <= 1;
                issuing <= 1;
                op      <= op_in;
                w_ptr   <= op_in[42:35];
                w_col   <= op_in[42:35];
                {i, j, p} <= 0;
            end
        end else if (issuing) begin
            case (mode)
                FWD: begin                     // j, p, i (innermost)
                    i     <= i_last ? 7'd0 : i + 7'd1;
                    w_ptr <= (i_last && p_last) ? w_base : w_ptr + 8'd1;
                    if (i_last) p <= !p_last;
                    if (i_last && p_last) j <= j + 6'd1;
                end
                BWD: begin                     // j, i, p
                    p <= !p_last;
                    if (p_last) begin
                        i     <= i_last ? 7'd0 : i + 7'd1;
                        w_ptr <= i_last ? w_base : w_col + 8'd1;
                        w_col <= i_last ? w_base : w_col + 8'd1;
                        if (i_last) j <= j + 6'd1;
                    end else w_ptr <= w_ptr + n_in;
                end
                default: begin                 // p, i, j
                    j <= j + 6'd1;
                    if (j_last) begin
                        i <= i_last ? 7'd0 : i + 7'd1;
                        if (i_last) p <= !p_last;
                        if (!at_bias) w_ptr <= w_ptr + 8'd1;
                    end
                end
            endcase
            if (i_last && p_last && j_last) begin
                issuing <= 0;
                drain   <= (mode == FWD && !out_layer) ? 5'd8 : 5'd16;
            end
        end else if (drain != 0) drain <= drain - 5'd1;
        else busy <= 0;
    end

    // Control travels with the data: v[n], c[n] belong to data that is n edges old.
    //   1 addresses  2 memory outputs  3 PE inputs  8 PE outputs
    //   9-13 adder tree  14 round  15 saturate  (or 9-13 TD error)
    localparam LAT = 15;
    reg  [LAT:1] v;
    reg  [24:0]  c [1:LAT];                    // {bias, w_ptr, first, last, p, i, j}
    integer n;
    always @(posedge clk) begin
        v    <= rst ? 0 : {v[LAT-1:1], issuing};
        c[1] <= {at_bias, w_ptr, first, last, p, i, j};
        for (n = 2; n <= LAT; n = n + 1) c[n] <= c[n-1];
    end

    // ---------------- Memories ----------------
    // Two row memories of 32 words per row: activations (h) and errors (d). The
    // program decides what goes where; loading uses h rows 256 + j (s) and 320 + j (s').
    reg  [511:0] h_mem [0:511];
    reg  [511:0] h_rd, d_rd;
    // Addresses that go to all PEs: Vivado copies these registers (max_fanout) so
    // that each copy sits near the PEs it drives
    (* max_fanout = 8 *) reg [8:0] h_ra, d_ra;
    (* max_fanout = 8, keep = "true" *) reg [7:0] w_ra;
    (* max_fanout = 8 *) reg [2:0] b_ra;
    reg  [18:0]  meta [0:63];                  // {done, action, reward}

    always @(posedge clk) begin
        h_ra <= row_of(h_row, two_in,  j, i[5]);
        d_ra <= row_of(d_row, two_out, j, p);
        b_ra <= b_base + p;
        w_ra <= w_ptr;
    end

    wire [N*16-1:0] y_all;
    wire [N*48-1:0] sum_all;
    wire       out_8   = v[8] && c[8][14];
    wire       h_we_pe = out_8 && mode == FWD && !out_layer;
    wire       h_we    = h_we_pe || ld_valid || obs_we;
    reg  [8:0] h_wa_8;
    wire [8:0] h_wa    = h_we_pe ? h_wa_8 : ld_valid ? {2'b10, ld_next, ld_idx} : op_in[8:0];
    wire [511:0] h_wd  = h_we_pe ? y_all : {384'd0, ld_valid ? ld_obs : obs};
    always @(posedge clk) h_wa_8 <= row_of(r_row, two_out, c[7][5:0], c[7][13]);
    always @(posedge clk) begin
        if (h_we) h_mem[h_wa] <= h_wd;
        h_rd <= h_mem[h_ra];
        if (ld_valid && !ld_next) meta[ld_idx] <= {ld_done, ld_action, ld_reward};
    end

    // Broadcast value: one input word, or 1.0 for the bias gradient
    reg  signed [15:0] x_3;
    reg  [N*16-1:0]    d_3;
    always @(posedge clk) begin
        x_3 <= c[2][24] ? 16'sd1024 : h_rd[c[2][10:6]*16 +: 16];
        d_3 <= d_rd;
    end

    // ---------------- PEs with their weights ----------------
    wire               up_valid, up_is_bias;
    wire [15:0]        up_addr;
    wire [N-1:0]       up_mask;
    wire [N*32-1:0]    up_online, up_target;
    reg                up_is_bias_r;
    (* max_fanout = 8 *) reg [15:0] up_addr_r;
    reg  [N-1:0]       up_mask_r;
    reg  [N*32-1:0]    up_online_r, up_target_r;
    // Initial weights use the same write port, converted to the PE formats
    wire               wr_bias = wr_addr >= N_WEIGHTS;
    wire signed [32:0] wr_round = {wr_data[31], wr_data} + 33'sd32768;
    wire signed [15:0] wr_w = (wr_round[32] != wr_round[31]) ? 16'sd32767 : wr_round[31:16];
    wire signed [31:0] wr_b = wr_data >>> 6;
    wire [31:0]        wr_view = wr_bias ? wr_b : {16'd0, wr_w};
    always @(posedge clk) begin
        up_valid_r   <= (up_valid || wr_en) && !rst;
        up_valid_r2  <= up_valid_r && !rst;
        up_is_bias_r <= wr_en ? wr_bias : up_is_bias;
        up_addr_r    <= wr_en ? (wr_bias ? wr_addr - N_WEIGHTS : wr_addr) : up_addr;
        up_mask_r    <= wr_en ? {{N-1{1'b0}}, 1'b1} << wr_pe : up_mask;
        up_online_r  <= wr_en ? {N{wr_view}} : up_online;
        up_target_r  <= wr_en ? {N{wr_view}} : up_target;
    end

    wire       d_we_td, d_we_bp;
    wire [8:0] d_wa;
    wire [15:0] bp_word;
    wire [4:0]  bp_lane;
    reg  [15:0] err_12;
    wire [1:0]  err_lane;

    genvar k;
    generate for (k = 0; k < N; k = k + 1) begin : g_pe
        (* ram_style = "block" *) reg [31:0] weights [0:N_WEIGHTS-1];   // {online, target}
        reg  [63:0] biases [0:7];                                       // {online, target}
        (* ram_style = "block" *) reg [15:0] d_mem [0:511];
        reg  [31:0] w_2;
        (* keep = "true" *) reg       w_we, b_we;  // write-back registers next to the PE
        (* keep = "true" *) reg [7:0] wb_a;
        reg  [63:0] wb_d;
        (* keep = "true" *) reg [2:0] b_ra_2;     // own copy of the address: low fan-out
        wire [63:0] b_rd = biases[b_ra_2];
        reg  signed [15:0] w_3, d_2;
        reg  signed [31:0] b_3;
        wire d_we = (d_we_td && k < 4) || (d_we_bp && bp_lane == k);
        always @(posedge clk) begin
            w_we <= up_valid_r && up_mask_r[k] && !up_is_bias_r;
            b_we <= up_valid_r && up_mask_r[k] && up_is_bias_r;
            wb_a <= up_addr_r[7:0];
            wb_d <= {up_online_r[k*32 +: 32], up_target_r[k*32 +: 32]};
            if (w_we) weights[wb_a]     <= {wb_d[47:32], wb_d[15:0]};
            if (b_we) biases[wb_a[2:0]] <= wb_d;
            w_2 <= weights[w_ra];
            b_ra_2 <= b_ra;
            w_3 <= target ? w_2[15:0] : w_2[31:16];
            b_3 <= (mode != FWD) ? 32'd0 : target ? b_rd[31:0] : b_rd[63:32];

            if (d_we) d_mem[d_wa] <= d_we_bp ? bp_word : (err_lane == k ? err_12 : 16'd0);
            d_2 <= d_mem[d_ra];
        end
        always @* d_rd[k*16 +: 16] = d_2;

        pe u_pe (.clk(clk), .rst(rst),
            .in_valid(v[3] && (c[3][13] != two_out || k <= last_lane)), .in_first(c[3][15]), .in_last(c[3][14]),
            .relu(1'b1),
            .x(mode == FWD  ? x_3 : d_3[k*16 +: 16]),
            .w(mode == GRAD ? x_3 : w_3),
            .bias({{16{b_3[31]}}, b_3}),
            .y(y_all[k*16 +: 16]), .sum(sum_all[k*48 +: 48]), .out_valid());
    end endgenerate

    // ---------------- TD error and best action ----------------
    // Target pass: y = r + 0.9902 * (1 - done) * max Q'. Online pass: error = Q(s,a) - y.
    reg  signed [47:0] q_9 [0:3];
    reg  signed [47:0] y_mem [0:63];
    reg  signed [47:0] m01, m23, q_10, y_10, max_11, diff_11, disc_12, y_13;
    reg                hi01, hi23;
    reg  [18:0]        meta_9, meta_12;
    wire signed [47:0] reward_12 = {{20{meta_12[15]}}, meta_12[15:0], 12'd0};
    wire signed [47:0] err_wide  = diff_11 >>> 12;
    assign q = {q_9[3], q_9[2], q_9[1], q_9[0]};
    wire [LAT:1] is_q;                         // stage holds output-layer results
    generate for (k = 1; k <= LAT; k = k + 1) begin : g_isq
        assign is_q[k] = v[k] && c[k][14] && mode == FWD && out_layer;
    end endgenerate

    always @(posedge clk) begin
        if (is_q[8]) begin
            q_9[0] <= sum_all[0   +: 48];
            q_9[1] <= sum_all[48  +: 48];
            q_9[2] <= sum_all[96  +: 48];
            q_9[3] <= sum_all[144 +: 48];
        end
        meta_9 <= meta[c[8][5:0]];
        // 10
        hi01 <= q_9[1] > q_9[0];
        hi23 <= q_9[3] > q_9[2];
        m01  <= (q_9[1] > q_9[0]) ? q_9[1] : q_9[0];
        m23  <= (q_9[3] > q_9[2]) ? q_9[3] : q_9[2];
        q_10 <= q_9[meta_9[17:16]];
        y_10 <= y_mem[c[9][5:0]];
        // 11
        max_11  <= (m23 > m01) ? m23 : m01;
        diff_11 <= q_10 - y_10 + 48'sd2048;
        if (is_q[10] && single) action <= (m23 > m01) ? {1'b1, hi23} : {1'b0, hi01};
        // 12
        disc_12 <= max_11 - (max_11 >>> 7) - (max_11 >>> 9);
        err_12  <= (err_wide > CLIP) ? CLIP[15:0] : (err_wide < -CLIP) ? -CLIP[15:0] : err_wide[15:0];
        meta_12 <= meta[c[11][5:0]];
        // 13
        y_13 <= meta_12[18] ? reward_12 : disc_12 + reward_12;
        if (is_q[13] && target) y_mem[c[13][5:0]] <= y_13;
    end
    assign d_we_td  = is_q[12] && !target && !single;
    assign err_lane = meta_12[17:16];

    // ---------------- Backward: add over the PEs, round, saturate, ReLU gradient ----------------
    reg  signed [37:0] tree [1:63];            // node m adds nodes 2m and 2m+1; leaves 32..63
    integer leaf;
    always @* for (leaf = 0; leaf < N; leaf = leaf + 1)
        tree[32+leaf] = (two_out || leaf <= last_lane) ? sum_all[leaf*48 +: 38] : 38'd0;
    generate for (k = 1; k < N; k = k + 1) begin : g_tree
        always @(posedge clk) tree[k] <= tree[2*k] + tree[2*k+1];
    end endgenerate

    reg  [14:4]        positive;               // the activation was above 0
    reg  signed [37:0] bp_14;
    reg  signed [15:0] bp_15;
    always @(posedge clk) begin
        positive <= {positive[13:4], x_3 > 0};
        bp_14 <= out_layer ? (tree[1] + 38'sd512) >>> 10 : (tree[1] + 38'sd2048) >>> 12;
        bp_15 <= !positive[14] ? 16'sd0 : (bp_14 > 32767) ? 16'sd32767 :
                 (bp_14 < -32768) ? -16'sd32768 : bp_14[15:0];
    end
    assign d_we_bp = v[15] && c[15][14] && mode == BWD;
    assign bp_word = bp_15;
    assign bp_lane = c[15][10:6];
    reg  [8:0] td_wa_12, bp_wa_15;
    always @(posedge clk) begin
        td_wa_12 <= r_row + c[11][5:0];
        bp_wa_15 <= row_of(r_row, two_in, c[14][5:0], c[14][11]);
    end
    assign d_wa    = d_we_bp ? bp_wa_15 : td_wa_12;

    // ---------------- Optimizer ----------------
    reg                g_valid;
    (* max_fanout = 8 *) reg [15:0] g_addr;
    reg  [N-1:0]       g_mask;
    reg  [N*48-1:0]    grad;
    wire [N*32-1:0]    master;
    wire [31:0]        lanes = 32'hFFFFFFFF >> (5'd31 - last_lane);
    always @(posedge clk) begin
        g_valid <= out_8 && mode == GRAD && !rst;
        g_mask  <= (c[8][13] == two_out) ? lanes : 32'hFFFFFFFF;
        grad    <= sum_all;
        g_addr  <= !busy ? rd_addr : c[8][24] ? N_WEIGHTS + b_base + c[8][13] : c[8][23:16];
        rd_data <= master[rd_pe*32 +: 32];
    end

    optimizer #(.N_PE(N), .N_WEIGHTS(N_WEIGHTS), .N_BIASES(N_BIASES)) opt (.clk(clk), .rst(rst),
        .wr_en(wr_en), .wr_pe(wr_pe), .wr_addr(wr_addr), .wr_data(wr_data),
        .g_valid(g_valid), .g_out_layer(out_layer), .g_addr(g_addr), .g_mask(g_mask), .grad(grad),
        .master(master), .busy(unit_busy), .up_valid(up_valid), .up_is_bias(up_is_bias), .up_addr(up_addr),
        .up_mask(up_mask), .up_online(up_online), .up_target(up_target));
endmodule
