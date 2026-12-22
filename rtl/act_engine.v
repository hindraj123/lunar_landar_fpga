module act_engine #(parameter N_PE = 32) (
    input                     clk, rst,
    // Weight loading (only while busy is 0)
    input                     wr_weight, wr_bias,
    input              [7:0]  wr_pe,
    input              [15:0] wr_addr,
    input       signed [31:0] wr_data,
    // Acting
    input                     start,
    input             [127:0] obs,             // 8 x Q6.10, obs[15:0] is input 0
    output reg                busy, done,
    output reg         [1:0]  action,
    output reg        [191:0] q                // 4 x 48 bits, 22 fractional bits
);
    localparam N_IN = 8, HIDDEN = 64, N_OUT = 4;
    localparam PASSES = HIDDEN / N_PE;
    localparam N_WEIGHTS = PASSES * N_IN + PASSES * HIDDEN + HIDDEN;
    localparam N_BIASES = 2 * PASSES + 1;

    // ---------------- Control ----------------
    reg  [1:0]  layer;                         // 0, 1, 2
    reg         issuing;                       // sending inputs to the PEs
    reg  [7:0]  k, pass, out_pass;             // input index, pass sent, pass finished
    reg  [15:0] w_addr, b_addr;
    reg         q_valid;
    wire        pe_done;                       // one pass has left the PEs

    wire [7:0] last_k    = (layer == 0) ? N_IN - 1 : HIDDEN - 1;
    wire [7:0] last_pass = (layer == 2) ? 0 : PASSES - 1;

    always @(posedge clk) begin
        q_valid <= 0;
        done    <= q_valid && !rst;
        if (rst) begin
            busy    <= 0;
            issuing <= 0;
        end else if (start && !busy) begin
            busy    <= 1;
            issuing <= 1;
            layer   <= 0;
            {k, pass, out_pass} <= 0;
            {w_addr, b_addr}    <= 0;
        end else begin
            if (issuing) begin
                w_addr <= w_addr + 1;
                k      <= k + 1;
                if (k == last_k) begin
                    k      <= 0;
                    pass   <= pass + 1;
                    b_addr <= b_addr + 1;
                    if (pass == last_pass) issuing <= 0;
                end
            end
            if (pe_done) begin
                out_pass <= out_pass + 1;
                if (out_pass == last_pass) begin
                    out_pass <= 0;
                    pass     <= 0;
                    if (layer == 2) q_valid <= 1;
                    else begin
                        layer   <= layer + 1;
                        issuing <= 1;
                    end
                end
            end
            if (q_valid) busy <= 0;
        end
    end

    // ---------------- Input selection ----------------
    // One row of act_mem holds the N_PE results of one pass.
    // Rows 0..PASSES-1: layer 0 results. The next PASSES rows: layer 1 results.
    reg  [127:0]        obs_reg;
    reg  [N_PE*16-1:0]  act_mem [0:2*PASSES-1];
    wire [N_PE*16-1:0]  y_all;
    wire [7:0]          rd_row = (layer == 2 ? PASSES : 0) + k / N_PE;
    wire [7:0]          wr_row = (layer == 1 ? PASSES : 0) + out_pass;
    wire [N_PE*16-1:0]  row    = act_mem[rd_row];

    reg signed [15:0] x;
    reg               x_valid, x_first, x_last, x_relu, x_out_layer;

    always @(posedge clk) begin
        if (start && !busy) obs_reg <= obs;
        if (pe_done && layer != 2) act_mem[wr_row] <= y_all;

        // Same one-cycle delay as the weight memories
        x           <= (layer == 0) ? obs_reg[k[2:0]*16 +: 16] : row[(k % N_PE)*16 +: 16];
        x_valid     <= issuing && !rst;
        x_first     <= (k == 0);
        x_last      <= (k == last_k);
        x_relu      <= (layer != 2);
        x_out_layer <= (layer == 2);
    end

    // ---------------- PEs ----------------
    wire [N_PE*48-1:0] sum_all;
    wire [N_PE-1:0]    valid_all;
    assign pe_done = valid_all[0];             // all PEs finish together

    genvar i;
    generate for (i = 0; i < N_PE; i = i + 1) begin : g_pe
        pe_bank #(.N_WEIGHTS(N_WEIGHTS), .N_BIASES(N_BIASES)) bank (
            .clk(clk), .rst(rst),
            .wr_weight(wr_weight && wr_pe == i), .wr_bias(wr_bias && wr_pe == i),
            .wr_addr(wr_addr), .wr_data(wr_data),
            .w_addr(w_addr), .b_addr(b_addr),
            .in_valid(x_valid && (i < N_OUT || !x_out_layer)),
            .in_first(x_first), .in_last(x_last), .relu(x_relu), .x(x),
            .y(y_all[i*16 +: 16]), .sum(sum_all[i*48 +: 48]), .out_valid(valid_all[i]));
    end endgenerate

    // ---------------- Best action (first one wins a tie) ----------------
    wire signed [47:0] q0 = q[47:0],   q1 = q[95:48];
    wire signed [47:0] q2 = q[143:96], q3 = q[191:144];
    wire               hi01 = q1 > q0, hi23 = q3 > q2;
    wire signed [47:0] m01 = hi01 ? q1 : q0, m23 = hi23 ? q3 : q2;

    always @(posedge clk) begin
        if (pe_done && layer == 2) q <= sum_all[191:0];
        if (q_valid) action <= (m23 > m01) ? {1'b1, hi23} : {1'b0, hi01};
    end
endmodule
