// Optimizer unit: one opt_lane per PE, each with its own memory of master
// weights, momentum and target weights. This is the UPDATE and SYNC_TARGET work.
//
// Addresses match pe_bank: weights at 0..N_WEIGHTS-1, then the biases.
//
// Gradients: one address per clock for all PEs, no back-pressure. Lanes with
// g_mask 0 keep their values (the output layer uses only 4 PEs).
// The new PE copies come out 13 clock edges later, on up_*.
//
// Rules for the block that drives it:
//   - Do not repeat an address while busy is 1 (each address is used once per batch).
//   - up_* overwrites the PE weights of a layer, so finish the backward pass
//     through that layer before sending its gradients.
module optimizer #(parameter N_PE = 32, N_WEIGHTS = 208, N_BIASES = 5) (
    input                     clk, rst,
    // Initial weights (only while busy is 0): sets master and target, clears momentum
    input                     wr_en,
    input              [7:0]  wr_pe,
    input              [15:0] wr_addr,
    input       signed [31:0] wr_data,         // 28 fractional bits
    // Gradients
    input                     g_valid, g_out_layer,
    input              [15:0] g_addr,
    input       [N_PE-1:0]    g_mask,
    input       [N_PE*48-1:0] grad,
    output      [N_PE*32-1:0] master,          // stored weights at g_addr, 2 edges later
    output                    busy,
    // New values, in the format of the pe_bank write port
    output                    up_valid, up_is_bias,
    output             [15:0] up_addr,         // weight address or bias address
    output      [N_PE-1:0]    up_mask,
    output      [N_PE*32-1:0] up_online, up_target
);
    localparam DEPTH = N_WEIGHTS + N_BIASES, A = $clog2(DEPTH);
    localparam LAT = 13;                       // 2 for the memory, 11 for the lane

    // Control travels alongside the data; index n is valid after n edges
    reg  [LAT:1]    valid_d;
    reg  [A-1:0]    addr_d [1:LAT];
    reg  [N_PE-1:0] mask_d [1:LAT];
    reg             out_layer_1, out_layer_2;

    integer i;
    always @(posedge clk) begin
        valid_d   <= rst ? 0 : {valid_d[LAT-1:1], g_valid};
        addr_d[1] <= g_addr[A-1:0];
        mask_d[1] <= g_mask;
        for (i = 2; i <= LAT; i = i + 1) begin
            addr_d[i] <= addr_d[i-1];
            mask_d[i] <= mask_d[i-1];
        end
        {out_layer_1, out_layer_2} <= {g_out_layer, out_layer_1};
    end

    wire [A-1:0] last_addr = addr_d[LAT];
    assign busy       = |valid_d;
    assign up_valid   = valid_d[LAT];
    assign up_mask    = mask_d[LAT];
    assign up_is_bias = last_addr >= N_WEIGHTS;
    assign up_addr    = up_is_bias ? last_addr - N_WEIGHTS : last_addr;

    genvar k;
    generate for (k = 0; k < N_PE; k = k + 1) begin : g_lane
        reg  [95:0] state [0:DEPTH-1];         // {master, momentum, target}
        reg  [95:0] rd_1, rd_2;
        reg  signed [47:0] grad_1, grad_2;
        wire signed [31:0] p_new, mo_new, t_new;
        wire signed [15:0] w_new, tw_new;

        wire         init    = wr_en && wr_pe == k;
        wire         we      = init || (up_valid && up_mask[k]);
        wire [A-1:0] wr_a    = init ? wr_addr[A-1:0] : last_addr;
        wire [95:0]  wr_word = init ? {wr_data, 32'd0, wr_data} : {p_new, mo_new, t_new};

        always @(posedge clk) begin
            if (we) state[wr_a] <= wr_word;
            rd_1   <= state[g_addr[A-1:0]];
            rd_2   <= rd_1;
            grad_1 <= grad[k*48 +: 48];
            grad_2 <= grad_1;
        end

        assign master[k*32 +: 32] = rd_2[95:64];

        opt_lane lane (.clk(clk), .out_layer(out_layer_2), .grad(grad_2),
            .p(rd_2[95:64]), .mo(rd_2[63:32]), .t(rd_2[31:0]),
            .p_new(p_new), .mo_new(mo_new), .t_new(t_new), .w_new(w_new), .tw_new(tw_new));

        // Biases go to the PEs with 22 fractional bits. Separate signed wires: inside
        // a ?: with an unsigned operand, >>> would not extend the sign.
        wire signed [31:0] bias_on = p_new >>> 6, bias_tg = t_new >>> 6;
        wire signed [31:0] w_on    = w_new,       w_tg    = tw_new;
        assign up_online[k*32 +: 32] = up_is_bias ? bias_on : w_on;
        assign up_target[k*32 +: 32] = up_is_bias ? bias_tg : w_tg;
    end endgenerate
endmodule
