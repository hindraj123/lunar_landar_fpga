// Control unit and DNN engine together. rtl/lander_accel.v connects the physics and
// rtl/lander_axi.v the replay buffer (ext_*, obs, ld_*).
module accel (
    input                clk, rst,
    // Setup, only while busy is 0: program, random seed, initial weights
    input                prog_we, seed_we, wr_en,
    input         [7:0]  prog_addr,
    input         [63:0] prog_data,
    input         [31:0] seed,
    input         [7:0]  wr_pe,
    input         [15:0] wr_addr,
    input  signed [31:0] wr_data,
    // Run
    input                start,
    input         [7:0]  start_pc,
    output               busy, done,
    // Master weights, only while busy is 0. Valid 4 clocks after the address.
    input         [4:0]  rd_pe,
    input         [7:0]  rd_addr,
    output        [31:0] rd_data,
    // Physics and replay buffer
    output               ext_start,
    output        [3:0]  ext_cmd,
    input                ext_done, ext_rng_step,
    input         [3:0]  ext_flags,
    output        [1:0]  action,
    output        [31:0] rng,
    input         [127:0] obs,
    input                ld_valid, ld_next, ld_done,
    input         [5:0]  ld_idx,
    input         [127:0] ld_obs,
    input         [1:0]  ld_action,
    input  signed [15:0] ld_reward,
    output        [1:0]  best_action,
    output        [191:0] q
);
    wire        dnn_start, obs_we, dnn_busy, opt_busy;
    wire [59:0] dnn_op;

    control ctl (.clk(clk), .rst(rst), .prog_we(prog_we), .prog_addr(prog_addr), .prog_data(prog_data),
        .seed_we(seed_we), .seed(seed), .start(start), .start_pc(start_pc), .busy(busy), .done(done),
        .dnn_start(dnn_start), .obs_we(obs_we), .dnn_op(dnn_op), .dnn_busy(dnn_busy), .opt_busy(opt_busy),
        .best_action(best_action), .ext_start(ext_start), .ext_cmd(ext_cmd), .ext_done(ext_done),
        .ext_flags(ext_flags), .action(action), .ext_rng_step(ext_rng_step), .rng(rng));

    dnn_engine dnn (.clk(clk), .rst(rst), .wr_en(wr_en), .wr_pe(wr_pe), .wr_addr(wr_addr), .wr_data(wr_data),
        .rd_pe(rd_pe), .rd_addr(rd_addr), .rd_data(rd_data),
        .ld_valid(ld_valid), .ld_next(ld_next), .ld_idx(ld_idx), .ld_obs(ld_obs), .ld_action(ld_action),
        .ld_reward(ld_reward), .ld_done(ld_done), .start(dnn_start), .op_in(dnn_op), .obs_we(obs_we),
        .obs(obs), .busy(dnn_busy), .opt_busy(opt_busy), .action(best_action), .q(q));
endmodule
