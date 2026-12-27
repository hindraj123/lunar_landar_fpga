// Complete accelerator except for the replay buffer: control unit, DNN engine and
// physics. ext 0 and 1 (reset, step) run the physics; other ext commands go to the
// replay port. A stored sample is prev_obs, action, reward_q, obs, term.
module lander_accel (
    input                clk, rst,
    // Setup and results, only while busy is 0 (see rtl/accel.v)
    input                prog_we, seed_we, wr_en,
    input         [7:0]  prog_addr,
    input         [63:0] prog_data,
    input         [31:0] seed,
    input         [7:0]  wr_pe,
    input         [15:0] wr_addr,
    input  signed [31:0] wr_data,
    input                start,
    input         [7:0]  start_pc,
    output               busy, done,
    input         [4:0]  rd_pe,
    input         [7:0]  rd_addr,
    output        [31:0] rd_data,
    // Replay buffer
    output               replay_start,
    output        [3:0]  replay_cmd,           // 2: store the sample, 3: load a batch (ld_*)
    input                replay_done, replay_rng_step,
    output        [31:0] rng,
    output        [127:0] prev_obs, obs,
    output        [1:0]  action,
    output signed [15:0] reward_q,
    output               term,
    input                ld_valid, ld_next, ld_done,
    input         [5:0]  ld_idx,
    input         [127:0] ld_obs,
    input         [1:0]  ld_action,
    input  signed [15:0] ld_reward,
    // Progress: reward, over and term are valid with step_done
    output               step_done,
    output signed [31:0] reward,
    output               over
);
    wire       ext_start, phy_done, phy_rng_step;
    wire [3:0] ext_cmd;
    wire       is_phy = ext_cmd[3:1] == 0;
    assign replay_start = ext_start && !is_phy;
    assign replay_cmd   = ext_cmd;
    assign step_done    = phy_done && ext_cmd[0];

    accel core (.clk(clk), .rst(rst), .prog_we(prog_we), .seed_we(seed_we), .wr_en(wr_en),
        .prog_addr(prog_addr), .prog_data(prog_data), .seed(seed), .wr_pe(wr_pe), .wr_addr(wr_addr),
        .wr_data(wr_data), .start(start), .start_pc(start_pc), .busy(busy), .done(done),
        .rd_pe(rd_pe), .rd_addr(rd_addr), .rd_data(rd_data),
        .ext_start(ext_start), .ext_cmd(ext_cmd), .ext_done(is_phy ? phy_done : replay_done),
        .ext_rng_step(phy_rng_step || replay_rng_step), .ext_flags({2'b00, over, term}),
        .action(action), .rng(rng), .obs(obs), .ld_valid(ld_valid), .ld_next(ld_next), .ld_done(ld_done),
        .ld_idx(ld_idx), .ld_obs(ld_obs), .ld_action(ld_action), .ld_reward(ld_reward),
        .best_action(), .q());

    physics phy (.clk(clk), .rst(rst), .start(ext_start && is_phy), .reset_episode(!ext_cmd[0]),
        .action(action), .busy(), .done(phy_done), .obs(obs), .prev_obs(prev_obs), .reward(reward),
        .reward_q(reward_q), .term(term), .over(over), .rng_step(phy_rng_step), .rng(rng));
endmodule
