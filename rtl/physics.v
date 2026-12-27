// LunarLander physics, one lander. Bit-exact with Lander in model/int_model.cpp.
//
// A small arithmetic core runs microcode from physics_rom.v, which is written by
// scripts/gen_physics.py. One operation can start per clock. There are no
// interlocks: the script places every operation so that its inputs are ready and
// no two results are written in the same clock.
//
//   start = 1, reset_episode = 1: new terrain and first observation
//   start = 1, reset_episode = 0: one step with action
// Outputs are valid with done and hold until the next start. prev_obs is the
// observation before the step.
//
// An operation issued in clock t reads its registers in t and has them in A, B, C
// in t+1. The result is written at the end of t+2 (adder, table, random), t+4
// (multiplier), t+27 and t+28 (CORDIC cos, sin) or t+45 (reciprocal).
module physics (
    input                    clk, rst,
    input                    start, reset_episode,
    input             [1:0]  action,
    output reg               busy, done,
    output            [127:0] obs,             // 8 x Q6.10
    output reg        [127:0] prev_obs,
    output reg signed [31:0] reward,           // Q.20
    output reg signed [15:0] reward_q,         // reward / 32, 10 fractional bits, for training
    output reg               term, over,       // terminal state; episode over (also at 1000 steps)
    // xorshift32 generator in rtl/control.v: rng holds the new value one clock after rng_step
    output                   rng_step,
    input             [31:0] rng
);
    localparam [4:0] NOP = 0, ADD = 1, SUB = 2, MIN = 3, MAX = 4, LT = 5, LE = 6, SEL = 7, AND = 8, OR = 9,
                     ABS = 10, SRA1 = 11, SRA21 = 12, EQ = 13, MULQ = 14, MULI = 15, SINCOS = 16, HYP = 17,
                     RECIP = 18, RNGU = 19, RNGS = 20, LDT = 21, STT = 22, OUT = 23, SETF = 24, BR = 25;

    // ---------------- Fetch and branches ----------------
    reg  [9:0]  pc;
    wire [35:0] ir;
    reg         running, ir_valid;
    reg         flag;
    wire [9:0]  reset_pc, step_pc;             // first instruction of each program
    physics_rom rom (.clk(clk), .addr(pc), .data(ir), .reset_pc(reset_pc), .step_pc(step_pc));
    wire [4:0]  op  = ir_valid ? ir[32:28] : NOP;
    wire [6:0]  dst = ir[27:21];
    wire        is_br = op == BR;
    wire        stop  = is_br && dst[1:0] == 3;
    wire        jump  = is_br && (dst[1:0] == 0 || (dst[1:0] == 1 && flag) || (dst[1:0] == 2 && !flag));
    wire        pause = ir_valid && ir[32:28] == NOP && ir[6:0] > 1;   // NOP that waits ir[6:0] clocks
    reg  [6:0]  waiting;
    reg         holding;
    reg         act_we;                        // register 0 is the action
    reg  [1:0]  action_r;

    always @(posedge clk) begin
        done   <= 0;
        act_we <= 0;
        if (rst) begin
            busy     <= 0;
            running  <= 0;
            ir_valid <= 0;
        end else if (!busy) begin
            if (start) begin
                busy     <= 1;
                running  <= 1;
                act_we   <= !reset_episode;
                action_r <= action;
                pc       <= reset_episode ? reset_pc : step_pc;
                prev_obs <= obs;
            end
            ir_valid <= 0;
            holding  <= 0;
        end else if (pause || (holding && waiting != 0)) begin
            ir_valid <= 0;                     // pc keeps pointing at the next instruction
            holding  <= 1;
            waiting  <= pause ? ir[6:0] - 7'd2 : waiting - 7'd1;
        end else begin
            holding  <= 0;
            pc       <= jump ? ir[9:0] : pc + 10'd1;
            ir_valid <= running && !jump && !stop;
            if (stop) begin
                running <= 0;
                busy    <= 0;
                done    <= 1;
            end
        end
    end

    // ---------------- Registers and result schedule ----------------
    // ws[n]: a result to write in n clocks, {valid, unit, register}
    localparam [2:0] U_ALU = 0, U_RNG = 1, U_MUL = 2, U_COS = 3, U_SIN = 4, U_DIV = 5;
    reg  [10:0] ws [0:46];
    wire [31:0] ra, rb, rc;
    reg  [31:0] A, B, C;
    reg  [4:0]  op1;
    reg  [6:0]  imm1;
    reg  [31:0] wd;
    integer n;
    always @(posedge clk) begin
        for (n = 0; n < 46; n = n + 1) ws[n] <= rst ? 11'd0 : ws[n+1];
        ws[46] <= 0;
        if (!rst) case (op)
            NOP, STT, OUT, SETF, BR: ;
            MULQ, MULI: ws[3]  <= {1'b1, U_MUL, dst};
            SINCOS: begin
                        ws[26] <= {1'b1, U_COS, dst};
                        ws[27] <= {1'b1, U_SIN, ir[13:7]};
                    end
            HYP:        ws[26] <= {1'b1, U_COS, dst};
            RECIP:      ws[44] <= {1'b1, U_DIV, dst};
            RNGU, RNGS: ws[1]  <= {1'b1, U_RNG, dst};
            default:    ws[1]  <= {1'b1, U_ALU, dst};
        endcase
        op1  <= rst ? NOP : op;
        imm1 <= ir[6:0];
        A    <= ra;
        B    <= rb;
        C    <= rc;
    end
    physics_regs regs (.clk(clk), .we(ws[0][10] || act_we), .wa(act_we ? 7'd0 : ws[0][6:0]),
        .wd(act_we ? {30'd0, action_r} : wd), .ra(ir[20:14]), .rb(ir[13:7]), .rc(ir[6:0]), .a(ra), .b(rb), .c(rc));

    // ---------------- Adder and logic ----------------
    wire signed [31:0] As = A, Bs = B;
    wire signed [31:0] neg = -As;
    wire               less = As < Bs;
    reg  [31:0] alu, table_mem [0:47];
    wire [5:0]  table_at = imm1[5:0] + (op1 == LDT ? A[5:0] : 6'd0);
    always @(posedge clk) begin
        case (op1)
            ADD:     alu <= A + B;
            SUB:     alu <= A - B;
            MIN:     alu <= less ? A : B;
            MAX:     alu <= less ? B : A;
            LT:      alu <= {31'd0, less};
            LE:      alu <= {31'd0, less || A == B};
            EQ:      alu <= {31'd0, A == B};
            SEL:     alu <= A[0] ? B : C;
            AND:     alu <= A & B;
            OR:      alu <= A | B;
            ABS:     alu <= A[31] ? neg : A;
            SRA1:    alu <= As >>> 1;
            SRA21:   alu <= As >>> 21;
            default: alu <= table_mem[table_at];
        endcase
        if (op1 == STT)  table_mem[table_at] <= A;
        if (op1 == SETF) flag <= A[0];
    end

    // ---------------- Random numbers ----------------
    reg rng_signed;
    assign rng_step = op1 == RNGU || op1 == RNGS;
    always @(posedge clk) rng_signed <= op1 == RNGS;
    wire [31:0] rng_value = rng_signed ? {{11{rng[31]}}, rng[31:11]} : {12'd0, rng[31:12]};

    // ---------------- Multiplier: 3 clocks ----------------
    reg  signed [63:0] m1, m2;
    reg  [31:0]        product;
    reg                raw1, raw2;
    wire signed [63:0] rounded = m2 + 64'sd524288;
    always @(posedge clk) begin
        m1   <= As * Bs;
        m2   <= m1;
        raw1 <= op1 == MULI;
        raw2 <= raw1;
        product <= raw2 ? m2[31:0] : rounded[51:20];
    end

    // ---------------- CORDIC ----------------
    wire signed [31:0] cor1, cor2;
    reg         [31:0] sin_wait;
    // Own input registers: A and B already feed every other unit
    (* keep = "true" *) reg [31:0] cor_a, cor_b;
    reg                cor_vec;
    cordic u_cordic (.clk(clk), .vec(cor_vec), .din1(cor_a), .din2(cor_b), .out1(cor1), .out2(cor2));
    always @(posedge clk) begin
        cor_a    <= A;
        cor_b    <= B;
        cor_vec  <= op1 == HYP;
        sin_wait <= cor2;
    end

    // ---------------- Reciprocal: floor(2^40 / A), one bit per clock ----------------
    reg  [40:0] quotient;
    reg  [32:0] remainder;
    reg  [31:0] divisor;
    reg  [5:0]  div_left;
    wire [33:0] trial = {remainder, div_left == 41} - {2'b00, divisor};
    always @(posedge clk) begin
        if (op1 == RECIP) begin
            divisor   <= A;
            remainder <= 0;
            div_left  <= 41;
        end else if (div_left != 0) begin
            remainder <= trial[33] ? {remainder[31:0], div_left == 41} : trial[32:0];
            quotient  <= {quotient[39:0], !trial[33]};
            div_left  <= div_left - 6'd1;
        end
    end

    always @* case (ws[0][9:7])
        U_RNG:   wd = rng_value;
        U_MUL:   wd = product;
        U_COS:   wd = cor1;
        U_SIN:   wd = sin_wait;
        U_DIV:   wd = quotient[31:0];
        default: wd = alu;
    endcase

    // ---------------- Outputs ----------------
    function signed [15:0] sat16(input signed [31:0] v);
        sat16 = (v > 32767) ? 16'sd32767 : (v < -32768) ? -16'sd32768 : v[15:0];
    endfunction
    wire signed [32:0] obs_round = {As[31], As} + 33'sd512, rew_round = {As[31], As} + 33'sd16384;
    reg  signed [15:0] obs_r [0:7];
    assign obs = {obs_r[7], obs_r[6], obs_r[5], obs_r[4], obs_r[3], obs_r[2], obs_r[1], obs_r[0]};
    always @(posedge clk) if (op1 == OUT) begin
        if (!imm1[3])        obs_r[imm1[2:0]] <= sat16(obs_round >>> 10);
        else if (imm1 == 8)  begin
            reward   <= A;
            reward_q <= sat16(rew_round >>> 15);
        end
        else if (imm1 == 9)  term <= A[0];
        else if (imm1 == 10) over <= A[0];
    end
endmodule
