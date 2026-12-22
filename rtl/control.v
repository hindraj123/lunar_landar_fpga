// Control unit: fetches 64-bit instructions and runs them one at a time, in order.
// Assembler and instruction list: scripts/assemble.py. Programs: programs/*.asm
//
//   [63:60] op   0 HALT  1 DNN  2 ALU  3 BRANCH  4 EXT  5 RAND  6 OBS
//   DNN     see rtl/dnn_engine.v
//   ALU     [59:56] fn  [55:52] rd  [51:48] rs  [47:44] rt  [43] imm  [36:32] shift  [31:0] imm
//   BRANCH  [59:56] cond            [51:48] rs  [47:44] rt  [43] imm  [42:35] target [31:0] imm
//   EXT     [59:56] unit command (physics, replay buffer): start pulse, then wait for ext_done
//   RAND    [55:52] rd   next xorshift32 value
//   OBS     [8:0] row    copy the current observation into the activation memory
//
// 16 registers of 32 bits, unsigned. r13 is the action sent to the physics.
// Read only: r14 = best action from the DNN engine, r15 = ext_flags.
module control (
    input              clk, rst,
    input              prog_we,                // only while busy is 0
    input       [7:0]  prog_addr,
    input       [63:0] prog_data,
    input              seed_we,
    input       [31:0] seed,                   // must not be 0
    input              start,
    input       [7:0]  start_pc,
    output reg         busy, done,
    // DNN engine
    output reg         dnn_start, obs_we,
    output      [59:0] dnn_op,
    input              dnn_busy, opt_busy,
    input       [1:0]  best_action,
    // Physics and replay buffer
    output reg         ext_start,
    output      [3:0]  ext_cmd,
    input              ext_done,
    input       [3:0]  ext_flags,
    output      [1:0]  action,
    input              ext_rng_step,           // one new random number
    output reg  [31:0] rng
);
    reg [63:0] imem [0:255];
    reg [63:0] ir;
    reg [7:0]  pc;
    reg [31:0] regs [0:15];
    reg [31:0] a, b, r13;
    reg [47:0] product;
    reg [2:0]  state;
    localparam FETCH = 0, DECODE = 1, READ = 2, EXEC = 3, WAIT = 4;

    wire [3:0] op = ir[63:60], fn = ir[59:56], rd = ir[55:52];
    assign dnn_op  = ir[59:0];
    assign ext_cmd = fn;
    assign action  = r13[1:0];

    wire [31:0] x1 = rng ^ (rng << 13), x2 = x1 ^ (x1 >> 17), rng_next = x2 ^ (x2 << 5);

    reg         taken;
    reg  [31:0] result;
    wire [47:0] shifted = product >> ir[36:32];
    always @* begin
        case (fn)
            0:       taken = 1;
            1:       taken = a == b;
            2:       taken = a != b;
            3:       taken = a < b;
            default: taken = a >= b;
        endcase
        case (fn)
            0:       result = a + b;
            1:       result = a - b;
            2:       result = a & b;
            3:       result = a > b ? a : b;
            4:       result = shifted[31:0];
            5:       result = b;
            default: result = a >> b[4:0];
        endcase
        if (op == 5) result = rng_next;
    end
    wire reg_we = state == WAIT && (op == 2 || op == 5);

    function [31:0] read(input [3:0] r, input [31:0] v);
        read = (r == 14) ? {30'd0, best_action} : (r == 15) ? {28'd0, ext_flags} : v;
    endfunction

    always @(posedge clk) begin
        if (prog_we) imem[prog_addr] <= prog_data;
        ir <= (state == DECODE) ? imem[pc] : ir;
        if (reg_we) regs[rd] <= result;
        if (reg_we && rd == 13) r13 <= result;
        if (state == READ) begin
            a <= read(ir[51:48], regs[ir[51:48]]);
            b <= ir[43] ? ir[31:0] : read(ir[47:44], regs[ir[47:44]]);
        end
        product <= a * b[15:0];

        if (seed_we) rng <= seed;
        else if (ext_rng_step || (state == WAIT && op == 5)) rng <= rng_next;

        done      <= 0;
        dnn_start <= 0;
        ext_start <= 0;
        obs_we    <= 0;
        if (rst) begin
            busy  <= 0;
            state <= FETCH;
        end else if (!busy) begin
            state <= FETCH;
            if (start) begin
                busy <= 1;
                pc   <= start_pc;
            end
        end else case (state)
            FETCH:  state <= DECODE;
            DECODE: state <= READ;
            READ:   state <= EXEC;
            EXEC: begin                        // start the unit, or let the multiplier finish
                pc    <= pc + 8'd1;
                state <= WAIT;
                case (op)
                    // A forward pass needs the weights of the last update
                    1: if (dnn_busy || (opt_busy && fn[3:2] == 0)) begin
                           pc    <= pc;
                           state <= EXEC;
                       end else dnn_start <= 1;
                    4: ext_start <= 1;
                    6: obs_we    <= 1;
                    default: ;
                endcase
            end
            default: case (op)                 // WAIT
                0: if (!opt_busy && !dnn_busy) begin
                       busy <= 0;
                       done <= 1;
                   end
                1: if (!dnn_start && !dnn_busy) state <= FETCH;
                3: begin
                       if (taken) pc <= ir[42:35];
                       state <= FETCH;
                   end
                4: if (ext_done) state <= FETCH;
                default: state <= FETCH;
            endcase
        endcase
    end
endmodule
