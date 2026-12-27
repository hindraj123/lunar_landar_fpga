// Circular CORDIC, fully pipelined: one result per clock, 25 clock edges of latency.
// Bit-exact with sincos_cordic() and hyp() in model/int_model.cpp.
//
//   vec = 0: out1 = cos(din1), out2 = sin(din1). din1 is an angle in radians, Q.20,
//            |din1| <= 3 pi. The angle is reduced to [-pi, pi], then folded into
//            [-pi/2, pi/2] (sign flip of both outputs).
//   vec = 1: out1 = sqrt(din1^2 + din2^2), out2 = 0. |din1|, |din2| < 2^28 (Q.20).
//
// 20 iterations, each with 6 guard bits (Q.26), rounded once at the output.
// Shifts and adds only, plus one constant multiply for the vectoring gain 1/K.
// Each stage: x, y shifted by the stage index; z (angle) uses an atan table.
module cordic (
    input                    clk,
    input                    vec,
    input      signed [31:0] din1, din2,
    output reg signed [31:0] out1, out2
);
    localparam N  = 20;
    localparam W  = 40;        // internal width: Q.26 with headroom for the gain
    localparam signed [W-1:0] PI_I     = 210828714;   // pi, Q.26
    localparam signed [W-1:0] HALF_I   = 105414357;   // pi / 2
    localparam signed [W-1:0] TWO_PI_I = 421657428;   // 2 pi
    localparam signed [W-1:0] INVK_I   = 40752055;    // 1 / K, K = prod sqrt(1 + 4^-i), i < 20
    localparam signed [2*W-1:0] RND    = {{(2*W-32){1'b0}}, 1'b1, 31'b0};   // 2^31

    function signed [W-1:0] atan_i (input integer i);   // atan(2^-i), Q.26
        begin
            case (i)
                0:  atan_i = 52707179;   1:  atan_i = 31114864;   2:  atan_i = 16440240;
                3:  atan_i = 8345322;    4:  atan_i = 4188855;    5:  atan_i = 2096470;
                6:  atan_i = 1048491;    7:  atan_i = 524277;     8:  atan_i = 262143;
                9:  atan_i = 131072;     10: atan_i = 65536;      11: atan_i = 32768;
                12: atan_i = 16384;      13: atan_i = 8192;       14: atan_i = 4096;
                15: atan_i = 2048;       16: atan_i = 1024;       17: atan_i = 512;
                18: atan_i = 256;        default: atan_i = 128;
            endcase
        end
    endfunction

    // Input preparation (combinational): Q.20 to Q.26, reduce, fold or take magnitudes
    wire signed [W-1:0] th   = {{2{din1[31]}}, din1, 6'd0};
    wire signed [W-1:0] th1  = (th > PI_I) ? th - TWO_PI_I : (th < -PI_I) ? th + TWO_PI_I : th;
    wire                hi   = th1 > HALF_I;
    wire                lo   = th1 < -HALF_I;
    wire signed [W-1:0] thf  = hi ? th1 - PI_I : lo ? th1 + PI_I : th1;
    wire signed [W-1:0] a    = {{2{din1[31]}}, din1, 6'd0};
    wire signed [W-1:0] b    = {{2{din2[31]}}, din2, 6'd0};
    wire signed [W-1:0] aabs = a[W-1] ? -a : a;
    wire signed [W-1:0] babs = b[W-1] ? -b : b;

    // Pipeline registers: stage k holds the values after k iterations
    reg signed [W-1:0] x [0:N];
    reg signed [W-1:0] y [0:N];
    reg signed [W-1:0] z [0:N];
    reg                v [0:N];      // vectoring mode, travels with the data
    reg                f [0:N];      // flip the outputs (rotation)

    reg  signed [W-1:0]   x_a, c_a, c_b, c_c, s_a, s_b, s_c;
    reg  signed [2*W-1:0] prod_b, prod_c;
    reg                   v_a, v_b, v_c;
    wire signed [2*W-1:0] mag   = prod_c + RND;
    wire signed [W-1:0]   cos_r = c_c + 40'sd32, sin_r = s_c + 40'sd32;

    integer k;
    always @(posedge clk) begin
        // Stage 0: start values
        x[0] <= vec ? aabs : INVK_I;
        y[0] <= vec ? babs : {W{1'b0}};
        z[0] <= vec ? {W{1'b0}} : thf;
        v[0] <= vec;
        f[0] <= (hi | lo) & ~vec;

        // Stages 1..N: one CORDIC iteration each. d = +1 when the decision
        // (z >= 0 in rotation, y < 0 in vectoring) is true; x and y then rotate by +-atan(2^-k).
        for (k = 0; k < N; k = k + 1) begin
            x[k+1] <= (v[k] ? (y[k] < 0) : (z[k] >= 0))
                        ? x[k] - (y[k] >>> k)
                        : x[k] + (y[k] >>> k);
            y[k+1] <= (v[k] ? (y[k] < 0) : (z[k] >= 0))
                        ? y[k] + (x[k] >>> k)
                        : y[k] - (x[k] >>> k);
            z[k+1] <= (v[k] ? (y[k] < 0) : (z[k] >= 0))
                        ? z[k] - atan_i(k)
                        : z[k] + atan_i(k);
            v[k+1] <= v[k];
            f[k+1] <= f[k];
        end

        // Output: the 1/K multiply takes three stages (operand, multiply, DSP output
        // register), then one stage rounds to Q.20. sin/cos wait alongside.
        x_a    <= x[N];
        prod_b <= x_a * INVK_I;
        prod_c <= prod_b;
        c_a <= f[N] ? -x[N] : x[N];   s_a <= f[N] ? -y[N] : y[N];   v_a <= v[N];
        c_b <= c_a;                   s_b <= s_a;                   v_b <= v_a;
        c_c <= c_b;                   s_c <= s_b;                   v_c <= v_b;
        out1 <= v_c ? mag[63:32] : cos_r[37:6];
        out2 <= v_c ? 32'sd0     : sin_r[37:6];
    end
endmodule
