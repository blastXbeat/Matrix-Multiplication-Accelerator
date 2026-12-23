`timescale 1ns / 1ps

module fp16_class_tb;
    logic [15:0] f;
    logic        snan, qnan, inf, zero, subnorm, norm;

    int unsigned n_snan, n_qnan, n_inf, n_zero, n_subnorm, n_norm;

    fp16_class dut (
        .f       (f),
        .snan    (snan),
        .qnan    (qnan),
        .inf     (inf),
        .zero    (zero),
        .subnorm (subnorm),
        .norm    (norm)
    );

    initial begin
        f         = '0;
        n_snan    = 0;
        n_qnan    = 0;
        n_inf     = 0;
        n_zero    = 0;
        n_subnorm = 0;
        n_norm    = 0;

        for (int i = 0; i < (1 << 16); i++) begin
            f = i[15:0];
            #1; // let combinational outputs settle

            if (!$onehot({snan, qnan, inf, zero, subnorm, norm})) begin
                $fatal(1, "Non-onehot class at f=%h: %b", f, {snan, qnan, inf, zero, subnorm, norm});
            end

            unique case (1'b1)
                snan:    n_snan++;
                qnan:    n_qnan++;
                inf:     n_inf++;
                zero:    n_zero++;
                subnorm: n_subnorm++;
                norm:    n_norm++;
            endcase

            #9; // total 10 ns per vector
        end

        $display("sNaNs     : %0d", n_snan);
        $display("qNaNs     : %0d", n_qnan);
        $display("Infinities: %0d", n_inf);
        $display("Zeroes    : %0d", n_zero);
        $display("Subnormals: %0d", n_subnorm);
        $display("Normals   : %0d", n_norm);
        $display("Total     : %0d", n_snan + n_qnan + n_inf + n_zero + n_subnorm + n_norm);
        $finish;
    end
endmodule