module fp16_class #(
    parameter DATA_WIDTH = 16
)(
    input logic [DATA_WIDTH-1:0] f,
    output logic snan , qnan , inf , zero , norm , subnorm
);

    logic expOnes , expZeroes , sigZeroes;
    assign expOnes = &f[14:10];
    assign expZeroes = ~|f[14:10];
    assign sigZeroes = ~|f[9:0];

    //Classifying 
    assign snan = expOnes & ~sigZeroes & ~f[9];
    assign qnan = expOnes & f[9];
    assign inf = expOnes & sigZeroes;
    assign zero = expZeroes & sigZeroes;
    assign subnorm = expZeroes & ~sigZeroes;
    assign norm = ~expOnes & ~expZeroes;
    
endmodule