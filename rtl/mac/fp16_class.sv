module fp16_class #(
    parameter DATA_WIDTH = 16
)(
    input logic [DATA_WIDTH-1:0] f,
    output logic snan , qnan , inf , zero , norm , subnorm
);

endmodule