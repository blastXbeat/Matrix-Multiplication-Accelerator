#include "benchmarks/common/io_utils.hpp"
#include <iostream>
#include <vector>
#include <string>
using namespace std;

// Forward declaration for the naive 1D contiguous kernel
void gemm_contiguos(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M, size_t N, size_t K
);

int main(int argc, char* argv[]) {
    // Default matrix dimensions
    size_t M = 512;
    size_t N = 512;
    size_t K = 512;
    string test_dir = "verification/data/random/square/square_512/";

    // Allow overriding test directory and dimensions via CLI:
    // ./test_runner <test_dir> <M> <N> <K>
    if (argc >= 5) {
        test_dir = argv[1];
        M = stoul(argv[2]);
        N = stoul(argv[3]);
        K = stoul(argv[4]);
    }

    cout << "Testing Naive GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;

    // 1. Load precomputed inputs and golden reference solution
    vector<double> A = load_matrix_bin(test_dir + "A.bin", M * K);
    vector<double> B = load_matrix_bin(test_dir + "B.bin", K * N);
    vector<double> C_ref = load_matrix_bin(test_dir + "C_ref.bin", M * N);
    vector<double> C(M * N, 0.0);

    // 2. Execute naive kernel
    gemm_contiguos(A, B, C, M, N, K);

    // 3. Verify accuracy (tolerance set to 1e-7)
    bool passed = verify_accuracy(C, C_ref, 1e-7);

    if (passed) {
        cout << "Naive GEMM test passed!" << endl;
        return 0;
    } else {
        cerr << "Naive GEMM test FAILED accuracy check!" << endl;
        return 1;
    }
}