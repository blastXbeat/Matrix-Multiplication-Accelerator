#include "benchmarks/common/io_utils.hpp"
#include <iostream>
#include <vector>
#include <string>
#include <omp.h>
using namespace std;

// Forward declaration of the kernel
void gemm_omp(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K,
    size_t BLOCK_SIZE
);

int main(int argc, char* argv[]) {
    // Default matrix dimensions & block configuration
    size_t M = 512;
    size_t N = 512;
    size_t K = 512;
    size_t BLOCK_SIZE = 64;
    string test_dir = "verification/data/random/square/square_512/";

    // Allow overriding test path and sizes via CLI:
    // ./test_runner <test_dir> <M> <N> <K> [BLOCK_SIZE]
    if (argc >= 5) {
        test_dir = argv[1];
        M = stoul(argv[2]);
        N = stoul(argv[3]);
        K = stoul(argv[4]);
        if (argc >= 6) {
            BLOCK_SIZE = stoul(argv[5]);
        }
    }

    cout << "Testing OpenMP GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;
    cout << "Threads used: " << omp_get_max_threads() << endl;

    // 1. Ingest prewritten test cases and golden reference
    vector<double> A = load_matrix_bin(test_dir + "A.bin", M * K);
    vector<double> B = load_matrix_bin(test_dir + "B.bin", K * N);
    vector<double> C_ref = load_matrix_bin(test_dir + "C_ref.bin", M * N);
    vector<double> C(M * N, 0.0);

    // 2. Execute implementation
    gemm_omp(A, B, C, M, N, K, BLOCK_SIZE);

    // 3. Verify numerical accuracy (tolerance set to 1e-7)
    bool passed = verify_accuracy(C, C_ref, 1e-7);

    if (passed) {
        cout << "OpenMP GEMM test passed!" << endl;
        return 0;
    } else {
        cerr << "OpenMP GEMM test FAILED accuracy check!" << endl;
        return 1;
    }
}