#include "benchmarks/common/io_utils.hpp"
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <cassert>
#include <vector>
#include <string>
using namespace std;
namespace fs = std::filesystem;

void gemm_loop_reord(const vector<double>& A, const vector<double>& B, vector<double>& C, size_t M, size_t N, size_t K) {
    assert(A.size() == M * K);
    assert(B.size() == K * N);
    assert(C.size() == M * N);

    for (size_t i = 0; i < M; ++i) {
        for (size_t k = 0; k < K; ++k) {
            for (size_t j = 0; j < N; ++j) {
                C[i * N + j] += A[i * K + k] * B[k * N + j];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    // Default matrix dimensions
    size_t M = 512;
    size_t N = 512;
    size_t K = 512;
    string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    // Allow CLI overrides: ./test_runner <test_dir> <M> <N> <K>
    if (argc >= 6) {
        test_dir = argv[1];
        M = stoul(argv[2]);
        N = stoul(argv[3]);
        K = stoul(argv[4]);
        warmup_iters = std::max(0, std::stoi(argv[5]));
    }

    cout << "Testing Loop-Reordered GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;

    //  Load inputs and precomputed golden reference
    const fs::path base_dir(test_dir);
    vector<double> A = load_matrix_bin((base_dir / "A.bin").string(), M * K);
    vector<double> B = load_matrix_bin((base_dir / "B.bin").string(), K * N);
    vector<double> C_ref = load_matrix_bin((base_dir / "C_ref.bin").string(), M * N);
    vector<double> C(M * N, 0.0);

    //warmup iterations
    for (int i = 0; i < warmup_iters; ++i) {
        gemm_loop_reord(A, B, C, M, N, K);
    }

    // Required for accumulating kernels (C += A*B) so warmup passes don't remain in C
    std::fill(C.begin(), C.end(), 0.0);

    // Run loop reordered kernel
    const auto t0 = std::chrono::steady_clock::now();
    gemm_loop_reord(A, B, C, M, N, K);
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";

    // 3. Verify accuracy (tolerance set to 1e-7)
    bool passed = verify_accuracy(C, C_ref, 1e-7);

    if (passed) {
        cout << "Loop-Reordered GEMM test passed!" << endl;
        return 0;
    } else {
        cerr << "Loop-Reordered GEMM test FAILED accuracy check!" << endl;
        return 1;
    }
}