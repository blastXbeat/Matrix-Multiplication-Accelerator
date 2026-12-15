#include "benchmarks/common/io_utils.hpp"
#include <cblas.h>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <filesystem>
#include <stdexcept>
using namespace std;
namespace fs = std::filesystem;

void gemm_openblas(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K
) {
    // Ensure that the input matrices are of the correct size
    if (A.size() != M * K || B.size() != K * N || C.size() != M * N) {
        throw std::invalid_argument("Matrix dimensions do not match.");
    }

    // Perform the matrix multiplication using OpenBLAS
    cblas_dgemm(
        CblasRowMajor, // Row-major order
        CblasNoTrans,  // No transpose for A
        CblasNoTrans,  // No transpose for B
        M,             // Number of rows in A and C
        N,             // Number of columns in B and C
        K,             // Number of columns in A and rows in B
        1.0,           // Alpha (scaling factor for A*B)
        A.data(),      // Pointer to matrix A
        K,             // Leading dimension of A
        B.data(),      // Pointer to matrix B
        N,             // Leading dimension of B
        0.0,           // Beta (scaling factor for C)
        C.data(),      // Pointer to matrix C
        N              // Leading dimension of C
    );
}

int main(int argc, char* argv[]) {
    // Default matrix parameters
    size_t M = 512;
    size_t N = 512;
    size_t K = 512;
    string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    // Allow CLI overrides: ./test_runner <test_dir> <M> <N> <K> [warmup_iters]
    if (argc >= 6) {
        test_dir = argv[1];
        M = std::stoul(argv[2]);
        N = std::stoul(argv[3]);
        K = std::stoul(argv[4]);
        warmup_iters = std::max(0, std::stoi(argv[5]));
    }

    cout << "Testing OpenBLAS GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;

    // 1. Load inputs and precomputed golden reference
    const fs::path base_dir(test_dir);
    std::vector<double> A = load_matrix_bin((base_dir / "A.bin").string(), M * K);
    std::vector<double> B = load_matrix_bin((base_dir / "B.bin").string(), K * N);
    std::vector<double> C_ref = load_matrix_bin((base_dir / "C_ref.bin").string(), M * N);
    std::vector<double> C(M * N, 0.0);

    // Warmup (C is not verified afterward)
    for (int w = 0; w < warmup_iters; ++w) {
        gemm_openblas(A, B, C, M, N, K);
    }

    // 2. Run OpenBLAS wrapper
    const auto t0 = std::chrono::steady_clock::now();
    gemm_openblas(A, B, C, M, N, K);
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";

    // 3. Verify numerical accuracy (tolerance set to 1e-7)
    bool passed = verify_accuracy(C, C_ref, 1e-7);

    if (passed) {
        cout << "OpenBLAS GEMM test passed!" << endl;
        return 0;
    } else {
        cerr << "OpenBLAS GEMM test FAILED accuracy check!" << endl;
        return 1;
    }
}