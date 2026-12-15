#include "benchmarks/common/io_utils.hpp"
#include <iostream>
#include <immintrin.h>
#include <vector>
#include <string>
#include <iomanip>
#include <filesystem>
using namespace std;
namespace fs = std::filesystem;

void gemm_avx2(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K
) {
    // Initialize C to zero
    C.assign(M * N, 0.0);
    
    for (size_t i = 0; i < M; ++i) {

        size_t j = 0;

        // Process 4 doubles at a time
        for (; j + 3 < N; j += 4) {

            // Load 4 C values once
            __m256d c_vec = _mm256_loadu_pd(
                &C[i * N + j]
            );

            // Accumulate over K
            for (size_t k = 0; k < K; ++k) {

                // Broadcast one A value
                __m256d a_vec = _mm256_set1_pd(
                    A[i * K + k]
                );

                // Load 4 consecutive B values
                __m256d b_vec = _mm256_loadu_pd(
                    &B[k * N + j]
                );

                // c = a * b + c
                c_vec = _mm256_fmadd_pd(
                    a_vec,
                    b_vec,
                    c_vec
                );
            }

            // Store after completing all K accumulations
            _mm256_storeu_pd(
                &C[i * N + j],
                c_vec
            );
        }

        // Remaining columns
        for (; j < N; ++j) {

            for (size_t k = 0; k < K; ++k) {

                C[i * N + j] +=
                    A[i * K + k] *
                    B[k * N + j];
            }
        }
    }
}

int main(int argc, char* argv[]) {
    // Default matrix parameters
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

    cout << "Testing AVX2 SIMD GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;

    // 1. Ingest prewritten inputs and golden reference
    const fs::path base_dir(test_dir);
    vector<double> A = load_matrix_bin((base_dir / "A.bin").string(), M * K);
    vector<double> B = load_matrix_bin((base_dir / "B.bin").string(), K * N);
    vector<double> C_ref = load_matrix_bin((base_dir / "C_ref.bin").string(), M * N);
    vector<double> C(M * N, 0.0);

    //warmup iterations
    for (int i = 0; i < warmup_iters; ++i) {
        gemm_avx2(A, B, C, M, N, K);
    }

    // 2. Run AVX2 vectorized kernel
    const auto t0 = std::chrono::steady_clock::now();
    gemm_avx2(A, B, C, M, N, K);
    const auto t1 = std::chrono::steady_clock::now();

    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";
  
    // 3. Verify numerical accuracy (tolerance set to 1e-7)
    bool passed = verify_accuracy(C, C_ref, 1e-7);

    if (passed) {
        cout << "AVX2 GEMM test passed!" << endl;
        return 0;
    } else {
        cerr << "AVX2 GEMM test FAILED accuracy check!" << endl;
        return 1;
    }
}