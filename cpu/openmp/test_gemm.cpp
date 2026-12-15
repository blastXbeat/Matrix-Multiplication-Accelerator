#include "benchmarks/common/io_utils.hpp"
#include <iostream>
#include <iomanip>
#include <filesystem>
#include <cmath>
#include <cassert>
#include <vector>
#include <string>
#include <omp.h>
using namespace std;
namespace fs = std::filesystem;

void gemm_omp(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K,
    size_t BLOCK_SIZE
){
    assert(A.size() == M * K);
    assert(B.size() == K * N);
    assert(C.size() == M * N);

    #pragma omp parallel for schedule(static)
    for (size_t ii = 0; ii < M; ii += BLOCK_SIZE){
        size_t i_max = min(ii + BLOCK_SIZE, M);

        for (size_t kk = 0; kk < K; kk += BLOCK_SIZE){
            size_t k_max = min(kk + BLOCK_SIZE, K);
            
            for (size_t jj = 0; jj < N; jj += BLOCK_SIZE){
                size_t j_max = min(jj + BLOCK_SIZE, N);


                for (size_t i = ii; i < i_max; ++i){
                    for (size_t k = kk; k < k_max; ++k){

                        double a_ik = A[i * K + k];
                        for (size_t j = jj; j < j_max; ++j){
                            C[i * N + j] += a_ik * B[k * N + j];
                        }
                    }
                }
            }
        }
    }
}

int main(int argc, char* argv[]) {
    // Default matrix dimensions & block configuration
    size_t M = 512;
    size_t N = 512;
    size_t K = 512;
    size_t BLOCK_SIZE = 64;
    string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    // Allow overriding test path and sizes via CLI:
    // ./test_runner <test_dir> <M> <N> <K> [BLOCK_SIZE]
    if (argc >= 7) {
        test_dir = argv[1];
        M = stoul(argv[2]);
        N = stoul(argv[3]);
        K = stoul(argv[4]);
        warmup_iters = std::max(0, std::stoi(argv[5]));
        if (argc >= 7) {
            BLOCK_SIZE = stoul(argv[6]);
        }
    }

    cout << "Testing OpenMP GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;
    cout << "Threads used: " << omp_get_max_threads() << endl;

    // 1. Ingest prewritten test cases and golden reference
    const fs::path base_dir(test_dir);
    vector<double> A = load_matrix_bin((base_dir / "A.bin").string(), M * K);
    vector<double> B = load_matrix_bin((base_dir / "B.bin").string(), K * N);
    vector<double> C_ref = load_matrix_bin((base_dir / "C_ref.bin").string(), M * N);
    vector<double> C(M * N, 0.0);

    //warmup iterations
    for (int i = 0; i < warmup_iters; ++i) {
        gemm_omp(A, B, C, M, N, K, BLOCK_SIZE);
    }

    // Required for accumulating kernels (C += A*B) so warmup passes don't remain in C
    std::fill(C.begin(), C.end(), 0.0);
    
    // 2. Execute implementation
    const auto t0 = std::chrono::steady_clock::now();
    gemm_omp(A, B, C, M, N, K, BLOCK_SIZE);
    const auto t1 = std::chrono::steady_clock::now();
    
    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";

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