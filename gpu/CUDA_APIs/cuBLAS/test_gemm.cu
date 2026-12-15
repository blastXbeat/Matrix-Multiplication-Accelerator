#include "benchmarks/common/io_utils.hpp"
#include <algorithm>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <iomanip>
#include <iostream>
#include <stdio.h>
#include <string>
#include <vector>
using namespace std;

//check for CUDA errors
#define CHECK_CUDA(call) { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error in %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
    } \
}

//check for cuBLAS errors
#define CHECK_CUBLAS(call) { \
    cublasStatus_t status = call; \
    if (status != CUBLAS_STATUS_SUCCESS) { \
        fprintf(stderr, "cuBLAS error in %s:%d: %d\n", __FILE__, __LINE__, status); \
        exit(EXIT_FAILURE); \
    } \
}

int main(int argc, char* argv[]) {
    nvtxRangePush("Matrix Multiplication Testing");

    // Default matrix dimensions
    int M = 512;
    int N = 512;
    int K = 512;
    string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    // Allow overriding test directory, dimensions, and optional warmup count:
    // ./test_runner <test_dir> <M> <N> <K> [warmup_iters]
    if (argc >= 5) {
        test_dir = argv[1];
        M = stoi(argv[2]);
        N = stoi(argv[3]);
        K = stoi(argv[4]);
    }
    if (argc >= 6) {
        warmup_iters = max(0, stoi(argv[5]));
    }

    cout << "Testing cuBLAS with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;

    // Calculate matrix sizes in elements and bytes
    size_t elems_A = static_cast<size_t>(M) * K;
    size_t elems_B = static_cast<size_t>(K) * N;
    size_t elems_C = static_cast<size_t>(M) * N;

    // 1. Load precomputed inputs and golden reference solution
    vector<double> A = load_matrix_bin(test_dir + "A.bin", elems_A);
    vector<double> B = load_matrix_bin(test_dir + "B.bin", elems_B);
    vector<double> C_ref = load_matrix_bin(test_dir + "C_ref.bin", elems_C);

    // Convert inputs to float for the kernels and prepare output buffer
    vector<float> h_A(A.begin(), A.end());
    vector<float> h_B(B.begin(), B.end());
    vector<float> h_C(elems_C, 0.0f);

    size_t size_A = elems_A * sizeof(float);
    size_t size_B = elems_B * sizeof(float);
    size_t size_C = elems_C * sizeof(float);

    // Declare device pointers
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;

    // CUDA & cuBLAS setup
    cublasHandle_t handle;
    CHECK_CUBLAS(cublasCreate(&handle));

    // Allocate device memory
    nvtxRangePush("Memory Allocation");
    CHECK_CUDA(cudaMalloc(&d_A, size_A));
    CHECK_CUDA(cudaMalloc(&d_B, size_B));
    CHECK_CUDA(cudaMalloc(&d_C, size_C));
    nvtxRangePop();

    nvtxRangePush("Memory Copy H2D");
    CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));
    nvtxRangePop();

    float alpha = 1.0f, beta = 0.0f;

    // Warmup runs (excludes cuBLAS lazy init / kernel selection from timed window)
    if (warmup_iters > 0) {
        nvtxRangePush("Warmup");
        for (int w = 0; w < warmup_iters; ++w) {
            CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N));
        }
        CHECK_CUDA(cudaDeviceSynchronize());
        nvtxRangePop();
    }

    // Reset d_C outside the timed window when beta == 0.0 (overwrites C, kept for consistency)
    CHECK_CUDA(cudaMemset(d_C, 0, size_C));
    CHECK_CUDA(cudaDeviceSynchronize());

    // Create CUDA events for pure compute timing
    cudaEvent_t start, stop;
    CHECK_CUDA(cudaEventCreate(&start));
    CHECK_CUDA(cudaEventCreate(&stop));

    // Perform GEMM and time it
    nvtxRangePush("Kernel Execution");
    CHECK_CUDA(cudaEventRecord(start, 0));
    CHECK_CUBLAS(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, d_B, N, d_A, K, &beta, d_C, N));
    CHECK_CUDA(cudaEventRecord(stop, 0));
    CHECK_CUDA(cudaEventSynchronize(stop));
    nvtxRangePop();

    float elapsed_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));
    double elapsed_sec = static_cast<double>(elapsed_ms) / 1000.0;

    // Clean up CUDA events
    CHECK_CUDA(cudaEventDestroy(start));
    CHECK_CUDA(cudaEventDestroy(stop));

    nvtxRangePush("Memory Copy D2H");
    CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost));
    nvtxRangePop();

    vector<double> C_out(h_C.begin(), h_C.end());

    // Verify accuracy (tolerance set to 1e-4)
    bool passed = verify_accuracy(C_out, C_ref, 1e-4);

    // Clean up
    CHECK_CUDA(cudaFree(d_A));
    CHECK_CUDA(cudaFree(d_B));
    CHECK_CUDA(cudaFree(d_C));
    CHECK_CUBLAS(cublasDestroy(handle));

    nvtxRangePop();

    cout << setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";

    if (passed) {
        cout << "GEMM using cuBLAS test passed!" << endl;
        return 0;
    } else {
        cerr << "GEMM using cuBLAS test FAILED accuracy check!" << endl;
        return 1;
    }
}