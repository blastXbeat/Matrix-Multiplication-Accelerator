#include <cublasXt.h>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmarks/common/io_utils.hpp"

//check for CUDA errors
#define CHECK_CUBLAS(call)                                                       \
    do {                                                                         \
        cublasStatus_t status = (call);                                          \
        if (status != CUBLAS_STATUS_SUCCESS) {                                   \
            std::cerr << "cuBLAS error in " << __FILE__ << ":" << __LINE__      \
                      << " (status: " << status << ")\n";                       \
            return 1;                                                            \
        }                                                                        \
    } while (0)

int main(int argc, char* argv[]) {
    nvtxRangePush("Matrix Multiplication Testing");

    int M = 512;
    int N = 512;
    int K = 512;
    std::string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    if (argc != 1 && argc != 5 && argc != 6) {
        std::cerr << "Usage: " << argv[0] << " [<test_dir> <M> <N> <K> [warmup_iters]]\n";
        nvtxRangePop();
        return 1;
    }

    if (argc >= 5) {
        try {
            test_dir = argv[1];
            M = std::stoi(argv[2]);
            N = std::stoi(argv[3]);
            K = std::stoi(argv[4]);
            if (M <= 0 || N <= 0 || K <= 0) {
                std::cerr << "Dimensions M, N, and K must be positive.\n";
                nvtxRangePop();
                return 1;
            }
            if (argc >= 6) {
                warmup_iters = std::max(0, std::stoi(argv[5]));
            }
        } catch (const std::exception& e) {
            std::cerr << "Invalid CLI arguments: " << e.what() << "\n";
            nvtxRangePop();
            return 1;
        }
    }

    std::cout << "Testing cuBLASXt with dataset from: " << test_dir << "\n";
    std::cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]\n";

    const size_t elems_A = static_cast<size_t>(M) * static_cast<size_t>(K);
    const size_t elems_B = static_cast<size_t>(K) * static_cast<size_t>(N);
    const size_t elems_C = static_cast<size_t>(M) * static_cast<size_t>(N);

    std::vector<double> A = load_matrix_bin(test_dir + "A.bin", elems_A);
    std::vector<double> B = load_matrix_bin(test_dir + "B.bin", elems_B);
    std::vector<double> C_ref = load_matrix_bin(test_dir + "C_ref.bin", elems_C);

    std::vector<float> h_A(A.begin(), A.end());
    std::vector<float> h_B(B.begin(), B.end());
    std::vector<float> h_C(elems_C, 0.0f);

    // Free double input buffers once converted to float
    std::vector<double>().swap(A);
    std::vector<double>().swap(B);

    // Initialize cuBLASXt
    cublasXtHandle_t handle = nullptr;
    CHECK_CUBLAS(cublasXtCreate(&handle));

    // Select devices for cuBLASXt
    int devices[1] = {0};
    cublasStatus_t status = cublasXtDeviceSelect(handle, 1, devices);
    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cublasXtDeviceSelect failed: " << status << "\n";
        cublasXtDestroy(handle);
        nvtxRangePop();
        return 1;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    if (warmup_iters > 0) {
        nvtxRangePush("Warmup");
        for (int w = 0; w < warmup_iters; ++w) {
            status = cublasXtSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                   N, M, K, &alpha,
                                   h_B.data(), N,
                                   h_A.data(), K,
                                   &beta, h_C.data(), N);
            if (status != CUBLAS_STATUS_SUCCESS) {
                std::cerr << "cublasXtSgemm warmup failed: " << status << "\n";
                cublasXtDestroy(handle);
                nvtxRangePop();
                return 1;
            }
        }
        nvtxRangePop();
    }

    // Reset h_C outside the timed window
    std::fill(h_C.begin(), h_C.end(), 0.0f);

    // Start timing the GEMM operation
    nvtxRangePush("Kernel Execution");
    const auto t0 = std::chrono::steady_clock::now();
    status = cublasXtSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                           N, M, K, &alpha,
                           h_B.data(), N,
                           h_A.data(), K,
                           &beta, h_C.data(), N);
    const auto t1 = std::chrono::steady_clock::now();
    nvtxRangePop();

    // Destroy the cuBLASXt handle
    cublasXtDestroy(handle);

    if (status != CUBLAS_STATUS_SUCCESS) {
        std::cerr << "cublasXtSgemm failed: " << status << "\n";
        nvtxRangePop();
        return 1;
    }

    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();
    std::cout << std::setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";

    std::vector<double> C_out(h_C.begin(), h_C.end());
    const bool passed = verify_accuracy(C_out, C_ref, 1e-4);

    nvtxRangePop();

    if (passed) {
        std::cout << "GEMM using cuBLASXt test passed!\n";
        return 0;
    } else {
        std::cerr << "GEMM using cuBLASXt test FAILED accuracy check!\n";
        return 1;
    }
}