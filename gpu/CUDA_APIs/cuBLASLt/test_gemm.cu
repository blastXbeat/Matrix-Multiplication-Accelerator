#include <cublasLt.h>
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "benchmarks/common/io_utils.hpp"

//check for CUDA errors
#define CHECK_CUDA(call)                                                       \
    do {                                                                       \
        cudaError_t err = (call);                                              \
        if (err != cudaSuccess) {                                              \
            std::cerr << "CUDA error at " << __FILE__ << ":" << __LINE__      \
                      << " - " << cudaGetErrorString(err) << "\n";           \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

//check for cuBLAS errors
#define CHECK_CUBLAS(call)                                                     \
    do {                                                                       \
        cublasStatus_t status = (call);                                        \
        if (status != CUBLAS_STATUS_SUCCESS) {                                 \
            std::cerr << "cuBLAS error at " << __FILE__ << ":" << __LINE__    \
                      << " - status " << status << "\n";                     \
            goto cleanup;                                                      \
        }                                                                      \
    } while (0)

int main(int argc, char* argv[]) {
    int exit_code = 1;
    bool nvtx_pushed = false;

    float* d_A = nullptr;
    float* d_B = nullptr;
    float* d_C = nullptr;

    cudaEvent_t start = nullptr;
    cudaEvent_t stop = nullptr;

    cublasLtHandle_t handle = nullptr;
    cublasLtMatrixLayout_t matA_fp32 = nullptr;
    cublasLtMatrixLayout_t matB_fp32 = nullptr;
    cublasLtMatrixLayout_t matC_fp32 = nullptr;
    cublasLtMatmulDesc_t matmulDesc_fp32 = nullptr;

    nvtxRangePush("Matrix Multiplication Testing");
    nvtx_pushed = true;

    int M = 512;
    int N = 512;
    int K = 512;
    std::string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    if (argc != 1 && argc != 5 && argc != 6) {
        std::cerr << "Usage: " << argv[0] << " [<test_dir> <M> <N> <K> [warmup_iters]]\n";
        goto cleanup;
    }

    if (argc >= 5) {
        try {
            test_dir = argv[1];
            M = std::stoi(argv[2]);
            N = std::stoi(argv[3]);
            K = std::stoi(argv[4]);
            if (M <= 0 || N <= 0 || K <= 0) {
                std::cerr << "Dimensions M, N, and K must be positive.\n";
                goto cleanup;
            }
            if (argc >= 6) {
                warmup_iters = std::max(0, std::stoi(argv[5]));
            }
        } catch (const std::exception& e) {
            std::cerr << "Invalid CLI arguments: " << e.what() << "\n";
            goto cleanup;
        }
    }

    std::cout << "Testing cuBLASLt with dataset from: " << test_dir << "\n";
    std::cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]\n";

    {
        const size_t elems_A = static_cast<size_t>(M) * static_cast<size_t>(K);
        const size_t elems_B = static_cast<size_t>(K) * static_cast<size_t>(N);
        const size_t elems_C = static_cast<size_t>(M) * static_cast<size_t>(N);

        std::vector<double> A = load_matrix_bin(test_dir + "A.bin", elems_A);
        std::vector<double> B = load_matrix_bin(test_dir + "B.bin", elems_B);
        std::vector<double> C_ref = load_matrix_bin(test_dir + "C_ref.bin", elems_C);

        std::vector<float> h_A(A.begin(), A.end());
        std::vector<float> h_B(B.begin(), B.end());
        std::vector<float> h_C(elems_C, 0.0f);

        // Release double A and B buffers once converted to float
        std::vector<double>().swap(A);
        std::vector<double>().swap(B);

        const size_t size_A = elems_A * sizeof(float);
        const size_t size_B = elems_B * sizeof(float);
        const size_t size_C = elems_C * sizeof(float);

        CHECK_CUBLAS(cublasLtCreate(&handle));

        nvtxRangePush("Memory Allocation");
        CHECK_CUDA(cudaMalloc(&d_A, size_A));
        CHECK_CUDA(cudaMalloc(&d_B, size_B));
        CHECK_CUDA(cudaMalloc(&d_C, size_C));
        nvtxRangePop();

        nvtxRangePush("Memory Copy H2D");
        CHECK_CUDA(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));
        nvtxRangePop();

        // Create matrix layouts and matmul descriptor for FP32
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matA_fp32, CUDA_R_32F, K, M, K));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matB_fp32, CUDA_R_32F, N, K, N));
        CHECK_CUBLAS(cublasLtMatrixLayoutCreate(&matC_fp32, CUDA_R_32F, N, M, N));
        CHECK_CUBLAS(cublasLtMatmulDescCreate(&matmulDesc_fp32, CUBLAS_COMPUTE_32F, CUDA_R_32F));

        // Set attributes for the matmul descriptor
        const cublasOperation_t transa = CUBLAS_OP_N;
        const cublasOperation_t transb = CUBLAS_OP_N;
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            matmulDesc_fp32, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)));
        CHECK_CUBLAS(cublasLtMatmulDescSetAttribute(
            matmulDesc_fp32, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)));

        // Set alpha and beta values for the GEMM operation
        const float alpha = 1.0f;
        const float beta = 0.0f;

        if (warmup_iters > 0) {
            nvtxRangePush("Warmup");
            for (int w = 0; w < warmup_iters; ++w) {
                CHECK_CUBLAS(cublasLtMatmul(
                    handle, matmulDesc_fp32, &alpha,
                    d_B, matB_fp32,
                    d_A, matA_fp32,
                    &beta,
                    d_C, matC_fp32,
                    d_C, matC_fp32,
                    nullptr, nullptr, 0, 0));
            }
            CHECK_CUDA(cudaDeviceSynchronize());
            nvtxRangePop();
        }

        // Clear the output buffer before timing
        CHECK_CUDA(cudaMemset(d_C, 0, size_C));
        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));

        // Perform GEMM and time it
        nvtxRangePush("Kernel Execution");
        CHECK_CUDA(cudaEventRecord(start, 0));
        CHECK_CUBLAS(cublasLtMatmul(
            handle, matmulDesc_fp32, &alpha,
            d_B, matB_fp32,
            d_A, matA_fp32,
            &beta,
            d_C, matC_fp32,
            d_C, matC_fp32,
            nullptr, nullptr, 0, 0));
        CHECK_CUDA(cudaEventRecord(stop, 0));
        CHECK_CUDA(cudaEventSynchronize(stop));
        nvtxRangePop();

        float elapsed_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&elapsed_ms, start, stop));
        const double elapsed_sec = static_cast<double>(elapsed_ms) / 1000.0;

        CHECK_CUDA(cudaEventDestroy(stop));
        stop = nullptr;
        CHECK_CUDA(cudaEventDestroy(start));
        start = nullptr;

        std::cout << std::setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";

        nvtxRangePush("Memory Copy D2H");
        CHECK_CUDA(cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost));
        nvtxRangePop();

        std::vector<double> C_out(h_C.begin(), h_C.end());
        const bool passed = verify_accuracy(C_out, C_ref, 1e-3);

        if (passed) {
            std::cout << "GEMM using cuBLASLt test passed!\n";
            exit_code = 0;
        } else {
            std::cerr << "GEMM using cuBLASLt test FAILED accuracy check!\n";
            exit_code = 1;
        }
    }

cleanup:
    if (stop) cudaEventDestroy(stop);
    if (start) cudaEventDestroy(start);
    if (matmulDesc_fp32) cublasLtMatmulDescDestroy(matmulDesc_fp32);
    if (matC_fp32) cublasLtMatrixLayoutDestroy(matC_fp32);
    if (matB_fp32) cublasLtMatrixLayoutDestroy(matB_fp32);
    if (matA_fp32) cublasLtMatrixLayoutDestroy(matA_fp32);
    if (handle) cublasLtDestroy(handle);
    if (d_A) cudaFree(d_A);
    if (d_B) cudaFree(d_B);
    if (d_C) cudaFree(d_C);
    if (nvtx_pushed) nvtxRangePop();

    return exit_code;
}