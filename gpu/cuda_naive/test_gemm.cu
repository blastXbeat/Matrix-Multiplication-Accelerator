#include "benchmarks/common/io_utils.hpp"
#include <cuda_runtime.h>
#include <nvtx3/nvToolsExt.h>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
using namespace std;


#define BLOCK_SIZE  16

// Kernal declaration
__global__ void gemm(float* A, float* B, float* C, int M, int N, int K) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

int main(int argc, char* argv[]) {
    nvtxRangePush("Matrix Multiplication Testing");
    
    // Default matrix dimensions
    int M = 512;
    int N = 512;
    int K = 512;
    string test_dir = "verification/data/random/square/square_512/";
    int warmup_iters = 2;

    // Allow overriding test directory and dimensions via CLI:
    // ./test_runner <test_dir> <M> <N> <K>
    if (argc >= 6) {
        test_dir = argv[1];
        M = stoul(argv[2]);
        N = stoul(argv[3]);
        K = stoul(argv[4]);
        warmup_iters = max(0, stoi(argv[5]));
    }

    cout << "Testing Naive GEMM with dataset from: " << test_dir << endl;
    cout << "Dimensions: [" << M << "x" << K << "] * [" << K << "x" << N << "]" << endl;

    
    // Calculate matrix sizes in bytes
    size_t elems_A = static_cast<size_t> (M) * K ;
    size_t elems_B = static_cast<size_t> (K) * N ;
    size_t elems_C = static_cast<size_t> (M) * N ;
    
    // 1. Load precomputed inputs and golden reference solution
    vector<double> A = load_matrix_bin(test_dir + "A.bin", elems_A);
    vector<double> B = load_matrix_bin(test_dir + "B.bin", elems_B);
    vector<double> C_ref = load_matrix_bin(test_dir + "C_ref.bin", elems_C);
    
    //Convert inputs to float for the kernels. also prepare output buffer.
    vector<float> h_A(A.begin() , A.end());
    vector<float> h_B(B.begin() , B.end());
    vector<float> h_C(M * N, 0.0f);
    
    size_t size_A = elems_A * sizeof(float);
    size_t size_B= elems_B* sizeof(float);
    size_t size_C= elems_C * sizeof(float);

    // Declare device pointers
    float *d_A = nullptr , *d_B = nullptr , *d_C = nullptr ;

    // Allocate device memory
    nvtxRangePush("Memory Allocation");
    cudaMalloc(&d_A, size_A);
    cudaMalloc(&d_B, size_B);
    cudaMalloc(&d_C, size_C);
    nvtxRangePop();

    // Copy input matrices from host to device
    nvtxRangePush("Memory Copy H2D");
    cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice);
    nvtxRangePop();

    // Define grid and block dimensions for the kernel launch
    dim3 threadsPerBlock(BLOCK_SIZE, BLOCK_SIZE);
    dim3 numBlocks((N + BLOCK_SIZE - 1) / BLOCK_SIZE, (M + BLOCK_SIZE - 1) / BLOCK_SIZE);

    // Warmup runs (excluded from compute timer)
    if (warmup_iters > 0) {
        nvtxRangePush("Warmup");
        for (int w = 0; w < warmup_iters; ++w) {
            gemm<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
        }
        cudaDeviceSynchronize();
        nvtxRangePop();
    }

    // Reset d_C outside the timed window (this kernel overwrites C, but resetting stays clean)
    cudaMemset(d_C, 0, size_C);
    cudaDeviceSynchronize();

    // Create CUDA events for pure kernel compute timing
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    // Perform GEMM and time it
    nvtxRangePush("Kernel Execution");
    cudaEventRecord(start, 0);
    gemm<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    nvtxRangePop();

    float elapsed_ms = 0.0f;
    cudaEventElapsedTime(&elapsed_ms, start, stop);
    double elapsed_sec = static_cast<double>(elapsed_ms) / 1000.0;

    // Destroy CUDA events
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    nvtxRangePush("Memory Copy D2H");
    cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost);
    nvtxRangePop();

    vector<double> C_out(h_C.begin() , h_C.end());

    //Verify accuracy (tolerance set to 1e-7)
    bool passed = verify_accuracy(C_out, C_ref, 1e-4);

    // Clean up
    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    
    nvtxRangePop();

    cout << setprecision(9) << "TIME_SEC: " << elapsed_sec << "\n";
    
    if (passed) {
        cout << "Naive GEMM test passed!" << endl;
        return 0;
    } else {
        cerr << "Naive GEMM test FAILED accuracy check!" << endl;
        return 1;
    }
}