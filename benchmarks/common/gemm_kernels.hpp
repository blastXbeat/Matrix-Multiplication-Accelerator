#pragma once
#include <vector>
#include <cstddef>
using namespace std;

// Naive GEMM kernel for contiguous matrices
void gemm_contiguos(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C, 
    size_t M, 
    size_t N, 
    size_t K
) ;

// Blocked
void gemm_blocked(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M, size_t N, size_t K, size_t BLOCK_SIZE
);

// Optimised: Loop Reordering
void gemm_loop_reord(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M, size_t N, size_t K
);

// OpenMP
void gemm_omp(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K,
    size_t BLOCK_SIZE
);

// SIMD :
// AVX2
void gemm_avx2(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K    
);

// AVX512
void gemm_avx512(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K    
);

void gemm_openblas(
    const vector<double>& A,
    const vector<double>& B,
    vector<double>& C,
    size_t M,
    size_t N,
    size_t K    
);


