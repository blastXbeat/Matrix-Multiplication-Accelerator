# CPU Matrix Multiplication

This directory contains the CPU implementations of matrix multiplication for the **Matrix Multiplication Accelerator** project.

The purpose of this section is to study how different optimization techniques affect the performance of General Matrix Multiplication (GEMM) on a CPU. Each implementation performs the same fundamental operation while introducing a different optimization technique.

## Matrix Multiplication

The implementations compute:

```text
C = A × B
```

where:

```text
A → M × K
B → K × N
C → M × N
```

The dimensions must satisfy:

```text
(M × K) × (K × N) = (M × N)
```

Each output element is computed as:

```text
C[i][j] = Σ A[i][k] × B[k][j]
```

---

# Implementations

## 1. Naive GEMM

**Directory:** `naive/`

The naive implementation provides the baseline matrix multiplication algorithm using straightforward nested loops.

This implementation is primarily used to:

* Verify correctness
* Understand the basic GEMM algorithm
* Establish a baseline for performance comparisons

It does not use explicit parallelism, SIMD instructions, cache blocking, or optimized external libraries.

---

## 2. Optimized GEMM

**Directory:** `optimized/`

This implementation improves the basic matrix multiplication approach through better loop organization and memory access patterns.

The goal is to demonstrate how performance can improve through algorithmic changes before introducing more advanced techniques such as multithreading or SIMD.

Focus areas include:

* Loop ordering
* Memory locality
* Reduced unnecessary memory accesses

---

## 3. Blocked GEMM

**Directory:** `blocked/`

The blocked implementation uses **cache blocking**, also known as tiling.

Instead of processing the complete matrices continuously, the matrices are divided into smaller blocks. Processing smaller blocks can improve cache reuse and reduce memory traffic.

Main focus:

* Cache locality
* Data reuse
* Performance improvements for larger matrices

---

## 4. OpenMP GEMM

**Directory:** `openmp/`

This implementation uses **OpenMP** to parallelize matrix multiplication across multiple CPU cores.

The matrix multiplication workload can be divided between multiple threads, allowing different parts of the computation to execute concurrently.

Main focus:

* Multi-core execution
* Thread-level parallelism
* CPU scalability

---

## 5. SIMD GEMM

**Directory:** `simd/`

The SIMD implementations use CPU vector instructions to process multiple data elements with a single instruction.

### AVX2

**Directory:** `simd/avx2/`

The AVX2 implementation uses 256-bit SIMD registers.

The implementation explores different loop structures, including:

* `i-k-j` loop ordering
* Accumulation-based approaches

This allows comparison of different strategies for combining vectorization with matrix multiplication loop structures.

Main focus:

* SIMD vectorization
* AVX2 intrinsics
* Vector-level parallelism
* Memory access patterns

### AVX-512

**Directory:** `simd/avx512/`

The AVX-512 implementation uses wider SIMD registers than AVX2, allowing more data elements to be processed per instruction when supported by the processor.

Main focus:

* 512-bit SIMD operations
* AVX-512 intrinsics
* Wider vector-level parallelism

> AVX-512 implementations require compatible CPU hardware.

---

## 6. BLAS / OpenBLAS GEMM

**Directory:** `blas/`

This implementation uses **OpenBLAS**, an optimized implementation of the BLAS standard.

The implementation uses:

```cpp
cblas_dgemm()
```

The general GEMM operation is:

```text
C = αAB + βC
```

For this implementation:

```text
α = 1.0
β = 0.0
```

Therefore:

```text
C = AB
```

The implementation uses:

* `CblasRowMajor`
* `CblasNoTrans`
* Double-precision matrix elements
* `std::vector<double>` for matrix storage

The OpenBLAS implementation provides a comparison point against the manually implemented CPU approaches.

Optimized BLAS libraries can internally use techniques such as:

* Cache blocking
* Matrix packing
* SIMD instructions
* CPU-specific microkernels
* Assembly-level optimizations
* Multithreading

### Compilation

For correctness testing:

```bash
g++ -std=c++17 -Wall -Wextra -O0 gemm_openblas.cpp test_gemm.cpp -lopenblas -o test_gemm
```

For performance benchmarking:

```bash
g++ -std=c++17 -Wall -Wextra -O3 gemm_openblas.cpp test_gemm.cpp -lopenblas -o test_gemm
```

Run with:

```bash
./test_gemm
```

---

# Directory Structure

```text
cpu/
├── README.md
│
├── naive/
│   └── ...
│
├── optimized/
│   └── ...
│
├── blocked/
│   └── ...
│
├── openmp/
│   └── ...
│
├── simd/
│   ├── avx2/
│   │   └── ...
│   │
│   └── avx512/
│       └── ...
│
└── blas/
    ├── gemm_openblas.cpp
    ├── test_gemm.cpp
    └── README.md
```

---

# Optimization Progression

The CPU implementations follow a progression from a simple baseline toward increasingly optimized approaches:

```text
Naive GEMM
    │
    ▼
Loop Optimization
    │
    ▼
Cache Blocking
    │
    ▼
OpenMP Parallelism
    │
    ▼
SIMD Vectorization
    │
    ├── AVX2
    └── AVX-512
    │
    ▼
OpenBLAS
```

Each implementation performs matrix multiplication while focusing on a different aspect of CPU performance.

---

# Testing

Every implementation should first be tested for correctness.

Testing should include:

* Small matrices
* Square matrices
* Rectangular matrices
* Different matrix sizes
* Edge cases where applicable

For correctness testing, compiler optimization can be disabled:

```bash
-O0
```

This makes debugging easier and ensures that the focus is on verifying functionality.

For performance testing:

```bash
-O3
```

can be used to enable aggressive compiler optimizations.

Recommended compiler warnings:

```bash
-Wall -Wextra
```

---

# Comparison

| Implementation | Main Focus                               |
| -------------- | ---------------------------------------- |
| Naive          | Basic matrix multiplication              |
| Optimized      | Improved loop ordering and memory access |
| Blocked        | Cache blocking and data reuse            |
| OpenMP         | Multi-threaded CPU execution             |
| AVX2           | 256-bit SIMD vectorization               |
| AVX-512        | 512-bit SIMD vectorization               |
| OpenBLAS       | Highly optimized BLAS implementation     |

---

# Purpose

The CPU implementations form the CPU side of the overall matrix multiplication study.

They are intended to demonstrate the progression:

```text
Basic Algorithm
      ↓
Better Memory Access
      ↓
Cache Optimization
      ↓
Multi-Core Parallelism
      ↓
SIMD Vectorization
      ↓
Highly Optimized Library Implementation
```

These implementations can later be compared with the GPU and hardware accelerator implementations in the rest of the project.
