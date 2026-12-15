#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cmath>
#include <cassert>
#include <chrono>

// Runs fn() a few times and returns the average time of ONE call, in seconds.
template <typename F>
double time_seconds(F&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();     // not timed
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double>(t1 - t0).count() / iters;
}

inline std::vector<double> load_matrix_bin(const std::string& filepath, size_t elements) {
    std::ifstream file(filepath, std::ios::binary);
    if (!file) {
        std::cerr << "Error opening file: " << filepath << std::endl;
        exit(1);
    }
    std::vector<double> data(elements);
    file.read(reinterpret_cast<char*>(data.data()), elements * sizeof(double));
    return data;
}

inline bool verify_accuracy(
    const std::vector<double>& computed,
    const std::vector<double>& reference,
    double tol = 1e-7
) {
    if (computed.size() != reference.size()) return false;
    double max_err = 0.0;
    for (size_t i = 0; i < computed.size(); ++i) {
        double diff = std::abs(computed[i] - reference[i]);
        if (diff > max_err) max_err = diff;
        if (diff > tol) {
            std::cerr << "Mismatch at index " << i 
                      << " | Expected: " << reference[i] 
                      << " | Got: " << computed[i] << std::endl;
            return false;
        }
    }
    std::cout << "[PASS] Max Absolute Error: " << max_err << std::endl;
    return true;
}