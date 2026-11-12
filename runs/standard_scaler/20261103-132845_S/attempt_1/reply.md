```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) {
            std::cerr << "Expected 2D array\n";
            return 1;
        }
        size_t n = X.shape[0], m = X.shape[1];
        if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
        if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }
        for (size_t i = 0; i < X.data.size(); ++i) {
            if (std::isinf(X.data[i])) {
                std::cerr << "Input contains infinity\n";
                return 1;
            }
        }
        const double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> sum(m, 0.0), corr(m, 0.0), sq(m, 0.0), T(m), mean(m), var(m), scale(m);
        std::vector<long long> cnt(m, 0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                if (!std::isnan(v)) { sum[j] += v; cnt[j]++; }
            }
        for (size_t j = 0; j < m; ++j) T[j] = sum[j] / (double)cnt[j];
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                if (!std::isnan(v)) {
                    double t = v - T[j];
                    corr[j] += t;
                }
            }
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                if (!std::isnan(v)) {
                    double t = v - T[j];
                    sq[j] += t * t;
                }
            }
        for (size_t j = 0; j < m; ++j) {
            double c = (double)cnt[j];
            mean[j] = (0.0 + sum[j]) / c;
            double nuv = sq[j] - (corr[j] * corr[j]) / c;
            var[j] = nuv / c;
            double ub = c * eps * var[j] + std::pow(c * mean[j] * eps, 2);
            bool constant = var[j] <= ub;
            scale[j] = std::sqrt(var[j]);
            if (constant) scale[j] = 1.0;
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j] - mean[j];
                out.data[i * m + j] = v / scale[j];
            }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```