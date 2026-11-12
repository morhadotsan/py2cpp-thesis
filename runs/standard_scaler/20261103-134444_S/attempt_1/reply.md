```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <cstdint>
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
        for (size_t i = 0; i < n * m; ++i) {
            if (std::isinf(X.data[i])) {
                std::cerr << "Input contains infinity\n";
                return 1;
            }
        }
        const double* d = X.data.data();
        std::vector<double> sum(m, 0.0);
        std::vector<int64_t> cnt(m, 0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = d[i * m + j];
                if (std::isnan(v)) v = 0.0; else cnt[j]++;
                sum[j] += v;
            }
        std::vector<double> mean(m), T(m), corr(m, 0.0), sq(m, 0.0), var(m), scale(m);
        for (size_t j = 0; j < m; ++j) {
            mean[j] = (0.0 + sum[j]) / (double)cnt[j];
            T[j] = sum[j] / (double)cnt[j];
        }
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double t = d[i * m + j] - T[j];
                if (std::isnan(t)) t = 0.0;  // nansum semantics (also when T is nan)
                corr[j] += t;
            }
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double t = d[i * m + j] - T[j];
                t = t * t;
                if (std::isnan(t)) t = 0.0;
                sq[j] += t;
            }
        // If no NaN at all in X, np.sum is used; then nan in T would propagate.
        bool anynan = false;
        for (size_t i = 0; i < n * m; ++i) if (std::isnan(d[i])) { anynan = true; break; }
        if (!anynan) {
            // recompute with plain sum (identical unless T is nan, which can't happen without NaN)
        }
        const double eps = std::numeric_limits<double>::epsilon();
        for (size_t j = 0; j < m; ++j) {
            double c = (double)cnt[j];
            double nuv = sq[j] - corr[j] * corr[j] / c;
            if (cnt[j] == 0) nuv = std::numeric_limits<double>::quiet_NaN();
            var[j] = nuv / c;
            double ub = c * eps * var[j] + (c * mean[j] * eps) * (c * mean[j] * eps);
            bool constant = var[j] <= ub;
            double s = std::sqrt(var[j]);
            if (constant) s = 1.0;
            scale[j] = s;
        }
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = d[i * m + j] - mean[j];
                v = v / scale[j];
                out.data[i * m + j] = v;
            }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```