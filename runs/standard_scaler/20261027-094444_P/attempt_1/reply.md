```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog in_dir out_dir\n";
        return 1;
    }
    try {
        std::string in_dir = argv[1], out_dir = argv[2];
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) {
            std::cerr << "expected 2-d\n";
            return 1;
        }
        size_t n = X.shape[0], m = X.shape[1];
        double nd = (double)n;

        // Column sums, accumulated row by row.
        std::vector<double> new_sum(m, 0.0);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j)
                new_sum[j] += X.data[i * m + j];

        std::vector<double> mean(m), T(m), corr(m, 0.0), nuv(m, 0.0), var(m), scale(m);
        for (size_t j = 0; j < m; ++j) {
            mean[j] = (0.0 + new_sum[j]) / nd;
            T[j] = new_sum[j] / nd;
        }

        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double t = X.data[i * m + j] - T[j];
                corr[j] += t;
                nuv[j] += t * t;
            }

        const double eps = 2.220446049250313e-16;
        for (size_t j = 0; j < m; ++j) {
            nuv[j] -= corr[j] * corr[j] / nd;
            var[j] = nuv[j] / nd;
            double ub = nd * eps * var[j] + std::pow(nd * mean[j] * eps, 2);
            bool constant = var[j] <= ub;
            scale[j] = std::sqrt(var[j]);
            if (constant) scale[j] = 1.0;
        }

        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j] - mean[j];
                v /= scale[j];
                out.data[i * m + j] = v;
            }

        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```