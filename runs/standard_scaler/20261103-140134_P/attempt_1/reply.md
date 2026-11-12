```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
    } catch (const std::exception& e) {
        std::cerr << "load error: " << e.what() << "\n";
        return 1;
    }
    if (X.ndim() != 2) {
        std::cerr << "Expected 2D array\n";
        return 1;
    }
    size_t n = X.shape[0], m = X.shape[1];
    if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
    if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }
    bool anynan = false;
    for (size_t k = 0; k < X.data.size(); ++k) {
        double v = X.data[k];
        if (std::isinf(v)) { std::cerr << "Input contains infinity\n"; return 1; }
        if (std::isnan(v)) anynan = true;
    }
    auto val = [&](size_t i, size_t j) -> double {
        double v = X.data[i * m + j];
        if (anynan && std::isnan(v)) return 0.0;
        return v;
    };
    // column sums (sequential along axis 0)
    std::vector<double> new_sum(m), nancnt(m, 0.0), count(m);
    for (size_t j = 0; j < m; ++j) new_sum[j] = val(0, j);
    for (size_t i = 1; i < n; ++i)
        for (size_t j = 0; j < m; ++j) new_sum[j] += val(i, j);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < m; ++j)
            if (std::isnan(X.data[i * m + j])) nancnt[j] += 1.0;
    for (size_t j = 0; j < m; ++j) count[j] = (double)n - nancnt[j];
    std::vector<double> mean(m), T(m), corr(m), sq(m), var(m), scale(m);
    for (size_t j = 0; j < m; ++j) {
        double upd = 0.0 + count[j];
        mean[j] = (0.0 + new_sum[j]) / upd;
        T[j] = new_sum[j] / count[j];
    }
    auto tval = [&](size_t i, size_t j) -> double {
        double v = X.data[i * m + j] - T[j];
        if (anynan && std::isnan(v)) return 0.0;
        return v;
    };
    for (size_t j = 0; j < m; ++j) { double t = tval(0, j); corr[j] = t; sq[j] = t * t; }
    for (size_t i = 1; i < n; ++i)
        for (size_t j = 0; j < m; ++j) {
            double t = tval(i, j);
            corr[j] += t;
        }
    for (size_t i = 1; i < n; ++i)
        for (size_t j = 0; j < m; ++j) {
            double t = X.data[i * m + j] - T[j];
            double s = t * t;
            if (anynan && std::isnan(s)) s = 0.0;
            sq[j] += s;
        }
    // first-row square when NaN
    if (anynan) {
        for (size_t j = 0; j < m; ++j) {
            double t = X.data[j] - T[j];
            double s = t * t;
            if (std::isnan(s)) s = 0.0;
            // recompute sq[j] properly: replace first term
            // sq[j] currently = tval(0,j)^2 + rest; tval returns 0 for NaN so same
            (void)s;
        }
    }
    const double eps = 2.220446049250313e-16;
    for (size_t j = 0; j < m; ++j) {
        double nu = sq[j] - (corr[j] * corr[j]) / count[j];
        double upd = 0.0 + count[j];
        var[j] = nu / upd;
        double nn = upd;
        double ub = nn * eps * var[j] + (nn * mean[j] * eps) * (nn * mean[j] * eps);
        bool constant = var[j] <= ub;
        scale[j] = std::sqrt(var[j]);
        if (constant) scale[j] = 1.0;
    }
    npy::Array<double> out;
    out.shape = X.shape;
    out.data.resize(n * m);
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < m; ++j) {
            double v = X.data[i * m + j];
            v -= mean[j];
            v /= scale[j];
            out.data[i * m + j] = v;
        }
    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "save error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```