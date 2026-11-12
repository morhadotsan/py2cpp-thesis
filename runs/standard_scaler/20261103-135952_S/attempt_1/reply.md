```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// NumPy's pairwise summation (DOUBLE_pairwise_sum)
static double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.;
        for (std::size_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        std::size_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

// column sums matching np.sum(axis=0) / np.nansum(axis=0) on a C-contiguous (n,m) array
static std::vector<double> colsum(const std::vector<double>& A, std::size_t n, std::size_t m, bool nanmode) {
    std::vector<double> out(m, 0.0);
    if (m == 1) {
        std::vector<double> tmp(A.begin(), A.end());
        if (nanmode)
            for (auto& v : tmp) if (std::isnan(v)) v = 0.0;
        out[0] = 0.0 + pairwise_sum(tmp.data(), n);
    } else {
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < m; j++) {
                double v = A[i * m + j];
                if (nanmode && std::isnan(v)) v = 0.0;
                out[j] += v;
            }
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) { std::cerr << "Expected 2D array\n"; return 1; }
        std::size_t n = X.shape[0], m = X.shape[1];
        if (n < 1) { std::cerr << "need at least 1 sample\n"; return 1; }
        if (m < 1) { std::cerr << "need at least 1 feature\n"; return 1; }
        bool anynan = false;
        for (double v : X.data) {
            if (std::isinf(v)) { std::cerr << "Input contains infinity\n"; return 1; }
            if (std::isnan(v)) anynan = true;
        }
        std::vector<double> cnt(m, (double)n);
        if (anynan) {
            for (std::size_t i = 0; i < n; i++)
                for (std::size_t j = 0; j < m; j++)
                    if (std::isnan(X.data[i * m + j])) cnt[j] -= 1.0;
        }
        std::vector<double> new_sum = colsum(X.data, n, m, anynan);
        std::vector<double> mean(m), T(m);
        for (std::size_t j = 0; j < m; j++) {
            mean[j] = (0.0 + new_sum[j]) / cnt[j];
            T[j] = new_sum[j] / cnt[j];
        }
        std::vector<double> temp(n * m);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < m; j++)
                temp[i * m + j] = X.data[i * m + j] - T[j];
        std::vector<double> correction = colsum(temp, n, m, anynan);
        for (auto& v : temp) v = v * v;
        std::vector<double> nuv = colsum(temp, n, m, anynan);
        std::vector<double> var(m), scale(m);
        const double eps = std::numeric_limits<double>::epsilon();
        for (std::size_t j = 0; j < m; j++) {
            double u = nuv[j] - correction[j] * correction[j] / cnt[j];
            var[j] = u / cnt[j];
            double ns = cnt[j];
            double t = ns * mean[j] * eps;
            double ub = ns * eps * var[j] + t * t;
            bool constant = var[j] <= ub;
            double s = std::sqrt(var[j]);
            if (constant) s = 1.0;
            scale[j] = s;
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (std::size_t i = 0; i < n; i++)
            for (std::size_t j = 0; j < m; j++)
                out.data[i * m + j] = (X.data[i * m + j] - mean[j]) / scale[j];
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```