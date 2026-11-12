```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <cstdint>

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int k = 0; k < 8; k++) r[k] = a[k * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[(i + k) * stride];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

// Sum along axis 0 of an (n, m) C-order array, optionally treating NaN as 0.
static std::vector<double> sum_axis0(const std::vector<double>& d, size_t n, size_t m, bool nanzero) {
    std::vector<double> src = d;
    if (nanzero) {
        for (auto& v : src) if (std::isnan(v)) v = 0.0;
    }
    std::vector<double> out(m, 0.0);
    if (m == 1) {
        out[0] = pairwise_sum(src.data(), (long)n, 1);
    } else {
        for (size_t j = 0; j < m; j++) out[j] = src[j];
        for (size_t i = 1; i < n; i++)
            for (size_t j = 0; j < m; j++) out[j] += src[i * m + j];
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) {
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
        // finiteness check (allow nan)
        for (double v : X.data) {
            if (std::isinf(v)) {
                std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                return 1;
            }
        }
        bool anynan = false;
        std::vector<double> nanmask(n * m, 0.0);
        for (size_t k = 0; k < n * m; k++) if (std::isnan(X.data[k])) { anynan = true; nanmask[k] = 1.0; }

        std::vector<double> new_sum = sum_axis0(X.data, n, m, anynan);
        std::vector<double> nan_cnt = sum_axis0(nanmask, n, m, anynan);
        std::vector<double> cnt(m), mean(m), T(m);
        for (size_t j = 0; j < m; j++) {
            cnt[j] = (double)n - nan_cnt[j];
            double upd_cnt = 0.0 + cnt[j];
            mean[j] = (0.0 + new_sum[j]) / upd_cnt;
            T[j] = new_sum[j] / cnt[j];
        }
        std::vector<double> temp(n * m);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) temp[i * m + j] = X.data[i * m + j] - T[j];
        std::vector<double> correction = sum_axis0(temp, n, m, anynan);
        for (auto& v : temp) v = v * v;
        std::vector<double> nuv = sum_axis0(temp, n, m, anynan);
        std::vector<double> var(m), scale(m);
        const double eps = 2.220446049250313e-16;
        for (size_t j = 0; j < m; j++) {
            nuv[j] -= correction[j] * correction[j] / cnt[j];
            double upd_cnt = 0.0 + cnt[j];
            var[j] = nuv[j] / upd_cnt;
            double ns = upd_cnt;
            double a = ns * eps * var[j];
            double b = ns * mean[j] * eps;
            double ub = a + b * b;
            bool cmask = var[j] <= ub;
            scale[j] = std::sqrt(var[j]);
            if (cmask) scale[j] = 1.0;
        }
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) {
                double v = X.data[i * m + j] - mean[j];
                v /= scale[j];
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