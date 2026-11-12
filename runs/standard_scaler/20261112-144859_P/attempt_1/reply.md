```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>

// numpy pairwise summation for a strided sequence
static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[(i + k) * stride];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

// sum along axis 0 of a C-contiguous (n x m) array
static std::vector<double> sum_axis0(const std::vector<double>& d, size_t n, size_t m) {
    std::vector<double> out(m, 0.0);
    if (m == 1) {
        out[0] = pairwise_sum(d.data(), (long)n, 1);
        return out;
    }
    for (size_t j = 0; j < m; j++) out[j] = d[j];
    for (size_t i = 1; i < n; i++)
        for (size_t j = 0; j < m; j++) out[j] += d[i * m + j];
    return out;
}

static std::vector<double> sum_op(const std::vector<double>& d, size_t n, size_t m, bool nan) {
    if (!nan) return sum_axis0(d, n, m);
    std::vector<double> c(d);
    for (auto& v : c) if (std::isnan(v)) v = 0.0;
    return sum_axis0(c, n, m);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage: prog in_dir out_dir\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() == 0) { std::cerr << "Expected 2D array, got scalar array instead\n"; return 1; }
        if (X.ndim() == 1) { std::cerr << "Expected 2D array, got 1D array instead\n"; return 1; }
        if (X.ndim() >= 3) { std::cerr << "Found array with dim >2\n"; return 1; }
        size_t n = X.shape[0], m = X.shape[1];
        // finite check (NaN allowed, inf rejected)
        for (size_t i = 0; i < X.data.size(); i++) {
            if (std::isinf(X.data[i])) {
                std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                return 1;
            }
        }
        if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
        if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }

        const std::vector<double>& d = X.data;
        bool anynan = false;
        std::vector<double> mask(d.size());
        for (size_t i = 0; i < d.size(); i++) {
            bool b = std::isnan(d[i]);
            mask[i] = b ? 1.0 : 0.0;
            if (b) anynan = true;
        }
        std::vector<double> new_sum = sum_op(d, n, m, anynan);
        std::vector<double> nanc = sum_op(mask, n, m, anynan);
        std::vector<double> cnt(m), mean(m), T(m);
        for (size_t j = 0; j < m; j++) {
            cnt[j] = (double)n - nanc[j];
            double upd = 0.0 + cnt[j];
            mean[j] = (0.0 + new_sum[j]) / upd;
            T[j] = new_sum[j] / cnt[j];
        }
        std::vector<double> temp(d.size());
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) temp[i * m + j] = d[i * m + j] - T[j];
        std::vector<double> corr = sum_op(temp, n, m, anynan);
        for (auto& v : temp) v = v * v;
        std::vector<double> nuv = sum_op(temp, n, m, anynan);
        std::vector<double> scale(m);
        const double eps = 2.220446049250313e-16;
        for (size_t j = 0; j < m; j++) {
            nuv[j] -= corr[j] * corr[j] / cnt[j];
            double upd = 0.0 + cnt[j];
            double var = nuv[j] / upd;
            double a = upd * eps * var;
            double b = upd * mean[j] * eps;
            double ub = a + b * b;
            double s = std::sqrt(var);
            if (var <= ub) s = 1.0;
            scale[j] = s;
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) {
                double v = d[i * m + j] - mean[j];
                v /= scale[j];
                out.data[i * m + j] = v;
            }
        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```