```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>
#include <limits>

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

// Sum along axis 0 of an n x m C-contiguous array, mimicking numpy add.reduce.
// If nanmode, NaNs are replaced by 0 first.
static std::vector<double> colsum(const std::vector<double>& v, size_t n, size_t m, bool nanmode) {
    std::vector<double> src = v;
    if (nanmode) {
        for (auto& x : src) if (std::isnan(x)) x = 0.0;
    }
    std::vector<double> out(m, 0.0);
    if (m == 1) {
        out[0] = 0.0 + pairwise_sum(src.data(), (long)n, 1);
    } else {
        for (size_t i = 0; i < n; i++)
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
    for (double x : X.data) {
        if (std::isinf(x)) { std::cerr << "Input contains infinity\n"; return 1; }
        if (std::isnan(x)) anynan = true;
    }
    const std::vector<double>& data = X.data;

    std::vector<double> nanmask(n * m);
    for (size_t k = 0; k < n * m; k++) nanmask[k] = std::isnan(data[k]) ? 1.0 : 0.0;

    std::vector<double> new_sum = colsum(data, n, m, anynan);
    std::vector<double> nancnt = colsum(nanmask, n, m, anynan);
    std::vector<double> new_count(m), upd_count(m), mean(m), T(m);
    for (size_t j = 0; j < m; j++) {
        new_count[j] = (double)n - nancnt[j];
        upd_count[j] = 0.0 + new_count[j];
        mean[j] = (0.0 + new_sum[j]) / upd_count[j];
        T[j] = new_sum[j] / new_count[j];
    }
    std::vector<double> temp(n * m);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) temp[i * m + j] = data[i * m + j] - T[j];
    std::vector<double> correction = colsum(temp, n, m, anynan);
    for (auto& t : temp) t = t * t;
    std::vector<double> nuv = colsum(temp, n, m, anynan);
    std::vector<double> var(m);
    for (size_t j = 0; j < m; j++) {
        nuv[j] -= correction[j] * correction[j] / new_count[j];
        // last_sample_count == 0 => updated_unnormalized = nuv
        var[j] = nuv[j] / upd_count[j];
    }
    // n_samples_seen_ (scalar or per-feature, same values)
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> scale(m);
    for (size_t j = 0; j < m; j++) {
        double ns = upd_count[j];
        double a = ns * mean[j] * eps;
        double upper = ns * eps * var[j] + a * a;
        bool constant = var[j] <= upper;
        scale[j] = std::sqrt(var[j]);
        if (constant) scale[j] = 1.0;
    }
    npy::Array<double> out;
    out.shape = X.shape;
    out.data.resize(n * m);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double v = data[i * m + j] - mean[j];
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