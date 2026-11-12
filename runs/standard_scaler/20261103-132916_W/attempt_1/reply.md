```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <vector>
#include <string>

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

// Sum over axis 0 of an (n, m) C-order array, mimicking numpy's reduction order.
static std::vector<double> sum_axis0(const std::vector<double>& X, size_t n, size_t m) {
    std::vector<double> out(m);
    if (m == 1) {
        out[0] = pairwise_sum(X.data(), (long)n, 1);
    } else {
        for (size_t j = 0; j < m; j++) out[j] = X[j];
        for (size_t i = 1; i < n; i++)
            for (size_t j = 0; j < m; j++) out[j] += X[i * m + j];
    }
    return out;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> A;
    try {
        A = npy::load<double>(in_dir + "/in_X.npy");
    } catch (const std::exception& e) {
        std::cerr << "load error: " << e.what() << "\n";
        return 1;
    }
    if (A.ndim() != 2) {
        std::cerr << "Expected 2D array\n";
        return 1;
    }
    size_t n = A.shape[0], m = A.shape[1];
    if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
    if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }
    const std::vector<double>& X = A.data;
    for (double v : X) {
        if (std::isinf(v)) { std::cerr << "Input contains infinity\n"; return 1; }
    }

    // nan-replaced copy and nan mask
    std::vector<double> Xz(n * m), maskf(n * m);
    for (size_t k = 0; k < n * m; k++) {
        bool isn = std::isnan(X[k]);
        Xz[k] = isn ? 0.0 : X[k];
        maskf[k] = isn ? 1.0 : 0.0;
    }
    std::vector<double> new_sum = sum_axis0(Xz, n, m);
    std::vector<double> nan_cnt = sum_axis0(maskf, n, m);
    std::vector<double> new_count(m), upd_count(m), mean(m), var(m);
    for (size_t j = 0; j < m; j++) {
        new_count[j] = (double)n - nan_cnt[j];
        upd_count[j] = 0.0 + new_count[j];
        mean[j] = (0.0 + new_sum[j]) / upd_count[j];
    }
    std::vector<double> T(m);
    for (size_t j = 0; j < m; j++) T[j] = new_sum[j] / new_count[j];
    std::vector<double> temp(n * m), temp2(n * m);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double t = X[i * m + j] - T[j];
            if (std::isnan(t)) { temp[i * m + j] = 0.0; temp2[i * m + j] = 0.0; }
            else { temp[i * m + j] = t; temp2[i * m + j] = t * t; }
        }
    std::vector<double> correction = sum_axis0(temp, n, m);
    std::vector<double> nuv = sum_axis0(temp2, n, m);
    for (size_t j = 0; j < m; j++) {
        nuv[j] -= correction[j] * correction[j] / new_count[j];
        var[j] = nuv[j] / upd_count[j];
    }
    // n_samples_seen_ (per feature or scalar, values identical anyway)
    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> scale(m);
    for (size_t j = 0; j < m; j++) {
        double ns = upd_count[j];
        double a = ns * mean[j] * eps;
        double upper = ns * eps * var[j] + a * a;
        bool constant = var[j] <= upper;
        scale[j] = constant ? 1.0 : std::sqrt(var[j]);
    }
    npy::Array<double> out;
    out.shape = {n, m};
    out.data.resize(n * m);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double v = X[i * m + j] - mean[j];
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