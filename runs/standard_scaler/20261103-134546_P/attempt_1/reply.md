```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>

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

// column sums of an n x m row-major matrix, emulating numpy add.reduce(axis=0)
static std::vector<double> colsum(const std::vector<double>& d, size_t n, size_t m) {
    std::vector<double> s(m, 0.0);
    if (m == 1) {
        double acc = 0.0;
        const long BUF = 8192;
        long N = (long)n;
        for (long st = 0; st < N; st += BUF) {
            long len = std::min(BUF, N - st);
            acc += pairwise_sum(d.data() + st, len, 1);
        }
        s[0] = acc;
    } else {
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) s[j] += d[i * m + j];
    }
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: prog in_dir out_dir\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
    } catch (const std::exception& e) {
        std::cerr << "load error: " << e.what() << "\n"; return 1;
    }
    if (X.ndim() != 2) { std::cerr << "Expected 2D array\n"; return 1; }
    size_t n = X.shape[0], m = X.shape[1];
    if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
    if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }
    for (double v : X.data) {
        if (std::isinf(v)) { std::cerr << "Input contains infinity\n"; return 1; }
    }
    const std::vector<double>& x = X.data;
    // nan handling: nansum == sum with NaN replaced by 0
    std::vector<double> xz(x.size());
    std::vector<double> nanmask(x.size());
    for (size_t k = 0; k < x.size(); k++) {
        bool isn = std::isnan(x[k]);
        xz[k] = isn ? 0.0 : x[k];
        nanmask[k] = isn ? 1.0 : 0.0;
    }
    std::vector<double> new_sum = colsum(xz, n, m);
    std::vector<double> nancnt = colsum(nanmask, n, m);
    std::vector<double> new_count(m), mean(m), T(m);
    for (size_t j = 0; j < m; j++) {
        new_count[j] = (double)n - nancnt[j];
        double upd = 0.0 + new_count[j];
        mean[j] = (0.0 + new_sum[j]) / upd;
        T[j] = new_sum[j] / new_count[j];
    }
    std::vector<double> temp(x.size()), temp2(x.size());
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double t = x[i * m + j] - T[j];
            if (std::isnan(t)) { temp[i * m + j] = 0.0; temp2[i * m + j] = 0.0; }
            else { temp[i * m + j] = t; temp2[i * m + j] = t * t; }
        }
    std::vector<double> correction = colsum(temp, n, m);
    std::vector<double> nuv = colsum(temp2, n, m);
    std::vector<double> var(m), scale(m);
    const double eps = 2.220446049250313e-16;
    for (size_t j = 0; j < m; j++) {
        nuv[j] -= correction[j] * correction[j] / new_count[j];
        double upd = 0.0 + new_count[j];
        var[j] = nuv[j] / upd;
        double ns = upd;
        double a = ns * mean[j] * eps;
        double upper = ns * eps * var[j] + a * a;
        bool constant = var[j] <= upper;
        scale[j] = std::sqrt(var[j]);
        if (constant) scale[j] = 1.0;
    }
    npy::Array<double> out;
    out.shape = {n, m};
    out.data.resize(n * m);
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double v = x[i * m + j] - mean[j];
            v /= scale[j];
            out.data[i * m + j] = v;
        }
    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "save error: " << e.what() << "\n"; return 1;
    }
    return 0;
}
```