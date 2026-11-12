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

// column sums of an n x m row-major matrix, emulating numpy add.reduce(axis=0)
static std::vector<double> colsum(const std::vector<double>& A, size_t n, size_t m) {
    std::vector<double> s(m, 0.0);
    if (m == 1) {
        s[0] = pairwise_sum(A.data(), (long)n, 1);
        return s;
    }
    for (size_t j = 0; j < m; j++) s[j] = A[j];
    for (size_t i = 1; i < n; i++)
        for (size_t j = 0; j < m; j++) s[j] += A[i * m + j];
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage: prog in_dir out_dir\n"; return 1; }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
    } catch (std::exception& e) {
        std::cerr << "load error: " << e.what() << "\n"; return 1;
    }
    if (X.ndim() != 2) { std::cerr << "Expected 2D array\n"; return 1; }
    size_t n = X.shape[0], m = X.shape[1];
    if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
    if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }
    bool anynan = false;
    for (double v : X.data) {
        if (std::isinf(v)) { std::cerr << "Input contains infinity\n"; return 1; }
        if (std::isnan(v)) anynan = true;
    }
    const std::vector<double>& A = X.data;
    // new_sum
    std::vector<double> Az(A);
    std::vector<double> nanmask(A.size(), 0.0);
    if (anynan) {
        for (size_t k = 0; k < A.size(); k++)
            if (std::isnan(A[k])) { Az[k] = 0.0; nanmask[k] = 1.0; }
    }
    std::vector<double> new_sum = colsum(Az, n, m);
    std::vector<double> nancnt = colsum(nanmask, n, m);
    std::vector<double> new_count(m), upd_count(m), mean(m), var(m);
    for (size_t j = 0; j < m; j++) {
        new_count[j] = (double)n - nancnt[j];
        upd_count[j] = 0.0 + new_count[j];
        mean[j] = (0.0 + new_sum[j]) / upd_count[j];
    }
    std::vector<double> T(m);
    for (size_t j = 0; j < m; j++) T[j] = new_sum[j] / new_count[j];
    std::vector<double> temp(A.size()), temp2(A.size());
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double t = A[i * m + j] - T[j];
            if (anynan && std::isnan(t)) t = 0.0;
            temp[i * m + j] = t;
            temp2[i * m + j] = t * t;
        }
    std::vector<double> corr = colsum(temp, n, m);
    std::vector<double> nuv = colsum(temp2, n, m);
    for (size_t j = 0; j < m; j++) {
        nuv[j] -= corr[j] * corr[j] / new_count[j];
        var[j] = nuv[j] / upd_count[j];
    }
    const double eps = 2.220446049250313e-16;
    std::vector<double> scale(m);
    for (size_t j = 0; j < m; j++) {
        double ns = upd_count[j];
        double t = ns * mean[j] * eps;
        double ub = ns * eps * var[j] + t * t;
        double s = std::sqrt(var[j]);
        if (var[j] <= ub) s = 1.0;
        scale[j] = s;
    }
    npy::Array<double> out;
    out.shape = X.shape;
    out.data.resize(A.size());
    for (size_t i = 0; i < n; i++)
        for (size_t j = 0; j < m; j++) {
            double v = A[i * m + j] - mean[j];
            v /= scale[j];
            out.data[i * m + j] = v;
        }
    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (std::exception& e) {
        std::cerr << "save error: " << e.what() << "\n"; return 1;
    }
    return 0;
}
```