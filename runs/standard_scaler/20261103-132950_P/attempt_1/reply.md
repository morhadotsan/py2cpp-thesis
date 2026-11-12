```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <vector>
#include <string>

// numpy-style pairwise sum over a strided buffer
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

// sum along axis 0 of a C-contiguous (n x m) matrix, mimicking numpy
static std::vector<double> sum0(const std::vector<double>& x, size_t n, size_t m) {
    std::vector<double> out(m, 0.0);
    if (m == 1) {
        out[0] = 0.0 + pairwise_sum(x.data(), (long)n, 1);
    } else {
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) out[j] = out[j] + x[i * m + j];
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
        bool anynan = false;
        for (double v : X.data) {
            if (std::isinf(v)) { std::cerr << "Input contains infinity\n"; return 1; }
            if (std::isnan(v)) anynan = true;
        }
        // sum op: nansum if any nan -> replace nan with 0 before summing
        auto sumop = [&](const std::vector<double>& a) {
            if (!anynan) return sum0(a, n, m);
            std::vector<double> b(a);
            for (auto& v : b) if (std::isnan(v)) v = 0.0;
            return sum0(b, n, m);
        };
        std::vector<double> new_sum = sumop(X.data);
        std::vector<double> nanf(n * m);
        for (size_t k = 0; k < n * m; k++) nanf[k] = std::isnan(X.data[k]) ? 1.0 : 0.0;
        std::vector<double> nancnt = sumop(nanf);
        std::vector<double> nsc(m), usc(m), mean(m), T(m);
        for (size_t j = 0; j < m; j++) {
            nsc[j] = (double)n - nancnt[j];
            usc[j] = 0.0 + nsc[j];
            mean[j] = (0.0 + new_sum[j]) / usc[j];
            T[j] = new_sum[j] / nsc[j];
        }
        std::vector<double> temp(n * m);
        for (size_t i = 0; i < n; i++)
            for (size_t j = 0; j < m; j++) temp[i * m + j] = X.data[i * m + j] - T[j];
        std::vector<double> correction = sumop(temp);
        for (auto& v : temp) v = v * v;
        std::vector<double> nuv = sumop(temp);
        std::vector<double> var(m), scale(m);
        const double eps = 2.220446049250313e-16;
        for (size_t j = 0; j < m; j++) {
            nuv[j] -= correction[j] * correction[j] / nsc[j];
            var[j] = nuv[j] / usc[j];
        }
        // n_samples_seen_
        double mx = usc[0], mn = usc[0];
        for (size_t j = 0; j < m; j++) { if (usc[j] > mx) mx = usc[j]; if (usc[j] < mn) mn = usc[j]; }
        bool scalar_ns = (mx == mn);
        for (size_t j = 0; j < m; j++) {
            double ns = scalar_ns ? usc[0] : usc[j];
            double t = ns * mean[j] * eps;
            double ub = ns * eps * var[j] + t * t;
            bool constant = var[j] <= ub;
            scale[j] = std::sqrt(var[j]);
            if (constant) scale[j] = 1.0;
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