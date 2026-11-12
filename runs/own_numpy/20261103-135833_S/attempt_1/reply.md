```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <limits>

static double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.;
        for (std::size_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        std::size_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::size_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double np_sum(const std::vector<double>& v) {
    if (v.empty()) return 0.0;
    double r = v[0];
    r += pairwise_sum(v.data() + 1, v.size() - 1);
    return r;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog in_dir out_dir\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> w = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (w.size() != 1) throw std::runtime_error("window must be scalar");
        if (x.ndim() > 1) throw std::runtime_error("x must be 1-d");
        std::int64_t window = w.data[0];
        std::size_t n = x.size();

        // softmax
        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum");
        double mx = x.data[0];
        bool hasnan = std::isnan(mx);
        for (std::size_t i = 1; i < n; i++) {
            double v = x.data[i];
            if (std::isnan(v)) hasnan = true;
            else if (v > mx) mx = v;
        }
        if (hasnan) mx = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> e(n);
        for (std::size_t i = 0; i < n; i++) e[i] = std::exp(x.data[i] - mx);
        double s = np_sum(e);
        npy::Array<double> out0;
        out0.shape = x.shape;
        out0.data.resize(n);
        for (std::size_t i = 0; i < n; i++) out0.data[i] = e[i] / s;

        // moving average
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");
        double kv = 1.0 / (double)window;
        std::size_t m = (std::size_t)window;
        std::vector<double> kernel(m, kv);
        // a, v with swap if len(v) > len(a)
        const double* a; std::size_t na;
        const double* v; std::size_t nv;
        if (m > n) { a = kernel.data(); na = m; v = x.data.data(); nv = n; }
        else { a = x.data.data(); na = n; v = kernel.data(); nv = m; }
        // convolve(a, v) = correlate(a, v[::-1]) valid
        std::size_t nout = na - nv + 1;
        std::vector<double> vr(nv);
        for (std::size_t j = 0; j < nv; j++) vr[j] = v[nv - 1 - j];
        npy::Array<double> out1;
        out1.shape = {nout};
        out1.data.resize(nout);
        for (std::size_t k = 0; k < nout; k++) {
            double acc = 0.0;
            for (std::size_t j = 0; j < nv; j++) acc += a[k + j] * vr[j];
            out1.data[k] = acc;
        }

        npy::save<double>(out_dir + "/out_0.npy", out0);
        npy::save<double>(out_dir + "/out_1.npy", out1);
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
```