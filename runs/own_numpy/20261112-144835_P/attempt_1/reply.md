```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <iostream>

static double pairwise_sum(const double* a, std::int64_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (wa.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = wa.data[0];
        if (x.ndim() != 1) throw std::runtime_error("x must be 1-d");
        std::int64_t n = (std::int64_t)x.size();

        // softmax
        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum which has no identity");
        double mx = x.data[0];
        for (std::int64_t i = 1; i < n; i++) {
            double v = x.data[i];
            if (std::isnan(mx)) break;
            if (std::isnan(v) || v > mx) mx = v;
        }
        std::vector<double> e(n);
        for (std::int64_t i = 0; i < n; i++) e[i] = std::exp(x.data[i] - mx);
        double s = pairwise_sum(e.data(), n);
        npy::Array<double> out0;
        out0.shape = {(std::size_t)n};
        out0.data.resize(n);
        for (std::int64_t i = 0; i < n; i++) out0.data[i] = e[i] / s;

        // moving average
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");
        double k = 1.0 / (double)window;
        std::vector<double> kernel(window, k);
        std::vector<double> a, v;
        if (window > n) {
            a = kernel;
            v.resize(n);
            for (std::int64_t i = 0; i < n; i++) v[i] = x.data[n - 1 - i];
        } else {
            a = x.data;
            v = kernel; // reversed kernel is identical
        }
        std::int64_t n1 = (std::int64_t)a.size(), n2 = (std::int64_t)v.size();
        std::int64_t len = n1 - n2 + 1;
        npy::Array<double> out1;
        out1.shape = {(std::size_t)len};
        out1.data.resize(len);
        for (std::int64_t i = 0; i < len; i++) {
            double acc = 0.0;
            for (std::int64_t j = 0; j < n2; j++) acc += a[i + j] * v[j];
            out1.data[i] = acc;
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