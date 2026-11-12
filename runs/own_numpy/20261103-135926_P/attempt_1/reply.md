```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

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
        npy::Array<std::int64_t> w = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (x.ndim() != 1) throw std::runtime_error("x must be 1-d");
        if (w.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = w.data[0];
        std::int64_t n = (std::int64_t)x.size();
        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum");
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");

        // softmax
        double mx = x.data[0];
        bool hasnan = std::isnan(mx);
        for (std::int64_t i = 1; i < n; i++) {
            double v = x.data[i];
            if (std::isnan(v)) hasnan = true;
            else if (v > mx) mx = v;
        }
        if (hasnan) mx = NAN;
        std::vector<double> e(n);
        for (std::int64_t i = 0; i < n; i++) e[i] = std::exp(x.data[i] - mx);
        double s = pairwise_sum(e.data(), n);
        npy::Array<double> o0;
        o0.shape = {(std::size_t)n};
        o0.data.resize(n);
        for (std::int64_t i = 0; i < n; i++) o0.data[i] = e[i] / s;

        // moving average
        double kv = 1.0 / (double)window;
        std::vector<double> kernel(window, kv);
        std::vector<double> a, v;
        if (window > n) {
            a = kernel;
            v.assign(x.data.rbegin(), x.data.rend());
            // v[::-1] of x reversed -> x
            std::vector<double> vr(v.rbegin(), v.rend());
            v = vr;
            // correlate(a, v[::-1]) where v = x  => second arg is x reversed
            std::vector<double> xr(x.data.rbegin(), x.data.rend());
            v = xr;
        } else {
            a = x.data;
            v.assign(kernel.rbegin(), kernel.rend());
        }
        std::int64_t n1 = (std::int64_t)a.size(), n2 = (std::int64_t)v.size();
        std::int64_t len = n1 - n2 + 1;
        npy::Array<double> o1;
        o1.shape = {(std::size_t)len};
        o1.data.resize(len);
        for (std::int64_t i = 0; i < len; i++) {
            double acc = 0.0;
            for (std::int64_t j = 0; j < n2; j++) acc += a[i + j] * v[j];
            o1.data[i] = acc;
        }

        npy::save(out_dir + "/out_0.npy", o0);
        npy::save(out_dir + "/out_1.npy", o1);
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
```