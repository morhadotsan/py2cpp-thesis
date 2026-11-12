```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// NumPy-style pairwise summation (as used for contiguous float64 sums)
static double pairwise_sum(const double* a, std::size_t n) {
    if (n < 8) {
        double res = 0.0;
        for (std::size_t i = 0; i < n; ++i) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; ++k) r[k] = a[k];
        std::size_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; ++k) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i) res += a[i];
        return res;
    } else {
        std::size_t n2 = n / 2;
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
        if (x.ndim() != 1) { std::cerr << "x must be 1-d\n"; return 1; }
        if (w.size() != 1) { std::cerr << "window must be scalar\n"; return 1; }
        std::int64_t window = w.data[0];
        std::size_t n = x.size();

        // softmax
        if (n == 0) { std::cerr << "zero-size array to reduction operation maximum\n"; return 1; }
        double m = x.data[0];
        bool hasnan = std::isnan(m);
        for (std::size_t i = 1; i < n; ++i) {
            double v = x.data[i];
            if (std::isnan(v)) hasnan = true;
            else if (v > m) m = v;
        }
        if (hasnan) m = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> e(n);
        for (std::size_t i = 0; i < n; ++i) e[i] = std::exp(x.data[i] - m);
        double s = pairwise_sum(e.data(), n);
        npy::Array<double> out0;
        out0.shape = {n};
        out0.data.resize(n);
        for (std::size_t i = 0; i < n; ++i) out0.data[i] = e[i] / s;

        // moving average
        if (window < 0) { std::cerr << "negative dimensions are not allowed\n"; return 1; }
        if (window == 0) { std::cerr << "v cannot be empty\n"; return 1; }
        if (window > (std::int64_t)100000000) { std::cerr << "window too large\n"; return 1; }
        std::size_t W = (std::size_t)window;
        double k = 1.0 / (double)window;
        npy::Array<double> out1;
        if (W <= n) {
            std::size_t L = n - W + 1;
            out1.shape = {L};
            out1.data.resize(L);
            for (std::size_t i = 0; i < L; ++i) {
                double acc = 0.0;
                for (std::size_t j = 0; j < W; ++j) acc += x.data[i + j] * k;
                out1.data[i] = acc;
            }
        } else {
            std::size_t L = W - n + 1;
            double acc = 0.0;
            for (std::size_t j = 0; j < n; ++j) acc += k * x.data[n - 1 - j];
            out1.shape = {L};
            out1.data.assign(L, acc);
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