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
        for (int j = 0; j < 8; j++) r[j] = a[j];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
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
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (wa.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = wa.data[0];
        std::int64_t n = (std::int64_t)x.size();
        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum");

        // softmax
        double m = x.data[0];
        bool hasnan = std::isnan(m);
        for (std::int64_t i = 1; i < n; i++) {
            double v = x.data[i];
            if (std::isnan(v)) hasnan = true;
            else if (v > m) m = v;
        }
        if (hasnan) m = NAN;
        std::vector<double> e(n);
        for (std::int64_t i = 0; i < n; i++) e[i] = std::exp(x.data[i] - m);
        double s = pairwise_sum(e.data(), n);
        npy::Array<double> out0;
        out0.shape = {(std::size_t)n};
        out0.data.resize(n);
        for (std::int64_t i = 0; i < n; i++) out0.data[i] = e[i] / s;

        // moving average
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");
        double c = 1.0 / (double)window;
        std::vector<double> kernel(window, c);
        npy::Array<double> out1;
        if (window <= n) {
            std::int64_t len = n - window + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            for (std::int64_t i = 0; i < len; i++) {
                double acc = 0.0;
                for (std::int64_t k = 0; k < window; k++) acc += x.data[i + k] * kernel[window - 1 - k];
                out1.data[i] = acc;
            }
        } else {
            std::int64_t len = window - n + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            for (std::int64_t i = 0; i < len; i++) {
                double acc = 0.0;
                for (std::int64_t k = 0; k < n; k++) acc += kernel[i + k] * x.data[n - 1 - k];
                out1.data[i] = acc;
            }
        }
        npy::save(out_dir + "/out_0.npy", out0);
        npy::save(out_dir + "/out_1.npy", out1);
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
```