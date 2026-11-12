```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include <string>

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
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    try {
        std::string in = argv[1], out = argv[2];
        npy::Array<double> x = npy::load<double>(in + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in + "/in_window.npy");
        std::int64_t window = wa.data.at(0);
        std::size_t n = x.size();

        // softmax
        double mx = x.data[0];
        bool hasnan = std::isnan(mx);
        for (std::size_t i = 1; i < n; ++i) {
            double v = x.data[i];
            if (std::isnan(v)) hasnan = true;
            if (v > mx) mx = v;
        }
        if (hasnan) mx = NAN;
        std::vector<double> e(n);
        for (std::size_t i = 0; i < n; ++i) e[i] = std::exp(x.data[i] - mx);
        double s = pairwise_sum(e.data(), n);
        npy::Array<double> o0;
        o0.shape = {n};
        o0.data.resize(n);
        for (std::size_t i = 0; i < n; ++i) o0.data[i] = e[i] / s;

        // moving average
        std::size_t w = (std::size_t)window;
        double kv = 1.0 / (double)window;
        std::size_t m = n - w + 1;
        npy::Array<double> o1;
        o1.shape = {m};
        o1.data.resize(m);
        for (std::size_t i = 0; i < m; ++i) {
            double acc = 0.0;
            for (std::size_t j = 0; j < w; ++j) acc += x.data[i + j] * kv;
            o1.data[i] = acc;
        }

        npy::save(out + "/out_0.npy", o0);
        npy::save(out + "/out_1.npy", o1);
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
    return 0;
}
```