```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static double fmin_np(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return (a <= b) ? a : b;
}
static double fmax_np(double a, double b) {
    if (std::isnan(a)) return b;
    if (std::isnan(b)) return a;
    return (a >= b) ? a : b;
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
        if (n < 1) {
            std::cerr << "Found array with 0 sample(s)\n";
            return 1;
        }
        if (m < 1) {
            std::cerr << "Found array with 0 feature(s)\n";
            return 1;
        }
        for (size_t i = 0; i < X.data.size(); ++i) {
            if (std::isinf(X.data[i])) {
                std::cerr << "Input contains infinity\n";
                return 1;
            }
        }
        std::vector<double> dmin(m), dmax(m), scale(m), mn(m);
        for (size_t j = 0; j < m; ++j) {
            dmin[j] = X.data[j];
            dmax[j] = X.data[j];
        }
        for (size_t i = 1; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                dmin[j] = fmin_np(dmin[j], v);
                dmax[j] = fmax_np(dmax[j], v);
            }
        }
        const double eps = std::numeric_limits<double>::epsilon();
        for (size_t j = 0; j < m; ++j) {
            double r = dmax[j] - dmin[j];
            double rr = r;
            if (r < 10 * eps) rr = 1.0;
            scale[j] = (1.0 - 0.0) / rr;
            mn[j] = 0.0 - dmin[j] * scale[j];
        }
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                v *= scale[j];
                v += mn[j];
                out.data[i * m + j] = v;
            }
        }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```