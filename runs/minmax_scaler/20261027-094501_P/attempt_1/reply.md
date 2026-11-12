```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

// Mirrors numpy's fmin/fmax: a NaN operand is ignored unless both are NaN.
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
    try {
        std::string in_dir = argv[1], out_dir = argv[2];
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) {
            std::cerr << "expected 2-d input\n";
            return 1;
        }
        size_t n = X.shape[0], m = X.shape[1];
        std::vector<double> dmin(m), dmax(m), scale(m), mn(m);
        double nan = std::numeric_limits<double>::quiet_NaN();
        for (size_t j = 0; j < m; ++j) {
            if (n == 0) {
                dmin[j] = nan;
                dmax[j] = nan;
                continue;
            }
            double a = X.data[j], b = X.data[j];
            for (size_t i = 1; i < n; ++i) {
                double v = X.data[i * m + j];
                a = fmin_np(a, v);
                b = fmax_np(b, v);
            }
            dmin[j] = a;
            dmax[j] = b;
        }
        const double eps = std::numeric_limits<double>::epsilon();
        for (size_t j = 0; j < m; ++j) {
            double r = dmax[j] - dmin[j];
            if (r < 10 * eps) r = 1.0;
            scale[j] = (1.0 - 0.0) / r;
            mn[j] = 0.0 - dmin[j] * scale[j];
        }
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i)
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                v *= scale[j];
                v += mn[j];
                out.data[i * m + j] = v;
            }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```