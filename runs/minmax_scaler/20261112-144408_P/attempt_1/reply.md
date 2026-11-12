```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
    } catch (const std::exception& e) {
        std::cerr << "load error: " << e.what() << "\n";
        return 1;
    }

    if (X.ndim() == 0) {
        std::cerr << "Expected 2D array, got scalar array instead\n";
        return 1;
    }
    if (X.ndim() == 1) {
        std::cerr << "Expected 2D array, got 1D array instead\n";
        return 1;
    }
    if (X.ndim() >= 3) {
        std::cerr << "Found array with dim " << X.ndim() << ", while dim <= 2 is required by MinMaxScaler.\n";
        return 1;
    }

    const std::size_t n = X.shape[0], m = X.shape[1];

    // finiteness check (allow-nan): reject infinities
    for (std::size_t i = 0; i < X.data.size(); ++i) {
        if (std::isinf(X.data[i])) {
            std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
            return 1;
        }
    }
    if (n < 1) {
        std::cerr << "Found array with 0 sample(s) while a minimum of 1 is required by MinMaxScaler.\n";
        return 1;
    }
    if (m < 1) {
        std::cerr << "Found array with 0 feature(s) while a minimum of 1 is required by MinMaxScaler.\n";
        return 1;
    }

    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> dmin(m, nan), dmax(m, nan);
    for (std::size_t j = 0; j < m; ++j) {
        double mn = X.data[j], mx = X.data[j];
        for (std::size_t i = 1; i < n; ++i) {
            double v = X.data[i * m + j];
            mn = std::fmin(mn, v);
            mx = std::fmax(mx, v);
        }
        dmin[j] = mn;
        dmax[j] = mx;
    }

    const double eps = std::numeric_limits<double>::epsilon();
    std::vector<double> scale(m), minv(m);
    for (std::size_t j = 0; j < m; ++j) {
        double range = dmax[j] - dmin[j];
        if (range < 10.0 * eps) range = 1.0;
        scale[j] = (1.0 - 0.0) / range;
        volatile double t = dmin[j] * scale[j];
        minv[j] = 0.0 - t;
    }

    npy::Array<double> out;
    out.shape = X.shape;
    out.data.resize(X.data.size());
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < m; ++j) {
            volatile double t = X.data[i * m + j] * scale[j];
            out.data[i * m + j] = t + minv[j];
        }
    }

    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "save error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```