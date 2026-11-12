```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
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
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> dmin(m, nan), dmax(m, nan);
        for (size_t j = 0; j < m; ++j) {
            bool found = false;
            double mn = 0, mx = 0;
            for (size_t i = 0; i < n; ++i) {
                double v = X.data[i * m + j];
                if (std::isnan(v)) continue;
                if (!found) {
                    mn = mx = v;
                    found = true;
                } else {
                    if (v < mn) mn = v;
                    if (v > mx) mx = v;
                }
            }
            if (found) {
                dmin[j] = mn;
                dmax[j] = mx;
            }
        }
        const double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> scale(m), mins(m);
        for (size_t j = 0; j < m; ++j) {
            double range = dmax[j] - dmin[j];
            if (range < 10.0 * eps) range = 1.0;
            scale[j] = (1.0 - 0.0) / range;
            mins[j] = 0.0 - dmin[j] * scale[j];
        }
        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                v *= scale[j];
                v += mins[j];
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