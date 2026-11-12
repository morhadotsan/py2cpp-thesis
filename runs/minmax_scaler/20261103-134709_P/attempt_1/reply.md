```cpp
#include "npy.hpp"
#include <cmath>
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
        for (size_t i = 0; i < X.size(); ++i) {
            if (std::isinf(X.data[i])) {
                std::cerr << "Input X contains infinity\n";
                return 1;
            }
        }

        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> dmin(m, nan), dmax(m, nan);
        for (size_t j = 0; j < m; ++j) {
            double mn = X.data[j], mx = X.data[j];
            for (size_t i = 1; i < n; ++i) {
                double v = X.data[i * m + j];
                // fmin / fmax semantics: NaN is ignored if the other value is not NaN
                if (std::isnan(mn)) mn = v;
                else if (!std::isnan(v) && v < mn) mn = v;
                if (std::isnan(mx)) mx = v;
                else if (!std::isnan(v) && v > mx) mx = v;
            }
            dmin[j] = mn;
            dmax[j] = mx;
        }

        const double eps = std::numeric_limits<double>::epsilon();
        const double fr0 = 0.0, fr1 = 1.0;
        std::vector<double> scale(m), mn_(m);
        for (size_t j = 0; j < m; ++j) {
            double range = dmax[j] - dmin[j];
            if (range < 10 * eps) range = 1.0;
            scale[j] = (fr1 - fr0) / range;
            mn_[j] = fr0 - dmin[j] * scale[j];
        }

        npy::Array<double> out;
        out.shape = {n, m};
        out.data.resize(n * m);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double v = X.data[i * m + j];
                v *= scale[j];
                v += mn_[j];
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