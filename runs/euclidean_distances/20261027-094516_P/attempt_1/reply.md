```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    try {
        std::string in = argv[1], out = argv[2];
        auto X = npy::load<double>(in + "/in_X.npy");
        auto Y = npy::load<double>(in + "/in_Y.npy");
        if (X.ndim() != 2 || Y.ndim() != 2 || X.shape[1] != Y.shape[1]) {
            std::cerr << "bad shapes\n";
            return 1;
        }
        size_t n = X.shape[0], m = Y.shape[0], k = X.shape[1];

        std::vector<double> XX(n, 0.0), YY(m, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < k; ++j) {
                double v = X.data[i * k + j];
                s += v * v;
            }
            XX[i] = s;
        }
        for (size_t i = 0; i < m; ++i) {
            double s = 0.0;
            for (size_t j = 0; j < k; ++j) {
                double v = Y.data[i * k + j];
                s += v * v;
            }
            YY[i] = s;
        }

        npy::Array<double> D;
        D.shape = {n, m};
        D.data.assign(n * m, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double s = 0.0;
                for (size_t t = 0; t < k; ++t)
                    s += X.data[i * k + t] * Y.data[j * k + t];
                double d = -2.0 * s;
                d += XX[i];
                d += YY[j];
                if (d < 0.0) d = 0.0;
                D.data[i * m + j] = std::sqrt(d);
            }
        }
        npy::save(out + "/out_0.npy", D);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```