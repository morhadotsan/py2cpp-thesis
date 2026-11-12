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
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        npy::Array<double> Y = npy::load<double>(in_dir + "/in_Y.npy");

        if (X.ndim() != 2 || Y.ndim() != 2) {
            std::cerr << "Expected 2D array\n";
            return 1;
        }
        size_t n = X.shape[0], k = X.shape[1];
        size_t m = Y.shape[0], k2 = Y.shape[1];
        if (n < 1 || m < 1) {
            std::cerr << "Found array with 0 sample(s)\n";
            return 1;
        }
        if (k < 1 || k2 < 1) {
            std::cerr << "Found array with 0 feature(s)\n";
            return 1;
        }
        for (double v : X.data)
            if (!std::isfinite(v)) { std::cerr << "Input X contains NaN or infinity\n"; return 1; }
        for (double v : Y.data)
            if (!std::isfinite(v)) { std::cerr << "Input Y contains NaN or infinity\n"; return 1; }
        if (k != k2) {
            std::cerr << "Incompatible dimension for X and Y matrices: X.shape[1] == " << k
                      << " while Y.shape[1] == " << k2 << "\n";
            return 1;
        }

        std::vector<double> XX(n), YY(m);
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            const double* r = &X.data[i * k];
            for (size_t j = 0; j < k; ++j) s += r[j] * r[j];
            XX[i] = s;
        }
        for (size_t i = 0; i < m; ++i) {
            double s = 0.0;
            const double* r = &Y.data[i * k];
            for (size_t j = 0; j < k; ++j) s += r[j] * r[j];
            YY[i] = s;
        }

        npy::Array<double> D;
        D.shape = {n, m};
        D.data.assign(n * m, 0.0);
        for (size_t i = 0; i < n; ++i) {
            const double* a = &X.data[i * k];
            for (size_t j = 0; j < m; ++j) {
                const double* b = &Y.data[j * k];
                double dot = 0.0;
                for (size_t t = 0; t < k; ++t) dot += a[t] * b[t];
                double d = -2.0 * dot;
                d += XX[i];
                d += YY[j];
                if (!(d >= 0.0)) d = (d != d) ? d : 0.0; // maximum with 0, NaN propagates
                D.data[i * m + j] = std::sqrt(d);
            }
        }
        npy::save<double>(out_dir + "/out_0.npy", D);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```