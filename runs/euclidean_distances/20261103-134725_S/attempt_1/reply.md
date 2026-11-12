```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static bool validate(const npy::Array<double>& a, const char* name) {
    if (a.ndim() != 2) {
        std::cerr << "Expected 2D array for " << name << "\n";
        return false;
    }
    if (a.shape[0] < 1) {
        std::cerr << "Found array with 0 sample(s) in " << name << "\n";
        return false;
    }
    if (a.shape[1] < 1) {
        std::cerr << "Found array with 0 feature(s) in " << name << "\n";
        return false;
    }
    for (double v : a.data) {
        if (!std::isfinite(v)) {
            std::cerr << "Input " << name << " contains NaN or infinity\n";
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        npy::Array<double> Y = npy::load<double>(in_dir + "/in_Y.npy");
        if (!validate(X, "X") || !validate(Y, "Y")) return 1;
        if (X.shape[1] != Y.shape[1]) {
            std::cerr << "Incompatible dimension for X and Y matrices\n";
            return 1;
        }
        size_t n = X.shape[0], m = Y.shape[0], d = X.shape[1];

        std::vector<double> XX(n, 0.0), YY(m, 0.0);
        for (size_t i = 0; i < n; ++i) {
            double s = 0.0;
            for (size_t k = 0; k < d; ++k) {
                double v = X.data[i * d + k];
                s += v * v;
            }
            XX[i] = s;
        }
        for (size_t j = 0; j < m; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < d; ++k) {
                double v = Y.data[j * d + k];
                s += v * v;
            }
            YY[j] = s;
        }

        npy::Array<double> out;
        out.shape = {n, m};
        out.data.assign(n * m, 0.0);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < m; ++j) {
                double dot = 0.0;
                for (size_t k = 0; k < d; ++k)
                    dot += X.data[i * d + k] * Y.data[j * d + k];
                double dist = -2.0 * dot;
                dist += XX[i];
                dist += YY[j];
                if (std::isnan(dist)) {
                    // np.maximum propagates NaN
                } else if (dist < 0.0) {
                    dist = 0.0;
                }
                out.data[i * m + j] = std::sqrt(dist);
            }
        }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```