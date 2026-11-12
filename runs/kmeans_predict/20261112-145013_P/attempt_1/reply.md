```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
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
        npy::Array<double> C = npy::load<double>(in_dir + "/in_centers.npy");

        if (C.ndim() != 2) throw std::runtime_error("centers must be 2-d");
        if (X.ndim() == 0) throw std::runtime_error("Expected 2D array, got scalar array instead");
        if (X.ndim() == 1) throw std::runtime_error("Expected 2D array, got 1D array instead");
        if (X.ndim() >= 3) throw std::runtime_error("Found array with dim >= 3");

        size_t n = X.shape[0], d = X.shape[1];
        size_t k = C.shape[0], dc = C.shape[1];

        // finiteness check
        for (size_t i = 0; i < X.size(); ++i) {
            double v = X.data[i];
            if (std::isnan(v)) throw std::runtime_error("Input X contains NaN.");
            if (std::isinf(v)) throw std::runtime_error("Input X contains infinity or a value too large for dtype('float64').");
        }
        if (n < 1) throw std::runtime_error("Found array with 0 sample(s) while a minimum of 1 is required by KMeans.");
        if (d < 1) throw std::runtime_error("Found array with 0 feature(s) while a minimum of 1 is required by KMeans.");
        if (d != dc) throw std::runtime_error("X has wrong number of features for KMeans.");
        if (k < 1) throw std::runtime_error("no centers");

        // squared norms of centers
        std::vector<double> cn(k, 0.0);
        for (size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (size_t f = 0; f < d; ++f) {
                double c = C.data[j * d + f];
                s += c * c;
            }
            cn[j] = s;
        }

        npy::Array<std::int32_t> out;
        out.shape = {n};
        out.data.assign(n, -1);
        std::vector<double> pd(k);
        for (size_t i = 0; i < n; ++i) {
            const double* x = &X.data[i * d];
            for (size_t j = 0; j < k; ++j) {
                const double* c = &C.data[j * d];
                double dot = 0.0;
                for (size_t f = 0; f < d; ++f) dot += x[f] * c[f];
                pd[j] = -2.0 * dot + cn[j];
            }
            double mn = pd[0];
            int label = 0;
            for (size_t j = 1; j < k; ++j) {
                if (pd[j] < mn) {
                    mn = pd[j];
                    label = (int)j;
                }
            }
            out.data[i] = label;
        }
        npy::save<std::int32_t>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```