```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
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
        npy::Array<double> C = npy::load<double>(in_dir + "/in_centers.npy");

        if (C.ndim() != 2) throw std::runtime_error("centers must be 2-d");
        if (X.ndim() == 0) throw std::runtime_error("Expected 2D array, got scalar array instead");
        if (X.ndim() == 1) throw std::runtime_error("Expected 2D array, got 1D array instead");
        if (X.ndim() >= 3) throw std::runtime_error("Found array with dim >= 3");

        size_t n_samples = X.shape[0];
        size_t n_features = X.shape[1];
        size_t n_clusters = C.shape[0];
        size_t c_features = C.shape[1];

        if (n_clusters < 1) throw std::runtime_error("n_clusters must be >= 1");

        // finiteness check of X
        for (size_t i = 0; i < X.data.size(); ++i) {
            double v = X.data[i];
            if (std::isnan(v)) throw std::runtime_error("Input X contains NaN.");
            if (std::isinf(v)) throw std::runtime_error("Input X contains infinity or a value too large for dtype('float64').");
        }
        if (n_samples < 1) throw std::runtime_error("Found array with 0 sample(s) while a minimum of 1 is required by KMeans.");
        if (n_features < 1) throw std::runtime_error("Found array with 0 feature(s) while a minimum of 1 is required by KMeans.");
        if (n_features != c_features) throw std::runtime_error("X has wrong number of features");

        // centers squared norms
        std::vector<double> cn(n_clusters, 0.0);
        for (size_t j = 0; j < n_clusters; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < n_features; ++k) {
                double v = C.data[j * n_features + k];
                s += v * v;
            }
            cn[j] = s;
        }

        npy::Array<std::int32_t> out;
        out.shape = {n_samples};
        out.data.assign(n_samples, -1);

        std::vector<double> pd(n_clusters);
        for (size_t i = 0; i < n_samples; ++i) {
            const double* x = &X.data[i * n_features];
            for (size_t j = 0; j < n_clusters; ++j) {
                const double* c = &C.data[j * n_features];
                double dot = 0.0;
                for (size_t k = 0; k < n_features; ++k) dot += x[k] * c[k];
                pd[j] = -2.0 * dot + 1.0 * cn[j];
            }
            double mn = pd[0];
            int label = 0;
            for (size_t j = 1; j < n_clusters; ++j) {
                if (pd[j] < mn) {
                    mn = pd[j];
                    label = (int)j;
                }
            }
            out.data[i] = label;
        }

        npy::save<std::int32_t>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```