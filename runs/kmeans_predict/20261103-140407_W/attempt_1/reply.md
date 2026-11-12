```cpp
#include "npy.hpp"
#include <cstdint>
#include <cstdio>
#include <cmath>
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
        if (X.ndim() != 2) throw std::runtime_error("Expected 2D array");

        std::size_t n = X.shape[0], d = X.shape[1];
        std::size_t k = C.shape[0], cd = C.shape[1];

        if (n < 1) throw std::runtime_error("Found array with 0 sample(s)");
        if (d < 1) throw std::runtime_error("Found array with 0 feature(s)");
        if (d != cd) throw std::runtime_error("X has wrong number of features");
        if (k < 1) throw std::runtime_error("no centers");
        for (double v : X.data)
            if (!std::isfinite(v)) throw std::runtime_error("Input X contains NaN or infinity");

        // centers squared norms (einsum 'ij,ij->i')
        std::vector<double> cn(k);
        for (std::size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (std::size_t f = 0; f < d; ++f) {
                double c = C.data[j * d + f];
                s += c * c;
            }
            cn[j] = s;
        }

        npy::Array<std::int32_t> out;
        out.shape = {n};
        out.data.assign(n, -1);

        std::vector<double> pd(k);
        for (std::size_t i = 0; i < n; ++i) {
            const double* xi = &X.data[i * d];
            for (std::size_t j = 0; j < k; ++j) {
                const double* cj = &C.data[j * d];
                double dot = 0.0;
                for (std::size_t f = 0; f < d; ++f) dot += xi[f] * cj[f];
                pd[j] = cn[j] + (-2.0) * dot;
            }
            double mn = pd[0];
            int label = 0;
            for (std::size_t j = 1; j < k; ++j) {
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