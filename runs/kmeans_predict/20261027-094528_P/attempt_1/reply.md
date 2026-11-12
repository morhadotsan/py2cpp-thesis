```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <vector>
#include <string>
#include <iostream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    try {
        std::string in_dir = argv[1], out_dir = argv[2];
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        npy::Array<double> C = npy::load<double>(in_dir + "/in_centers.npy");
        if (X.ndim() != 2 || C.ndim() != 2) {
            std::cerr << "expected 2-d arrays\n";
            return 1;
        }
        size_t n = X.shape[0], f = X.shape[1];
        size_t k = C.shape[0];
        if (C.shape[1] != f) {
            std::cerr << "feature mismatch\n";
            return 1;
        }

        std::vector<double> cn(k, 0.0);
        for (size_t j = 0; j < k; ++j) {
            double s = 0.0;
            for (size_t t = 0; t < f; ++t) {
                double v = C.data[j * f + t];
                s += v * v;
            }
            cn[j] = s;
        }

        npy::Array<std::int32_t> out;
        out.shape = {n};
        out.data.assign(n, -1);

        std::vector<double> pd(k);
        for (size_t i = 0; i < n; ++i) {
            for (size_t j = 0; j < k; ++j) {
                double dot = 0.0;
                for (size_t t = 0; t < f; ++t) {
                    dot += X.data[i * f + t] * C.data[j * f + t];
                }
                pd[j] = -2.0 * dot + 1.0 * cn[j];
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

        npy::save(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```