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
            std::cerr << "Expected 2D arrays\n";
            return 1;
        }
        size_t nx = X.shape[0], d = X.shape[1];
        size_t ny = Y.shape[0], dy = Y.shape[1];
        if (nx < 1 || ny < 1) {
            std::cerr << "Found array with 0 sample(s)\n";
            return 1;
        }
        if (d < 1 || dy < 1) {
            std::cerr << "Found array with 0 feature(s)\n";
            return 1;
        }
        for (double v : X.data) {
            if (!std::isfinite(v)) {
                std::cerr << "Input X contains NaN or infinity\n";
                return 1;
            }
        }
        for (double v : Y.data) {
            if (!std::isfinite(v)) {
                std::cerr << "Input Y contains NaN or infinity\n";
                return 1;
            }
        }
        if (d != dy) {
            std::cerr << "Incompatible dimension for X and Y matrices\n";
            return 1;
        }

        std::vector<double> XX(nx), YY(ny);
        for (size_t i = 0; i < nx; ++i) {
            double s = 0.0;
            for (size_t k = 0; k < d; ++k) {
                double v = X.data[i * d + k];
                s += v * v;
            }
            XX[i] = s;
        }
        for (size_t j = 0; j < ny; ++j) {
            double s = 0.0;
            for (size_t k = 0; k < d; ++k) {
                double v = Y.data[j * d + k];
                s += v * v;
            }
            YY[j] = s;
        }

        npy::Array<double> out;
        out.shape = {nx, ny};
        out.data.assign(nx * ny, 0.0);
        for (size_t i = 0; i < nx; ++i) {
            for (size_t j = 0; j < ny; ++j) {
                double dot = 0.0;
                for (size_t k = 0; k < d; ++k)
                    dot += X.data[i * d + k] * Y.data[j * d + k];
                double dist = -2.0 * dot;
                dist += XX[i];
                dist += YY[j];
                if (dist < 0.0) dist = 0.0;
                out.data[i * ny + j] = std::sqrt(dist);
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