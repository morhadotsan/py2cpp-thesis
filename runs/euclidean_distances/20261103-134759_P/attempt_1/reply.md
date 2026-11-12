```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

static void fail(const std::string& msg) {
    std::cerr << msg << std::endl;
    std::exit(1);
}

static void check_input(const npy::Array<double>& A, const char* name) {
    if (A.ndim() != 2) fail(std::string("Expected 2D array for ") + name);
    if (A.shape[0] < 1) fail(std::string("Found array with 0 sample(s) for ") + name);
    if (A.shape[1] < 1) fail(std::string("Found array with 0 feature(s) for ") + name);
    for (double v : A.data)
        if (!std::isfinite(v)) fail(std::string("Input ") + name + " contains NaN or infinity.");
}

int main(int argc, char** argv) {
    if (argc != 3) fail("Usage: ./prog <in_dir> <out_dir>");
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X, Y;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
        Y = npy::load<double>(in_dir + "/in_Y.npy");
    } catch (const std::exception& e) {
        fail(std::string("load error: ") + e.what());
    }
    check_input(X, "X");
    check_input(Y, "Y");
    if (X.shape[1] != Y.shape[1]) fail("Incompatible dimension for X and Y matrices");

    size_t n = X.shape[0], m = Y.shape[0], d = X.shape[1];
    std::vector<double> XX(n), YY(m);
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[i * d + k];
        XX[i] = s;
    }
    for (size_t j = 0; j < m; j++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) s += Y.data[j * d + k] * Y.data[j * d + k];
        YY[j] = s;
    }
    npy::Array<double> out;
    out.shape = {n, m};
    out.data.assign(n * m, 0.0);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < m; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * Y.data[j * d + k];
            double v = -2.0 * s;
            v += XX[i];
            v += YY[j];
            if (!(v >= 0.0)) { if (std::isnan(v)) {} else v = 0.0; }
            out.data[i * m + j] = std::sqrt(v);
        }
    }
    try {
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        fail(std::string("save error: ") + e.what());
    }
    return 0;
}
```