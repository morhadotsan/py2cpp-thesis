```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

static void check(const npy::Array<double>& A, const char* name) {
    if (A.ndim() == 0) fail(std::string("Expected 2D array, got scalar array instead: ") + name);
    if (A.ndim() == 1) fail(std::string("Expected 2D array, got 1D array instead: ") + name);
    if (A.ndim() >= 3) fail(std::string("Found array with dim >= 3: ") + name);
    for (double v : A.data) {
        if (std::isnan(v)) fail("Input contains NaN.");
        if (std::isinf(v)) fail("Input contains infinity or a value too large for dtype('float64').");
    }
    if (A.shape[0] < 1) fail("Found array with 0 sample(s)");
    if (A.shape[1] < 1) fail("Found array with 0 feature(s)");
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage: prog <in_dir> <out_dir>");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> X, Y;
    try {
        X = npy::load<double>(in + "/in_X.npy");
        Y = npy::load<double>(in + "/in_Y.npy");
    } catch (const std::exception& e) {
        fail(std::string("load error: ") + e.what());
    }
    check(X, "X");
    check(Y, "Y");
    if (X.shape[1] != Y.shape[1]) fail("Incompatible dimension for X and Y matrices");
    size_t n = X.shape[0], m = Y.shape[0], d = X.shape[1];
    std::vector<double> XX(n), YY(m);
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) { double v = X.data[i * d + k]; s += v * v; }
        XX[i] = s;
    }
    for (size_t j = 0; j < m; j++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) { double v = Y.data[j * d + k]; s += v * v; }
        YY[j] = s;
    }
    npy::Array<double> D;
    D.shape = {n, m};
    D.data.assign(n * m, 0.0);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < m; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * Y.data[j * d + k];
            double v = -2.0 * s;
            v += XX[i];
            v += YY[j];
            if (!(v >= 0.0)) v = std::isnan(v) ? v : 0.0;
            D.data[i * m + j] = std::sqrt(v);
        }
    }
    try {
        npy::save<double>(out + "/out_0.npy", D);
    } catch (const std::exception& e) {
        fail(std::string("save error: ") + e.what());
    }
    return 0;
}
```