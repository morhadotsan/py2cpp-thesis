```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

static void check(const npy::Array<double>& a) {
    if (a.ndim() == 0) fail("Expected 2D array, got scalar array instead");
    if (a.ndim() == 1) fail("Expected 2D array, got 1D array instead");
    if (a.ndim() >= 3) fail("Found array with dim >= 3, while dim <= 2 is required by check_pairwise_arrays.");
    bool has_nan = false, has_inf = false;
    for (double v : a.data) {
        if (std::isnan(v)) has_nan = true;
        else if (std::isinf(v)) has_inf = true;
    }
    if (has_nan) fail("Input contains NaN.");
    if (has_inf) fail("Input contains infinity or a value too large for dtype('float64').");
    if (a.shape[0] < 1) fail("Found array with 0 sample(s) while a minimum of 1 is required by check_pairwise_arrays.");
    if (a.shape[1] < 1) fail("Found array with 0 feature(s) while a minimum of 1 is required by check_pairwise_arrays.");
}

int main(int argc, char** argv) {
    if (argc != 3) fail("Usage: prog <in_dir> <out_dir>");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> X, Y;
    try {
        X = npy::load<double>(in + "/in_X.npy");
        Y = npy::load<double>(in + "/in_Y.npy");
    } catch (const std::exception& e) {
        fail(std::string("load error: ") + e.what());
    }
    check(X);
    check(Y);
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
            if (!(v >= 0.0) && !std::isnan(v)) v = 0.0;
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