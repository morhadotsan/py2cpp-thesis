```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static int fail(const std::string& m) {
    std::cerr << m << std::endl;
    return 1;
}

int main(int argc, char** argv) {
    if (argc < 3) return fail("usage: prog <in_dir> <out_dir>");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> X, C;
    try {
        X = npy::load<double>(in + "/in_X.npy");
        C = npy::load<double>(in + "/in_centers.npy");
    } catch (const std::exception& e) {
        return fail(std::string("load error: ") + e.what());
    }

    // centers must be 2-d (centers.shape[1] used)
    if (C.ndim() != 2) return fail("centers must be 2-d");
    std::size_t k = C.shape[0], f = C.shape[1];
    if (k == 0) return fail("n_clusters must be >= 1");

    // check_array on X
    if (X.ndim() == 0) return fail("Expected 2D array, got scalar array instead");
    if (X.ndim() == 1) return fail("Expected 2D array, got 1D array instead");
    if (X.ndim() >= 3) return fail("Found array with dim >= 3, while dim <= 2 is required by KMeans.");
    for (double v : X.data) {
        if (std::isnan(v)) return fail("Input X contains NaN.");
        if (std::isinf(v)) return fail("Input X contains infinity or a value too large for dtype('float64').");
    }
    std::size_t n = X.shape[0], d = X.shape[1];
    if (n < 1) return fail("Found array with 0 sample(s) while a minimum of 1 is required by KMeans.");
    if (d < 1) return fail("Found array with 0 feature(s) while a minimum of 1 is required by KMeans.");
    if (d != f) return fail("X has wrong number of features for KMeans.");

    // centers squared norms
    std::vector<double> cn(k);
    for (std::size_t j = 0; j < k; ++j) {
        double s = 0.0;
        for (std::size_t t = 0; t < f; ++t) {
            double c = C.data[j * f + t];
            s += c * c;
        }
        cn[j] = s;
    }

    npy::Array<std::int32_t> L;
    L.shape = {n};
    L.data.assign(n, 0);
    std::vector<double> pd(k);
    for (std::size_t i = 0; i < n; ++i) {
        const double* xi = &X.data[i * d];
        for (std::size_t j = 0; j < k; ++j) {
            const double* cj = &C.data[j * f];
            double dot = 0.0;
            for (std::size_t t = 0; t < d; ++t) dot += xi[t] * cj[t];
            pd[j] = (-2.0 * dot) + cn[j];
        }
        double mn = pd[0];
        int label = 0;
        for (std::size_t j = 1; j < k; ++j) {
            if (pd[j] < mn) {
                mn = pd[j];
                label = (int)j;
            }
        }
        L.data[i] = label;
    }

    try {
        npy::save<std::int32_t>(out + "/out_0.npy", L);
    } catch (const std::exception& e) {
        return fail(std::string("save error: ") + e.what());
    }
    return 0;
}
```