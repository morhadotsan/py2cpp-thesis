```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#include <limits>

static unsigned get_threads() {
    unsigned nt = 0;
    const char* s = std::getenv("OMP_NUM_THREADS");
    if (s && *s) {
        long v = std::strtol(s, nullptr, 10);
        if (v > 0) nt = (unsigned)v;
    }
    if (nt == 0) nt = std::thread::hardware_concurrency();
    if (nt == 0) nt = 1;
    return nt;
}

template <class F>
static void parallel_for(size_t n, size_t min_chunk, unsigned nt, F f) {
    size_t maxt = std::max<size_t>(1, n / std::max<size_t>(1, min_chunk));
    size_t T = std::min<size_t>(nt, maxt);
    if (T <= 1) { f(0, n, 0); return; }
    std::vector<std::thread> th;
    th.reserve(T);
    size_t chunk = (n + T - 1) / T;
    for (size_t t = 0; t < T; ++t) {
        size_t b = t * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        th.emplace_back([=, &f]() { f(b, e, t); });
    }
    for (auto& x : th) x.join();
}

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

        unsigned nt = get_threads();

        // finiteness check of X (parallel, find first non-finite index)
        {
            size_t N = X.data.size();
            const double* xd = X.data.data();
            size_t T = std::max<size_t>(1, nt);
            std::vector<size_t> firstBad(T + 1, std::numeric_limits<size_t>::max());
            parallel_for(N, 1 << 18, nt, [&](size_t b, size_t e, size_t t) {
                for (size_t i = b; i < e; ++i) {
                    if (!std::isfinite(xd[i])) { firstBad[t] = i; return; }
                }
            });
            size_t fb = *std::min_element(firstBad.begin(), firstBad.end());
            if (fb != std::numeric_limits<size_t>::max()) {
                if (std::isnan(xd[fb])) throw std::runtime_error("Input X contains NaN.");
                throw std::runtime_error("Input X contains infinity or a value too large for dtype('float64').");
            }
        }
        if (n_samples < 1) throw std::runtime_error("Found array with 0 sample(s) while a minimum of 1 is required by KMeans.");
        if (n_features < 1) throw std::runtime_error("Found array with 0 feature(s) while a minimum of 1 is required by KMeans.");
        if (n_features != c_features) throw std::runtime_error("X has wrong number of features");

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

        const double* xd = X.data.data();
        const double* cd = C.data.data();
        const double* cnp = cn.data();
        std::int32_t* od = out.data.data();
        const size_t nf = n_features, nc = n_clusters;

        size_t work_per_sample = std::max<size_t>(1, nf * nc);
        size_t min_chunk = std::max<size_t>(1024, (1u << 20) / work_per_sample);

        parallel_for(n_samples, min_chunk, nt, [&](size_t b, size_t e, size_t) {
            for (size_t i = b; i < e; ++i) {
                const double* x = xd + i * nf;
                double mn = 0.0;
                int label = 0;
                for (size_t j = 0; j < nc; ++j) {
                    const double* c = cd + j * nf;
                    double dot = 0.0;
                    for (size_t k = 0; k < nf; ++k) dot += x[k] * c[k];
                    double p = -2.0 * dot + 1.0 * cnp[j];
                    if (j == 0) { mn = p; }
                    else if (p < mn) { mn = p; label = (int)j; }
                }
                od[i] = label;
            }
        });

        npy::save<std::int32_t>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```