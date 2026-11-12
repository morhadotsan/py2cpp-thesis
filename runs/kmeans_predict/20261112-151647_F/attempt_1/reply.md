```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>
#include <limits>

static int get_threads() {
    const char* e = std::getenv("OMP_NUM_THREADS");
    int n = 0;
    if (e) n = std::atoi(e);
    if (n <= 0) n = (int)std::thread::hardware_concurrency();
    if (n <= 0) n = 1;
    return n;
}

template <class F>
static void parallel_for(size_t n, int nt, size_t min_chunk, F f) {
    size_t maxt = (n + min_chunk - 1) / min_chunk;
    if (maxt < 1) maxt = 1;
    size_t t = std::min<size_t>((size_t)nt, maxt);
    if (t <= 1) { f(0, n, 0); return; }
    std::vector<std::thread> th;
    size_t chunk = (n + t - 1) / t;
    for (size_t i = 0; i < t; ++i) {
        size_t b = i * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        th.emplace_back([=, &f]() { f(b, e, i); });
    }
    for (auto& x : th) x.join();
}

template <int NF>
static void assign_fixed(const double* X, const double* C, const double* cn, size_t nc,
                         std::int32_t* out, size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
        const double* x = X + i * NF;
        double xv[NF];
        for (int k = 0; k < NF; ++k) xv[k] = x[k];
        double mn = 0.0;
        int label = 0;
        for (size_t j = 0; j < nc; ++j) {
            const double* c = C + j * NF;
            double dot = 0.0;
            for (int k = 0; k < NF; ++k) dot += xv[k] * c[k];
            double p = -2.0 * dot + cn[j];
            if (j == 0) mn = p;
            else if (p < mn) { mn = p; label = (int)j; }
        }
        out[i] = label;
    }
}

static void assign_gen(const double* X, const double* C, const double* cn, size_t nc, size_t nf,
                       std::int32_t* out, size_t b, size_t e) {
    for (size_t i = b; i < e; ++i) {
        const double* x = X + i * nf;
        double mn = 0.0;
        int label = 0;
        for (size_t j = 0; j < nc; ++j) {
            const double* c = C + j * nf;
            double dot = 0.0;
            for (size_t k = 0; k < nf; ++k) dot += x[k] * c[k];
            double p = -2.0 * dot + cn[j];
            if (j == 0) mn = p;
            else if (p < mn) { mn = p; label = (int)j; }
        }
        out[i] = label;
    }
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

        int nt = get_threads();

        // finiteness check of X (parallel, find first non-finite)
        {
            size_t N = X.data.size();
            const double* d = X.data.data();
            std::vector<size_t> firstbad((size_t)nt + 1, std::numeric_limits<size_t>::max());
            parallel_for(N, nt, 1 << 18, [&](size_t b, size_t e, size_t t) {
                size_t i = b;
                const size_t BS = 1024;
                while (i < e) {
                    size_t be = std::min(e, i + BS);
                    bool bad = false;
                    for (size_t k = i; k < be; ++k) bad |= !std::isfinite(d[k]);
                    if (bad) {
                        for (size_t k = i; k < be; ++k)
                            if (!std::isfinite(d[k])) { firstbad[t] = k; return; }
                    }
                    i = be;
                }
            });
            size_t fb = *std::min_element(firstbad.begin(), firstbad.end());
            if (fb != std::numeric_limits<size_t>::max()) {
                if (std::isnan(d[fb])) throw std::runtime_error("Input X contains NaN.");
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

        const double* Xd = X.data.data();
        const double* Cd = C.data.data();
        const double* cnd = cn.data();
        std::int32_t* od = out.data.data();
        size_t nc = n_clusters, nf = n_features;

        size_t min_chunk = std::max<size_t>(1, (size_t)(1 << 16) / std::max<size_t>(1, nc * nf / 4 + 1));
        parallel_for(n_samples, nt, min_chunk, [&](size_t b, size_t e, size_t) {
            switch (nf) {
                case 1: assign_fixed<1>(Xd, Cd, cnd, nc, od, b, e); break;
                case 2: assign_fixed<2>(Xd, Cd, cnd, nc, od, b, e); break;
                case 3: assign_fixed<3>(Xd, Cd, cnd, nc, od, b, e); break;
                case 4: assign_fixed<4>(Xd, Cd, cnd, nc, od, b, e); break;
                case 5: assign_fixed<5>(Xd, Cd, cnd, nc, od, b, e); break;
                case 6: assign_fixed<6>(Xd, Cd, cnd, nc, od, b, e); break;
                case 7: assign_fixed<7>(Xd, Cd, cnd, nc, od, b, e); break;
                case 8: assign_fixed<8>(Xd, Cd, cnd, nc, od, b, e); break;
                default: assign_gen(Xd, Cd, cnd, nc, nf, od, b, e); break;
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