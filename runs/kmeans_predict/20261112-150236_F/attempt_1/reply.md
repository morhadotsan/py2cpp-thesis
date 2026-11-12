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

static int get_threads() {
    const char* e = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (e) t = std::atoi(e);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <int F>
static void kernel_fixed(const double* X, const double* C, const double* cn, size_t nc,
                         size_t i0, size_t i1, std::int32_t* out) {
    for (size_t i = i0; i < i1; ++i) {
        const double* x = X + i * F;
        double xv[F];
        for (int k = 0; k < F; ++k) xv[k] = x[k];
        double mn = 0.0;
        int label = 0;
        for (size_t j = 0; j < nc; ++j) {
            const double* c = C + j * F;
            double dot = 0.0;
            for (int k = 0; k < F; ++k) dot += xv[k] * c[k];
            double p = -2.0 * dot + 1.0 * cn[j];
            if (j == 0) { mn = p; }
            else if (p < mn) { mn = p; label = (int)j; }
        }
        out[i] = label;
    }
}

static void kernel_gen(const double* X, const double* C, const double* cn, size_t nc, size_t nf,
                       size_t i0, size_t i1, std::int32_t* out) {
    for (size_t i = i0; i < i1; ++i) {
        const double* x = X + i * nf;
        double mn = 0.0;
        int label = 0;
        for (size_t j = 0; j < nc; ++j) {
            const double* c = C + j * nf;
            double dot = 0.0;
            for (size_t k = 0; k < nf; ++k) dot += x[k] * c[k];
            double p = -2.0 * dot + 1.0 * cn[j];
            if (j == 0) { mn = p; }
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
        size_t total = X.data.size();
        const double* xd = X.data.data();

        // finiteness check (parallel detection, sequential message)
        {
            bool bad = false;
            if (total > (1u << 20) && nt > 1) {
                std::vector<char> flags(nt, 0);
                std::vector<std::thread> th;
                size_t chunk = (total + nt - 1) / nt;
                for (int t = 0; t < nt; ++t) {
                    size_t a = std::min(total, (size_t)t * chunk), b = std::min(total, a + chunk);
                    th.emplace_back([&, a, b, t]() {
                        bool f = false;
                        for (size_t i = a; i < b; ++i) f |= !std::isfinite(xd[i]);
                        flags[t] = f;
                    });
                }
                for (auto& t : th) t.join();
                for (char f : flags) bad |= (bool)f;
            } else {
                bool f = false;
                for (size_t i = 0; i < total; ++i) f |= !std::isfinite(xd[i]);
                bad = f;
            }
            if (bad) {
                for (size_t i = 0; i < total; ++i) {
                    double v = xd[i];
                    if (std::isnan(v)) throw std::runtime_error("Input X contains NaN.");
                    if (std::isinf(v)) throw std::runtime_error("Input X contains infinity or a value too large for dtype('float64').");
                }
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

        const double* cd = C.data.data();
        const double* cnp = cn.data();
        std::int32_t* op = out.data.data();
        size_t nc = n_clusters, nf = n_features;

        auto work = [&](size_t a, size_t b) {
            switch (nf) {
                case 1: kernel_fixed<1>(xd, cd, cnp, nc, a, b, op); break;
                case 2: kernel_fixed<2>(xd, cd, cnp, nc, a, b, op); break;
                case 3: kernel_fixed<3>(xd, cd, cnp, nc, a, b, op); break;
                case 4: kernel_fixed<4>(xd, cd, cnp, nc, a, b, op); break;
                case 5: kernel_fixed<5>(xd, cd, cnp, nc, a, b, op); break;
                case 6: kernel_fixed<6>(xd, cd, cnp, nc, a, b, op); break;
                case 7: kernel_fixed<7>(xd, cd, cnp, nc, a, b, op); break;
                case 8: kernel_fixed<8>(xd, cd, cnp, nc, a, b, op); break;
                default: kernel_gen(xd, cd, cnp, nc, nf, a, b, op); break;
            }
        };

        double work_amount = (double)n_samples * (double)nc * (double)nf;
        if (nt > 1 && work_amount > 2e5) {
            int use = (int)std::min<size_t>((size_t)nt, n_samples);
            std::vector<std::thread> th;
            size_t chunk = (n_samples + use - 1) / use;
            for (int t = 0; t < use; ++t) {
                size_t a = std::min(n_samples, (size_t)t * chunk), b = std::min(n_samples, a + chunk);
                if (a >= b) continue;
                th.emplace_back([&, a, b]() { work(a, b); });
            }
            for (auto& t : th) t.join();
        } else {
            work(0, n_samples);
        }

        npy::save<std::int32_t>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```