```cpp
#include "npy.hpp"
#include <cblas.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

static void check(const npy::Array<double>& a, const char* name) {
    if (a.ndim() == 0) fail(std::string("Expected 2D array, got scalar array instead: ") + name);
    if (a.ndim() == 1) fail(std::string("Expected 2D array, got 1D array instead: ") + name);
    if (a.ndim() >= 3) fail(std::string("Found array with dim >= 3: ") + name);
    const double* p = a.data.data();
    size_t N = a.data.size();
    for (size_t i = 0; i < N; i++) {
        double v = p[i];
        if (!std::isfinite(v)) {
            if (std::isnan(v)) fail("Input contains NaN.");
            fail("Input contains infinity or a value too large for dtype('float64').");
        }
    }
    if (a.shape[0] < 1) fail("Found array with 0 sample(s) while a minimum of 1 is required by check_pairwise_arrays.");
    if (a.shape[1] < 1) fail("Found array with 0 feature(s) while a minimum of 1 is required by check_pairwise_arrays.");
}

static int num_threads() {
    const char* e = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (e) t = std::atoi(e);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <class F>
static void parallel_for(size_t total, size_t minChunk, int nt, F f) {
    size_t maxT = std::max<size_t>(1, total / std::max<size_t>(1, minChunk));
    size_t T = std::min<size_t>((size_t)nt, maxT);
    if (T <= 1) { f(0, total); return; }
    std::vector<std::thread> th;
    size_t chunk = (total + T - 1) / T;
    for (size_t t = 0; t < T; t++) {
        size_t a = t * chunk, b = std::min(total, a + chunk);
        if (a >= b) break;
        th.emplace_back([=]() { f(a, b); });
    }
    for (auto& x : th) x.join();
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage: prog <in_dir> <out_dir>");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> X, Y;
    try {
        X = npy::load<double>(in + "/in_X.npy");
        Y = npy::load<double>(in + "/in_Y.npy");
    } catch (const std::exception& e) {
        fail(e.what());
    }
    check(X, "X");
    check(Y, "Y");
    if (X.shape[1] != Y.shape[1]) fail("Incompatible dimension for X and Y matrices");
    size_t n = X.shape[0], m = Y.shape[0], d = X.shape[1];
    int nt = num_threads();
    const double* Xd = X.data.data();
    const double* Yd = Y.data.data();
    std::vector<double> XX(n), YY(m);
    parallel_for(n, 65536 / (d + 1) + 1, nt, [&](size_t a, size_t b) {
        for (size_t i = a; i < b; i++) {
            const double* r = Xd + i * d;
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += r[k] * r[k];
            XX[i] = s;
        }
    });
    parallel_for(m, 65536 / (d + 1) + 1, nt, [&](size_t a, size_t b) {
        for (size_t j = a; j < b; j++) {
            const double* r = Yd + j * d;
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += r[k] * r[k];
            YY[j] = s;
        }
    });
    npy::Array<double> R;
    R.shape = {n, m};
    R.data.resize(n * m);
    double* Rd = R.data.data();
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)m, (int)d,
                -2.0, Xd, (int)d, Yd, (int)d, 0.0, Rd, (int)m);
    const double* YYd = YY.data();
    parallel_for(n, std::max<size_t>(1, 65536 / m), nt, [&](size_t a, size_t b) {
        for (size_t i = a; i < b; i++) {
            double xi = XX[i];
            double* row = Rd + i * m;
            for (size_t j = 0; j < m; j++) {
                double v = row[j];
                v += xi;
                v += YYd[j];
                v = (v >= 0.0) ? v : ((v != v) ? v : 0.0);
                row[j] = std::sqrt(v);
            }
        }
    });
    try {
        npy::save<double>(out + "/out_0.npy", R);
    } catch (const std::exception& e) {
        fail(e.what());
    }
    return 0;
}
```