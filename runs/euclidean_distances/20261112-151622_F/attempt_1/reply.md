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
    bool allFinite = true;
    {
        // fast pass
        double acc = 0.0;
        for (size_t i = 0; i < N; i++) acc += p[i] * 0.0;
        if (!(acc == acc)) allFinite = false;  // NaN if any NaN or inf
    }
    if (!allFinite) {
        for (double v : a.data) {
            if (std::isnan(v)) fail("Input contains NaN.");
            if (std::isinf(v)) fail("Input contains infinity or a value too large for dtype('float64').");
        }
    }
    if (a.shape[0] < 1) fail("Found array with 0 sample(s) while a minimum of 1 is required by check_pairwise_arrays.");
    if (a.shape[1] < 1) fail("Found array with 0 feature(s) while a minimum of 1 is required by check_pairwise_arrays.");
}

static int numThreads() {
    const char* e = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (e) t = std::atoi(e);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <class F>
static void parallelFor(size_t n, int T, size_t minChunk, F f) {
    size_t maxT = std::max<size_t>(1, n / std::max<size_t>(1, minChunk));
    size_t nt = std::min<size_t>((size_t)T, maxT);
    if (nt <= 1) { f(0, n); return; }
    std::vector<std::thread> th;
    size_t chunk = (n + nt - 1) / nt;
    for (size_t t = 0; t < nt; t++) {
        size_t b = t * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        th.emplace_back([=, &f]() { f(b, e); });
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
    int T = numThreads();
    std::vector<double> XX(n), YY(m);
    const double* Xd = X.data.data();
    const double* Yd = Y.data.data();
    for (size_t i = 0; i < n; i++) {
        const double* r = Xd + i * d;
        double s = 0.0;
        for (size_t k = 0; k < d; k++) s += r[k] * r[k];
        XX[i] = s;
    }
    for (size_t j = 0; j < m; j++) {
        const double* r = Yd + j * d;
        double s = 0.0;
        for (size_t k = 0; k < d; k++) s += r[k] * r[k];
        YY[j] = s;
    }
    npy::Array<double> R;
    R.shape = {n, m};
    R.data.resize(n * m);
    double* Rd = R.data.data();
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)m, (int)d, -2.0, Xd, (int)d, Yd, (int)d,
                0.0, Rd, (int)m);
    const double* YYp = YY.data();
    parallelFor(n, T, std::max<size_t>(1, 65536 / std::max<size_t>(1, m)), [&](size_t b, size_t e) {
        for (size_t i = b; i < e; i++) {
            double xi = XX[i];
            double* row = Rd + i * m;
            for (size_t j = 0; j < m; j++) {
                double v = row[j];
                v += xi;
                v += YYp[j];
                if (!(v >= 0.0)) v = (v != v ? v : 0.0);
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