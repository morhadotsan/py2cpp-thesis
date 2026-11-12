```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <cstdint>
#include <thread>
#include <limits>
#include <algorithm>

template <class F>
static void parallel_rows(int T, size_t n, F fn) {
    if (T <= 1) { fn(0, (size_t)0, n); return; }
    std::vector<std::thread> th;
    size_t base = n / T, rem = n % T, r0 = 0;
    for (int t = 0; t < T; t++) {
        size_t len = base + ((size_t)t < rem ? 1 : 0);
        size_t r1 = r0 + len;
        th.emplace_back([=, &fn]() { fn(t, r0, r1); });
        r0 = r1;
    }
    for (auto& x : th) x.join();
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2) {
            std::cerr << "Expected 2D array\n";
            return 1;
        }
        size_t n = X.shape[0], m = X.shape[1];
        if (n < 1) { std::cerr << "Found array with 0 sample(s)\n"; return 1; }
        if (m < 1) { std::cerr << "Found array with 0 feature(s)\n"; return 1; }

        int nthreads = 0;
        if (const char* e = std::getenv("OMP_NUM_THREADS")) nthreads = std::atoi(e);
        if (nthreads <= 0) nthreads = (int)std::thread::hardware_concurrency();
        if (nthreads <= 0) nthreads = 1;
        size_t total = n * m;
        int T = total < 200000 ? 1 : (int)std::min<size_t>((size_t)nthreads, n);
        if (T < 1) T = 1;

        const size_t r = m >= 64 ? 1 : (64 + m - 1) / m;
        const size_t P = r * m;
        double* data = X.data.data();
        const double INF = std::numeric_limits<double>::infinity();

        // Pass 1: sums, nan counts, inf check
        std::vector<std::vector<double>> tsum(T), tnan(T);
        std::vector<int> tbad(T, 0);
        parallel_rows(T, n, [&](int t, size_t r0, size_t r1) {
            std::vector<double> s(P, 0.0), c(P, 0.0);
            int bad = 0;
            const double* x = data + r0 * m;
            size_t rows = r1 - r0, S = rows / r;
            double* sp = s.data(); double* cp = c.data();
            for (size_t q = 0; q < S; q++) {
                const double* p = x + q * P;
                for (size_t k = 0; k < P; k++) {
                    double v = p[k];
                    bool nn = v != v;
                    sp[k] += nn ? 0.0 : v;
                    cp[k] += nn ? 1.0 : 0.0;
                    bad |= (std::fabs(v) == INF);
                }
            }
            for (size_t i = S * r; i < rows; i++) {
                const double* p = x + i * m;
                for (size_t j = 0; j < m; j++) {
                    double v = p[j];
                    bool nn = v != v;
                    sp[j] += nn ? 0.0 : v;
                    cp[j] += nn ? 1.0 : 0.0;
                    bad |= (std::fabs(v) == INF);
                }
            }
            std::vector<double> fs(m, 0.0), fc(m, 0.0);
            for (size_t k = 0; k < P; k++) { fs[k % m] += sp[k]; fc[k % m] += cp[k]; }
            tsum[t] = std::move(fs); tnan[t] = std::move(fc); tbad[t] = bad;
        });
        for (int t = 0; t < T; t++) if (tbad[t]) {
            std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
            return 1;
        }
        std::vector<double> new_sum(m, 0.0), nan_cnt(m, 0.0);
        for (int t = 0; t < T; t++)
            for (size_t j = 0; j < m; j++) { new_sum[j] += tsum[t][j]; nan_cnt[j] += tnan[t][j]; }

        std::vector<double> cnt(m), mean(m), Tm(m);
        for (size_t j = 0; j < m; j++) {
            cnt[j] = (double)n - nan_cnt[j];
            double upd_cnt = 0.0 + cnt[j];
            mean[j] = (0.0 + new_sum[j]) / upd_cnt;
            Tm[j] = new_sum[j] / cnt[j];
        }
        std::vector<double> TP(P);
        for (size_t k = 0; k < P; k++) TP[k] = Tm[k % m];

        // Pass 2: correction and sum of squares
        std::vector<std::vector<double>> tc(T), tq(T);
        parallel_rows(T, n, [&](int t, size_t r0, size_t r1) {
            std::vector<double> c(P, 0.0), qv(P, 0.0);
            const double* x = data + r0 * m;
            size_t rows = r1 - r0, S = rows / r;
            double* cp = c.data(); double* qp = qv.data(); const double* tp = TP.data();
            for (size_t q = 0; q < S; q++) {
                const double* p = x + q * P;
                for (size_t k = 0; k < P; k++) {
                    double d = p[k] - tp[k];
                    bool nn = d != d;
                    double dd = nn ? 0.0 : d;
                    cp[k] += dd;
                    qp[k] += dd * dd;
                }
            }
            for (size_t i = S * r; i < rows; i++) {
                const double* p = x + i * m;
                for (size_t j = 0; j < m; j++) {
                    double d = p[j] - tp[j];
                    bool nn = d != d;
                    double dd = nn ? 0.0 : d;
                    cp[j] += dd;
                    qp[j] += dd * dd;
                }
            }
            std::vector<double> fc(m, 0.0), fq(m, 0.0);
            for (size_t k = 0; k < P; k++) { fc[k % m] += cp[k]; fq[k % m] += qp[k]; }
            tc[t] = std::move(fc); tq[t] = std::move(fq);
        });
        std::vector<double> correction(m, 0.0), nuv(m, 0.0);
        for (int t = 0; t < T; t++)
            for (size_t j = 0; j < m; j++) { correction[j] += tc[t][j]; nuv[j] += tq[t][j]; }

        std::vector<double> var(m), scale(m);
        const double eps = 2.220446049250313e-16;
        for (size_t j = 0; j < m; j++) {
            nuv[j] -= correction[j] * correction[j] / cnt[j];
            double upd_cnt = 0.0 + cnt[j];
            var[j] = nuv[j] / upd_cnt;
            double ns = upd_cnt;
            double a = ns * eps * var[j];
            double b = ns * mean[j] * eps;
            double ub = a + b * b;
            bool cmask = var[j] <= ub;
            scale[j] = std::sqrt(var[j]);
            if (cmask) scale[j] = 1.0;
        }
        std::vector<double> MP(P), SP(P);
        for (size_t k = 0; k < P; k++) { MP[k] = mean[k % m]; SP[k] = scale[k % m]; }

        // Pass 3: transform in place
        parallel_rows(T, n, [&](int, size_t r0, size_t r1) {
            double* x = data + r0 * m;
            size_t rows = r1 - r0, S = rows / r;
            const double* mp = MP.data(); const double* sp = SP.data();
            for (size_t q = 0; q < S; q++) {
                double* p = x + q * P;
                for (size_t k = 0; k < P; k++) p[k] = (p[k] - mp[k]) / sp[k];
            }
            for (size_t i = S * r; i < rows; i++) {
                double* p = x + i * m;
                for (size_t j = 0; j < m; j++) p[j] = (p[j] - mp[j]) / sp[j];
            }
        });
        npy::save<double>(out_dir + "/out_0.npy", X);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```