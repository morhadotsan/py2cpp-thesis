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
#include <algorithm>

static int get_threads() {
    const char* s = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (s) t = std::atoi(s);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <class F>
static void parallel_rows(size_t n, size_t m, int nthreads, F f) {
    size_t total = n * m;
    int T = nthreads;
    if (total < (size_t)200000) T = 1;
    if ((size_t)T > n) T = (int)n;
    if (T <= 1) { f(0, (size_t)0, n); return; }
    std::vector<std::thread> th;
    th.reserve(T);
    for (int t = 0; t < T; t++) {
        size_t r0 = n * t / T, r1 = n * (t + 1) / T;
        th.emplace_back([=, &f]() { f(t, r0, r1); });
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

        int nth = get_threads();
        int T = std::max(1, std::min(nth, (int)n));
        const double* x = X.data.data();

        // Pass 1: inf check, sums (skipping NaN), NaN counts.
        std::vector<double> psum((size_t)T * m, 0.0);
        std::vector<long long> pnan((size_t)T * m, 0);
        std::vector<char> pinf(T, 0);
        parallel_rows(n, m, nth, [&](int t, size_t r0, size_t r1) {
            double* s = psum.data() + (size_t)t * m;
            long long* c = pnan.data() + (size_t)t * m;
            bool inf = false;
            for (size_t i = r0; i < r1; i++) {
                const double* row = x + i * m;
                for (size_t j = 0; j < m; j++) {
                    double v = row[j];
                    if (std::isnan(v)) { c[j]++; }
                    else {
                        if (std::isinf(v)) inf = true;
                        s[j] += v;
                    }
                }
            }
            pinf[t] = inf;
        });
        for (int t = 0; t < T; t++) if (pinf[t]) {
            std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
            return 1;
        }
        std::vector<double> new_sum(m, 0.0), cnt(m), mean(m), Tm(m);
        std::vector<long long> nan_cnt(m, 0);
        for (int t = 0; t < T; t++)
            for (size_t j = 0; j < m; j++) {
                new_sum[j] += psum[(size_t)t * m + j];
                nan_cnt[j] += pnan[(size_t)t * m + j];
            }
        for (size_t j = 0; j < m; j++) {
            cnt[j] = (double)n - (double)nan_cnt[j];
            double upd_cnt = 0.0 + cnt[j];
            mean[j] = (0.0 + new_sum[j]) / upd_cnt;
            Tm[j] = new_sum[j] / cnt[j];
        }

        // Pass 2: correction and sum of squares.
        std::vector<double> pcorr((size_t)T * m, 0.0), psq((size_t)T * m, 0.0);
        parallel_rows(n, m, nth, [&](int t, size_t r0, size_t r1) {
            double* c = pcorr.data() + (size_t)t * m;
            double* q = psq.data() + (size_t)t * m;
            const double* tm = Tm.data();
            for (size_t i = r0; i < r1; i++) {
                const double* row = x + i * m;
                for (size_t j = 0; j < m; j++) {
                    double d = row[j] - tm[j];
                    if (!std::isnan(d)) { c[j] += d; q[j] += d * d; }
                }
            }
        });
        std::vector<double> correction(m, 0.0), nuv(m, 0.0);
        for (int t = 0; t < T; t++)
            for (size_t j = 0; j < m; j++) {
                correction[j] += pcorr[(size_t)t * m + j];
                nuv[j] += psq[(size_t)t * m + j];
            }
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

        // Pass 3: transform in place.
        double* xd = X.data.data();
        parallel_rows(n, m, nth, [&](int, size_t r0, size_t r1) {
            const double* mu = mean.data();
            const double* sc = scale.data();
            for (size_t i = r0; i < r1; i++) {
                double* row = xd + i * m;
                for (size_t j = 0; j < m; j++) row[j] = (row[j] - mu[j]) / sc[j];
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