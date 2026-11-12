```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>
#include <cstdint>

template <class F>
static double pairwise_sum_f(const double* a, long n, const F& f) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += f(a[i]);
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int k = 0; k < 8; k++) r[k] = f(a[k]);
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += f(a[i + k]);
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += f(a[i]);
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum_f(a, n2, f) + pairwise_sum_f(a + n2, n - n2, f);
    }
}

static int get_threads() {
    int nt = 0;
    const char* e = std::getenv("OMP_NUM_THREADS");
    if (e) nt = std::atoi(e);
    if (nt <= 0) nt = (int)std::thread::hardware_concurrency();
    if (nt <= 0) nt = 1;
    return nt;
}

template <class F>
static void run_parallel(int nt, size_t n, const F& f) {
    if (nt <= 1) { f(0, (size_t)0, n); return; }
    std::vector<std::thread> th;
    for (int t = 0; t < nt; t++) {
        size_t r0 = n * t / nt, r1 = n * (t + 1) / nt;
        th.emplace_back([&f, t, r0, r1]() { f(t, r0, r1); });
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
        const double* xd = X.data.data();
        size_t total = n * m;

        int nt = get_threads();
        size_t maxByWork = total / (1 << 15);
        if (maxByWork < 1) maxByWork = 1;
        if ((size_t)nt > maxByWork) nt = (int)maxByWork;
        if ((size_t)nt > n) nt = (int)n;
        if (nt < 1) nt = 1;

        // Pass 1: inf check, sums (NaN->0), NaN counts
        std::vector<double> psum((size_t)nt * m, 0.0), pcnt((size_t)nt * m, 0.0);
        std::vector<int> pinf(nt, 0);
        run_parallel(nt, n, [&](int t, size_t r0, size_t r1) {
            double* s = psum.data() + (size_t)t * m;
            double* c = pcnt.data() + (size_t)t * m;
            int inf = 0;
            if (m == 1) {
                const double* a = xd + r0;
                long len = (long)(r1 - r0);
                s[0] = pairwise_sum_f(a, len, [](double v) { return (v != v) ? 0.0 : v; });
                double cc = 0.0;
                for (long i = 0; i < len; i++) {
                    double v = a[i];
                    cc += (v != v) ? 1.0 : 0.0;
                    inf |= (std::fabs(v) == HUGE_VAL);
                }
                c[0] = cc;
            } else {
                for (size_t i = r0; i < r1; i++) {
                    const double* row = xd + i * m;
                    for (size_t j = 0; j < m; j++) {
                        double v = row[j];
                        bool isn = (v != v);
                        s[j] += isn ? 0.0 : v;
                        c[j] += isn ? 1.0 : 0.0;
                        inf |= (std::fabs(v) == HUGE_VAL);
                    }
                }
            }
            pinf[t] = inf;
        });
        for (int t = 0; t < nt; t++) {
            if (pinf[t]) {
                std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                return 1;
            }
        }
        std::vector<double> new_sum(m, 0.0), nan_cnt(m, 0.0);
        for (int t = 0; t < nt; t++)
            for (size_t j = 0; j < m; j++) {
                new_sum[j] += psum[(size_t)t * m + j];
                nan_cnt[j] += pcnt[(size_t)t * m + j];
            }
        std::vector<double> cnt(m), mean(m), T(m);
        for (size_t j = 0; j < m; j++) {
            cnt[j] = (double)n - nan_cnt[j];
            double upd_cnt = 0.0 + cnt[j];
            mean[j] = (0.0 + new_sum[j]) / upd_cnt;
            T[j] = new_sum[j] / cnt[j];
        }

        // Pass 2: correction and sum of squares
        std::vector<double> pcor((size_t)nt * m, 0.0), psq((size_t)nt * m, 0.0);
        run_parallel(nt, n, [&](int t, size_t r0, size_t r1) {
            double* co = pcor.data() + (size_t)t * m;
            double* sq = psq.data() + (size_t)t * m;
            if (m == 1) {
                const double* a = xd + r0;
                long len = (long)(r1 - r0);
                double Tj = T[0];
                co[0] = pairwise_sum_f(a, len, [Tj](double v) { double d = v - Tj; return (d != d) ? 0.0 : d; });
                sq[0] = pairwise_sum_f(a, len, [Tj](double v) { double d = v - Tj; d = d * d; return (d != d) ? 0.0 : d; });
            } else {
                const double* Tp = T.data();
                for (size_t i = r0; i < r1; i++) {
                    const double* row = xd + i * m;
                    for (size_t j = 0; j < m; j++) {
                        double d = row[j] - Tp[j];
                        double d2 = d * d;
                        co[j] += (d != d) ? 0.0 : d;
                        sq[j] += (d2 != d2) ? 0.0 : d2;
                    }
                }
            }
        });
        std::vector<double> correction(m, 0.0), nuv(m, 0.0);
        for (int t = 0; t < nt; t++)
            for (size_t j = 0; j < m; j++) {
                correction[j] += pcor[(size_t)t * m + j];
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

        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(total);
        double* od = out.data.data();
        const double* mp = mean.data();
        const double* sp = scale.data();
        run_parallel(nt, n, [&](int, size_t r0, size_t r1) {
            for (size_t i = r0; i < r1; i++) {
                const double* row = xd + i * m;
                double* orow = od + i * m;
                for (size_t j = 0; j < m; j++) {
                    orow[j] = (row[j] - mp[j]) / sp[j];
                }
            }
        });
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```