```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

#if defined(__x86_64__) || defined(__i386__)
#define HAVE_X86 1
#if defined(__AVX__)
typedef double vd __attribute__((vector_size(32)));
static const std::size_t VW = 4;
#else
typedef double vd __attribute__((vector_size(16)));
static const std::size_t VW = 2;
#endif
#else
#define HAVE_X86 0
#endif

static unsigned num_threads() {
    const char* e = std::getenv("OMP_NUM_THREADS");
    if (e) {
        int v = std::atoi(e);
        if (v > 0) return (unsigned)v;
    }
    unsigned h = std::thread::hardware_concurrency();
    return h ? h : 1;
}

static inline double mul_add_nofma(double x, double s, double a) {
#if HAVE_X86
    double p = x * s;
    __asm__("" : "+x"(p));
    return p + a;
#else
    volatile double t = x * s;
    double r = t;
    return r + a;
#endif
}

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");

        if (X.ndim() == 0) {
            std::cerr << "Expected 2D array, got scalar array instead\n";
            return 1;
        }
        if (X.ndim() == 1) {
            std::cerr << "Expected 2D array, got 1D array instead\n";
            return 1;
        }
        if (X.ndim() >= 3) {
            std::cerr << "Found array with dim " << X.ndim()
                      << ", while dim <= 2 is required by MinMaxScaler.\n";
            return 1;
        }

        std::size_t n = X.shape[0], m = X.shape[1];
        if (n < 1) {
            std::cerr << "Found array with 0 sample(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
        }
        if (m < 1) {
            std::cerr << "Found array with 0 feature(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
        }

        const double* src = X.data.data();
        const std::size_t total = n * m;

        // Block length: multiple of m and of 4, at least ~64
        std::size_t k = 4 * ((16 + m - 1) / m);
        if (k < 4) k = 4;
        const std::size_t L = m * k;

        unsigned T = num_threads();
        std::size_t maxT = std::max<std::size_t>(1, total / 32768);
        if (T > maxT) T = (unsigned)maxT;
        if (T > n) T = (unsigned)n;
        if (T < 1) T = 1;

        std::vector<std::size_t> rb(T + 1);
        for (unsigned t = 0; t <= T; ++t) rb[t] = n * t / T;

        const double qnan = std::numeric_limits<double>::quiet_NaN();
        std::vector<std::vector<double>> tmin(T, std::vector<double>(m)), tmax(T, std::vector<double>(m));

        auto reduce_worker = [&](unsigned tid) {
            std::size_t b0 = rb[tid] * m, b1 = rb[tid + 1] * m;
            std::vector<double> mn(L, qnan), mx(L, qnan);
            double* MN = mn.data();
            double* MX = mx.data();
            std::size_t pos = b0;
            while (pos + L <= b1) {
                const double* p = src + pos;
                for (std::size_t t = 0; t < L; ++t) {
                    double v = p[t];
                    double a = MN[t];
                    MN[t] = (v < a || a != a) ? v : a;
                    double b = MX[t];
                    MX[t] = (v > b || b != b) ? v : b;
                }
                pos += L;
            }
            {
                std::size_t len = b1 - pos;
                const double* p = src + pos;
                for (std::size_t t = 0; t < len; ++t) {
                    double v = p[t];
                    double a = MN[t];
                    MN[t] = (v < a || a != a) ? v : a;
                    double b = MX[t];
                    MX[t] = (v > b || b != b) ? v : b;
                }
            }
            std::vector<double>& om = tmin[tid];
            std::vector<double>& oM = tmax[tid];
            for (std::size_t j = 0; j < m; ++j) { om[j] = qnan; oM[j] = qnan; }
            for (std::size_t t = 0; t < L; ++t) {
                std::size_t j = t % m;
                om[j] = std::fmin(om[j], MN[t]);
                oM[j] = std::fmax(oM[j], MX[t]);
            }
        };

        if (T == 1) reduce_worker(0);
        else {
            std::vector<std::thread> th;
            for (unsigned t = 0; t < T; ++t) th.emplace_back(reduce_worker, t);
            for (auto& x : th) x.join();
        }

        std::vector<double> dmin(m, qnan), dmax(m, qnan);
        for (unsigned t = 0; t < T; ++t)
            for (std::size_t j = 0; j < m; ++j) {
                dmin[j] = std::fmin(dmin[j], tmin[t][j]);
                dmax[j] = std::fmax(dmax[j], tmax[t][j]);
            }

        const double inf = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < m; ++j) {
            if (dmin[j] == -inf || dmax[j] == inf) {
                std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                return 1;
            }
        }

        const double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> scale(m), mins(m);
        for (std::size_t j = 0; j < m; ++j) {
            double range = dmax[j] - dmin[j];
            if (range < 10.0 * eps) range = 1.0;
            double s = 1.0 / range;
            scale[j] = s;
            double prod = dmin[j] * s;
            mins[j] = 0.0 - prod;
        }
        std::vector<double> SE(L), AE(L);
        for (std::size_t t = 0; t < L; ++t) { SE[t] = scale[t % m]; AE[t] = mins[t % m]; }

        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(total);
        double* dst = out.data.data();

        auto xform_worker = [&](unsigned tid) {
            std::size_t b0 = rb[tid] * m, b1 = rb[tid + 1] * m;
            const double* S = SE.data();
            const double* A = AE.data();
            std::size_t pos = b0;
            while (pos < b1) {
                std::size_t len = std::min(L, b1 - pos);
                const double* p = src + pos;
                double* q = dst + pos;
                std::size_t t = 0;
#if HAVE_X86
                for (; t + VW <= len; t += VW) {
                    vd x, s, a;
                    std::memcpy(&x, p + t, sizeof(vd));
                    std::memcpy(&s, S + t, sizeof(vd));
                    std::memcpy(&a, A + t, sizeof(vd));
                    vd pr = x * s;
                    __asm__("" : "+x"(pr));
                    pr = pr + a;
                    std::memcpy(q + t, &pr, sizeof(vd));
                }
#endif
                for (; t < len; ++t) q[t] = mul_add_nofma(p[t], S[t], A[t]);
                pos += len;
            }
        };

        if (T == 1) xform_worker(0);
        else {
            std::vector<std::thread> th;
            for (unsigned t = 0; t < T; ++t) th.emplace_back(xform_worker, t);
            for (auto& x : th) x.join();
        }

        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```