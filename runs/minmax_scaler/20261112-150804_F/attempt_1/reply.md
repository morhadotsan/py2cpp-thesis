```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>
#ifdef __AVX__
#include <immintrin.h>
#endif

static inline double mulbar(double a, double b) {
#if defined(__x86_64__) || defined(__i386__)
    double t = a * b;
    __asm__("" : "+x"(t));
    return t;
#else
    volatile double t = a * b;
    return t;
#endif
}

static void minmax_range(const double* x, size_t P, size_t b0, size_t b1,
                         double* mn, double* mx, bool& inf) {
    size_t k0 = 0;
    bool fi = false;
#ifdef __AVX__
    const __m256d absmask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffLL));
    const __m256d vinf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    __m256d infacc = _mm256_setzero_pd();
    size_t P4 = P & ~(size_t)3;
    for (size_t b = b0; b < b1; ++b) {
        const double* row = x + b * P;
        for (size_t k = 0; k < P4; k += 4) {
            __m256d v = _mm256_loadu_pd(row + k);
            infacc = _mm256_or_pd(infacc, _mm256_cmp_pd(_mm256_and_pd(v, absmask), vinf, _CMP_EQ_OQ));
            __m256d a = _mm256_loadu_pd(mn + k);
            __m256d r = _mm256_min_pd(v, a);
            r = _mm256_blendv_pd(r, v, _mm256_cmp_pd(a, a, _CMP_UNORD_Q));
            _mm256_storeu_pd(mn + k, r);
            __m256d c = _mm256_loadu_pd(mx + k);
            __m256d q = _mm256_max_pd(v, c);
            q = _mm256_blendv_pd(q, v, _mm256_cmp_pd(c, c, _CMP_UNORD_Q));
            _mm256_storeu_pd(mx + k, q);
        }
        for (size_t k = P4; k < P; ++k) {
            double v = row[k];
            if (std::isinf(v)) fi = true;
            mn[k] = std::fmin(mn[k], v);
            mx[k] = std::fmax(mx[k], v);
        }
    }
    if (_mm256_movemask_pd(infacc) != 0) fi = true;
    (void)k0;
#else
    for (size_t b = b0; b < b1; ++b) {
        const double* row = x + b * P;
        for (size_t k = 0; k < P; ++k) {
            double v = row[k];
            if (std::isinf(v)) fi = true;
            mn[k] = std::fmin(mn[k], v);
            mx[k] = std::fmax(mx[k], v);
        }
    }
#endif
    inf = fi;
}

static void transform_range(double* x, size_t P, size_t b0, size_t b1,
                            const double* s, const double* mi) {
#ifdef __AVX__
    size_t P4 = P & ~(size_t)3;
    for (size_t b = b0; b < b1; ++b) {
        double* row = x + b * P;
        for (size_t k = 0; k < P4; k += 4) {
            __m256d v = _mm256_loadu_pd(row + k);
            __m256d p = _mm256_mul_pd(v, _mm256_loadu_pd(s + k));
            __asm__("" : "+x"(p));
            __m256d r = _mm256_add_pd(p, _mm256_loadu_pd(mi + k));
            _mm256_storeu_pd(row + k, r);
        }
        for (size_t k = P4; k < P; ++k) {
            double r = mulbar(row[k], s[k]);
            r += mi[k];
            row[k] = r;
        }
    }
#else
    for (size_t b = b0; b < b1; ++b) {
        double* row = x + b * P;
        for (size_t k = 0; k < P; ++k) {
            double r = mulbar(row[k], s[k]);
            r += mi[k];
            row[k] = r;
        }
    }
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
        std::size_t total = n * m;

        unsigned T = 0;
        if (const char* e = std::getenv("OMP_NUM_THREADS")) {
            long v = std::atol(e);
            if (v > 0) T = (unsigned)v;
        }
        if (T == 0) T = std::thread::hardware_concurrency();
        if (T == 0) T = 1;

        const double NaN = std::numeric_limits<double>::quiet_NaN();
        std::size_t P = 0, nblocks = 0, nthr = 1;
        std::vector<double> dmin, dmax;

        if (total > 0) {
            P = (m % 4 == 0 || m >= 64) ? m : 4 * m;
            nblocks = total / P;
            std::size_t minElems = 1 << 16;
            std::size_t maxThr = std::max<std::size_t>(1, total / minElems);
            nthr = std::min<std::size_t>({(std::size_t)T, maxThr, std::max<std::size_t>(1, nblocks)});

            std::vector<std::vector<double>> amn(nthr, std::vector<double>(P, NaN));
            std::vector<std::vector<double>> amx(nthr, std::vector<double>(P, NaN));
            std::vector<char> infs(nthr, 0);
            const double* xd = X.data.data();
            {
                std::vector<std::thread> th;
                for (std::size_t t = 0; t < nthr; ++t) {
                    std::size_t b0 = nblocks * t / nthr, b1 = nblocks * (t + 1) / nthr;
                    auto fn = [&, t, b0, b1]() {
                        bool f = false;
                        minmax_range(xd, P, b0, b1, amn[t].data(), amx[t].data(), f);
                        infs[t] = f;
                    };
                    if (t + 1 == nthr) fn(); else th.emplace_back(fn);
                }
                for (auto& t : th) t.join();
            }
            bool inf = false;
            for (char c : infs) if (c) inf = true;
            // tail
            std::size_t tail0 = nblocks * P;
            for (std::size_t idx = tail0; idx < total; ++idx) {
                std::size_t k = idx - tail0;
                double v = xd[idx];
                if (std::isinf(v)) inf = true;
                amn[0][k] = std::fmin(amn[0][k], v);
                amx[0][k] = std::fmax(amx[0][k], v);
            }
            if (inf) {
                std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                return 1;
            }
            dmin.assign(m, NaN);
            dmax.assign(m, NaN);
            for (std::size_t t = 0; t < nthr; ++t) {
                for (std::size_t k = 0; k < P; ++k) {
                    std::size_t j = k % m;
                    dmin[j] = std::fmin(dmin[j], amn[t][k]);
                    dmax[j] = std::fmax(dmax[j], amx[t][k]);
                }
            }
        }

        if (n < 1) {
            std::cerr << "Found array with 0 sample(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
        }
        if (m < 1) {
            std::cerr << "Found array with 0 feature(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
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
        std::vector<double> sP(P), mP(P);
        for (std::size_t k = 0; k < P; ++k) {
            sP[k] = scale[k % m];
            mP[k] = mins[k % m];
        }

        double* xd = X.data.data();
        {
            std::vector<std::thread> th;
            for (std::size_t t = 0; t < nthr; ++t) {
                std::size_t b0 = nblocks * t / nthr, b1 = nblocks * (t + 1) / nthr;
                auto fn = [&, b0, b1]() {
                    transform_range(xd, P, b0, b1, sP.data(), mP.data());
                };
                if (t + 1 == nthr) fn(); else th.emplace_back(fn);
            }
            for (auto& t : th) t.join();
        }
        std::size_t tail0 = nblocks * P;
        for (std::size_t idx = tail0; idx < total; ++idx) {
            std::size_t k = idx - tail0;
            double r = mulbar(xd[idx], sP[k]);
            r += mP[k];
            xd[idx] = r;
        }

        npy::Array<double> out;
        out.shape = X.shape;
        out.data = std::move(X.data);
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```