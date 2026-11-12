```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <algorithm>

#pragma GCC optimize("fp-contract=off")

static inline double nanmin_op(double mn, double v) { return (v < mn || mn != mn) ? v : mn; }
static inline double nanmax_op(double mx, double v) { return (v > mx || mx != mx) ? v : mx; }

static int get_threads() {
    const char* s = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (s) t = std::atoi(s);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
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
        if (n < 1 || m < 1) {
            // Still must reject inf first (message only), any rejection exits 1.
            for (double v : X.data) {
                if (std::isinf(v)) {
                    std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                    return 1;
                }
            }
            if (n < 1)
                std::cerr << "Found array with 0 sample(s) while a minimum of 1 is required by MinMaxScaler.\n";
            else
                std::cerr << "Found array with 0 feature(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
        }

        const std::size_t k = std::max<std::size_t>(1, 32 / m);
        const std::size_t W = k * m;
        int T = get_threads();
        std::size_t total = n * m;
        if (total < (1u << 16)) T = 1;
        if ((std::size_t)T > n) T = (int)n;

        double* data = X.data.data();
        const double qnan = std::numeric_limits<double>::quiet_NaN();

        std::vector<std::vector<double>> tmin(T, std::vector<double>(m, qnan));
        std::vector<std::vector<double>> tmax(T, std::vector<double>(m, qnan));

        auto rows_of = [&](int t, std::size_t& r0, std::size_t& r1) {
            r0 = n * (std::size_t)t / (std::size_t)T;
            r1 = n * (std::size_t)(t + 1) / (std::size_t)T;
        };

        auto reduce_worker = [&](int t) {
            std::size_t r0, r1;
            rows_of(t, r0, r1);
            std::vector<double> amn(W, qnan), amx(W, qnan);
            double* pmn = amn.data();
            double* pmx = amx.data();
            std::size_t r = r0;
            for (; r + k <= r1; r += k) {
                const double* p = data + r * m;
                for (std::size_t q = 0; q < W; ++q) {
                    double v = p[q];
                    pmn[q] = nanmin_op(pmn[q], v);
                    pmx[q] = nanmax_op(pmx[q], v);
                }
            }
            std::vector<double>& mn = tmin[t];
            std::vector<double>& mx = tmax[t];
            for (std::size_t b = 0; b < k; ++b)
                for (std::size_t j = 0; j < m; ++j) {
                    mn[j] = nanmin_op(mn[j], pmn[b * m + j]);
                    mx[j] = nanmax_op(mx[j], pmx[b * m + j]);
                }
            for (; r < r1; ++r) {
                const double* p = data + r * m;
                for (std::size_t j = 0; j < m; ++j) {
                    mn[j] = nanmin_op(mn[j], p[j]);
                    mx[j] = nanmax_op(mx[j], p[j]);
                }
            }
        };

        if (T == 1) reduce_worker(0);
        else {
            std::vector<std::thread> th;
            for (int t = 0; t < T; ++t) th.emplace_back(reduce_worker, t);
            for (auto& x : th) x.join();
        }

        std::vector<double> dmin(m, qnan), dmax(m, qnan);
        for (int t = 0; t < T; ++t)
            for (std::size_t j = 0; j < m; ++j) {
                dmin[j] = nanmin_op(dmin[j], tmin[t][j]);
                dmax[j] = nanmax_op(dmax[j], tmax[t][j]);
            }

        const double INF = std::numeric_limits<double>::infinity();
        for (std::size_t j = 0; j < m; ++j) {
            if (dmin[j] == -INF || dmax[j] == INF || dmin[j] == INF || dmax[j] == -INF) {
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
        std::vector<double> scW(W), mnW(W);
        for (std::size_t q = 0; q < W; ++q) {
            scW[q] = scale[q % m];
            mnW[q] = mins[q % m];
        }

        auto trans_worker = [&](int t) {
            std::size_t r0, r1;
            rows_of(t, r0, r1);
            const double* s = scW.data();
            const double* a = mnW.data();
            std::size_t r = r0;
            for (; r + k <= r1; r += k) {
                double* p = data + r * m;
                for (std::size_t q = 0; q < W; ++q) {
                    double tt = p[q] * s[q];
                    p[q] = tt + a[q];
                }
            }
            for (; r < r1; ++r) {
                double* p = data + r * m;
                for (std::size_t j = 0; j < m; ++j) {
                    double tt = p[j] * s[j];
                    p[j] = tt + a[j];
                }
            }
        };

        if (T == 1) trans_worker(0);
        else {
            std::vector<std::thread> th;
            for (int t = 0; t < T; ++t) th.emplace_back(trans_worker, t);
            for (auto& x : th) x.join();
        }

        npy::save<double>(out_dir + "/out_0.npy", X);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```