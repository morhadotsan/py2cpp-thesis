The rewrite keeps every input check in the original order and computes the moving average in O(n) instead of O(n·window).

- **Moving average:** each output is a sliding window sum of `x[j]*k`, using the same rounded products as the original. The running sum is kept in compensated double-double form, so error does not build up over millions of steps.
- **Fallback:** if `x` holds any NaN or infinity, or a sliding result is not finite, it uses the original direct summation instead. The sliding subtraction would turn an infinity into NaN.
- **Window longer than `x`:** every output is the same value, so it is computed once and copied.
- **Softmax:** the max (with the NaN rule), the exponentials, the sum and the division each run in parallel. The original divided by the pairwise sum, and this one by the sum of per-thread partial sums. That changes the result only by a different order of additions.
- **Threads:** the count comes from `OMP_NUM_THREADS`, or from the hardware if it is not set. Small inputs run on a single thread.

```cpp
#include "npy.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <thread>
#include <algorithm>

static int g_threads = 1;

static int get_threads() {
    const char* s = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (s) t = std::atoi(s);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <class F>
static void parallel_for(std::int64_t n, std::int64_t min_per_thread, F f) {
    int T = g_threads;
    if (n <= 0) return;
    std::int64_t maxT = std::max<std::int64_t>(1, n / std::max<std::int64_t>(1, min_per_thread));
    if (T > maxT) T = (int)maxT;
    if (T <= 1) { f(0, (std::int64_t)0, n); return; }
    std::vector<std::thread> th;
    std::int64_t chunk = (n + T - 1) / T;
    int used = 0;
    for (int t = 0; t < T; t++) {
        std::int64_t a = t * chunk, b = std::min(n, a + chunk);
        if (a >= b) break;
        used++;
        if (t == 0) continue;
        th.emplace_back([=, &f]() { f(t, a, b); });
    }
    f(0, (std::int64_t)0, std::min(n, chunk));
    for (auto& x : th) x.join();
    (void)used;
}

static inline void two_sum(double a, double b, double& s, double& e) {
    s = a + b;
    double bb = s - a;
    e = (a - (s - bb)) + (b - bb);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: prog <in_dir> <out_dir>\n");
        return 1;
    }
    g_threads = get_threads();
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (x.ndim() != 1) throw std::runtime_error("x must be 1-d");
        if (wa.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = wa.data[0];
        std::int64_t n = (std::int64_t)x.size();

        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum which has no identity");
        const double* xd = x.data.data();
        const int TMAX = std::max(1, g_threads);
        const std::int64_t MINW = 1 << 15;

        // max + nan + finite flags
        std::vector<double> pmax(TMAX, -INFINITY);
        std::vector<char> pnan(TMAX, 0), pnonfin(TMAX, 0);
        parallel_for(n, MINW, [&](int t, std::int64_t a, std::int64_t b) {
            double m = -INFINITY;
            bool nan = false, nonfin = false;
            for (std::int64_t i = a; i < b; i++) {
                double v = xd[i];
                if (!std::isfinite(v)) { nonfin = true; if (std::isnan(v)) nan = true; }
                m = v > m ? v : m;
            }
            pmax[t] = m; pnan[t] = nan; pnonfin[t] = nonfin;
        });
        double mx = -INFINITY;
        bool anynan = false, anynonfin = false;
        for (int t = 0; t < TMAX; t++) {
            if (pmax[t] > mx) mx = pmax[t];
            if (pnan[t]) anynan = true;
            if (pnonfin[t]) anynonfin = true;
        }
        if (anynan) mx = NAN;

        npy::Array<double> out0;
        out0.shape = {(std::size_t)n};
        out0.data.resize(n);
        double* o0 = out0.data.data();
        std::vector<double> psum(TMAX, 0.0);
        parallel_for(n, MINW, [&](int t, std::int64_t a, std::int64_t b) {
            double s = 0.0;
            for (std::int64_t i = a; i < b; i++) { double e = std::exp(xd[i] - mx); o0[i] = e; s += e; }
            psum[t] = s;
        });
        double s = 0.0;
        for (int t = 0; t < TMAX; t++) s += psum[t];
        parallel_for(n, MINW, [&](int, std::int64_t a, std::int64_t b) {
            for (std::int64_t i = a; i < b; i++) o0[i] = o0[i] / s;
        });

        // moving average
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");
        double k = 1.0 / (double)window;
        npy::Array<double> out1;
        if (window <= n) {
            std::int64_t len = n - window + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            double* o1 = out1.data.data();
            const std::int64_t w = window;
            auto naive = [&]() {
                parallel_for(len, std::max<std::int64_t>(1, MINW / std::max<std::int64_t>(1, w)),
                             [&](int, std::int64_t a, std::int64_t b) {
                    for (std::int64_t i = a; i < b; i++) {
                        double sum = 0.0;
                        for (std::int64_t j = 0; j < w; j++) sum += xd[i + j] * k;
                        o1[i] = sum;
                    }
                });
            };
            if (anynonfin) {
                naive();
            } else {
                std::vector<char> bad(TMAX, 0);
                std::int64_t minper = std::max<std::int64_t>(MINW, 4 * w);
                parallel_for(len, minper, [&](int t, std::int64_t a, std::int64_t b) {
                    double hi = 0.0, lo = 0.0, sv, ev;
                    for (std::int64_t j = 0; j < w; j++) {
                        two_sum(hi, xd[a + j] * k, sv, ev);
                        hi = sv; lo += ev;
                    }
                    two_sum(hi, lo, hi, lo);
                    bool bd = false;
                    double r = hi + lo;
                    if (!std::isfinite(r)) bd = true;
                    o1[a] = r;
                    for (std::int64_t i = a + 1; i < b; i++) {
                        two_sum(hi, xd[i + w - 1] * k, sv, ev);
                        hi = sv; lo += ev;
                        two_sum(hi, -(xd[i - 1] * k), sv, ev);
                        hi = sv; lo += ev;
                        two_sum(hi, lo, hi, lo);
                        r = hi + lo;
                        if (!std::isfinite(r)) bd = true;
                        o1[i] = r;
                    }
                    bad[t] = bd;
                });
                bool anybad = false;
                for (int t = 0; t < TMAX; t++) if (bad[t]) anybad = true;
                if (anybad) naive();
            }
        } else {
            std::int64_t len = window - n + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            double sum = 0.0;
            for (std::int64_t j = 0; j < n; j++) sum += k * xd[n - 1 - j];
            double* o1 = out1.data.data();
            parallel_for(len, MINW, [&](int, std::int64_t a, std::int64_t b) {
                for (std::int64_t i = a; i < b; i++) o1[i] = sum;
            });
        }

        npy::save(out_dir + "/out_0.npy", out0);
        npy::save(out_dir + "/out_1.npy", out1);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        return 1;
    }
    return 0;
}
```