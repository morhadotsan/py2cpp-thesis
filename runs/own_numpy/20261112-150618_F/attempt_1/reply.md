The main speedups:

- **Moving average:** the direct loop costs O(n·window). It is replaced by a sliding window sum that costs O(n). Each thread computes one starting window sum, then adds the entering term and subtracts the leaving term as it moves along.
- **Accuracy of the sliding sum:** the running sum uses Neumaier compensated summation, so rounding error does not build up over many steps. The terms are the same rounded products `x[j]*k` as the original, so results stay within the 1e-9 tolerance.
- **Infinities and NaNs:** plain add/subtract would give `inf - inf = NaN` when an infinity leaves the window. Instead, the counts of NaN, +inf and −inf in the window are tracked separately. The result for each window is then the same as the direct sum:
  - NaN if the window holds a NaN or both infinities;
  - ±inf if it holds only one kind of infinity;
  - otherwise the finite sum.
- **Window larger than n:** every output is the same value. It is computed once in the original order and copied.
- **Softmax:** the `exp` and division loops are split across threads. The pairwise sum and the division are unchanged, so these results are identical.
- **Error handling:** every check that rejected an input before still does, with the same messages and exit code 1.

```cpp
#include "npy.hpp"
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <string>
#include <stdexcept>
#include <thread>
#include <algorithm>

static double pairwise_sum(const double* a, std::int64_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static int num_threads() {
    const char* s = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (s) t = std::atoi(s);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <class F>
static void parallel_for(std::int64_t n, int nt, std::int64_t minChunk, F f) {
    std::int64_t maxT = std::max<std::int64_t>(1, n / minChunk);
    int T = (int)std::min<std::int64_t>(nt, maxT);
    if (T <= 1) { f(0, n); return; }
    std::vector<std::thread> th;
    std::int64_t chunk = (n + T - 1) / T;
    for (int t = 0; t < T; t++) {
        std::int64_t a = t * chunk, b = std::min(n, a + chunk);
        if (a >= b) break;
        th.emplace_back([=, &f]() { f(a, b); });
    }
    for (auto& x : th) x.join();
}

struct WinSum {
    double s = 0.0, c = 0.0;
    std::int64_t nan = 0, pinf = 0, ninf = 0;
    inline void addf(double v) {
        double t = s + v;
        if (std::fabs(s) >= std::fabs(v)) c += (s - t) + v;
        else c += (v - t) + s;
        s = t;
    }
    inline void add(double v) {
        if (std::isfinite(v)) addf(v);
        else if (std::isnan(v)) nan++;
        else if (v > 0) pinf++;
        else ninf++;
    }
    inline void sub(double v) {
        if (std::isfinite(v)) addf(-v);
        else if (std::isnan(v)) nan--;
        else if (v > 0) pinf--;
        else ninf--;
    }
    inline double value() const {
        if (nan > 0 || (pinf > 0 && ninf > 0)) return NAN;
        if (pinf > 0) return INFINITY;
        if (ninf > 0) return -INFINITY;
        return s + c;
    }
};

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: prog <in_dir> <out_dir>\n");
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (x.ndim() != 1) throw std::runtime_error("x must be 1-d");
        if (wa.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = wa.data[0];
        std::int64_t n = (std::int64_t)x.size();
        int nt = num_threads();
        const double* xd = x.data.data();

        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum which has no identity");
        double mx = xd[0];
        for (std::int64_t i = 1; i < n; i++) {
            double v = xd[i];
            if (std::isnan(mx)) break;
            if (std::isnan(v) || v > mx) mx = v;
        }
        npy::Array<double> out0;
        out0.shape = {(std::size_t)n};
        out0.data.resize(n);
        double* e = out0.data.data();
        parallel_for(n, nt, 1 << 15, [&](std::int64_t a, std::int64_t b) {
            for (std::int64_t i = a; i < b; i++) e[i] = std::exp(xd[i] - mx);
        });
        double s = e[0];
        if (n > 1) s += pairwise_sum(e + 1, n - 1);
        parallel_for(n, nt, 1 << 16, [&](std::int64_t a, std::int64_t b) {
            for (std::int64_t i = a; i < b; i++) e[i] = e[i] / s;
        });

        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");
        double k = 1.0 / (double)window;
        npy::Array<double> out1;
        if (window <= n) {
            std::int64_t len = n - window + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            double* o = out1.data.data();
            std::int64_t w = window;
            std::int64_t minChunk = std::max<std::int64_t>(1 << 15, w);
            parallel_for(len, nt, minChunk, [&](std::int64_t a, std::int64_t b) {
                WinSum ws;
                for (std::int64_t j = 0; j < w; j++) ws.add(xd[a + j] * k);
                o[a] = ws.value();
                for (std::int64_t i = a + 1; i < b; i++) {
                    ws.add(xd[i + w - 1] * k);
                    ws.sub(xd[i - 1] * k);
                    o[i] = ws.value();
                }
            });
        } else {
            std::int64_t len = window - n + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            double sum = 0.0;
            for (std::int64_t j = 0; j < n; j++) sum += k * xd[n - 1 - j];
            std::fill(out1.data.begin(), out1.data.end(), sum);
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