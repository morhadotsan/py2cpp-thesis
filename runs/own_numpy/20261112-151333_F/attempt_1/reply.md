```cpp
#include "npy.hpp"
#include <cblas.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <thread>
#include <algorithm>
#include <limits>

static int g_threads = 1;

template <class F>
static void par_for(std::int64_t n, std::int64_t min_per_thread, F f) {
    int nt = g_threads;
    if (min_per_thread < 1) min_per_thread = 1;
    std::int64_t maxt = n / min_per_thread;
    if (maxt < nt) nt = (int)std::max<std::int64_t>(1, maxt);
    if (nt <= 1) { f((std::int64_t)0, n, 0); return; }
    std::vector<std::thread> th;
    std::int64_t chunk = (n + nt - 1) / nt;
    int used = 0;
    for (int t = 0; t < nt; t++) {
        std::int64_t b = t * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        used++;
        th.emplace_back([=, &f]() { f(b, e, t); });
    }
    for (auto& t : th) t.join();
}

static int num_used(std::int64_t n, std::int64_t min_per_thread) {
    int nt = g_threads;
    std::int64_t maxt = n / min_per_thread;
    if (maxt < nt) nt = (int)std::max<std::int64_t>(1, maxt);
    return nt;
}

// Exact same summation order as the original per output: sum = 0; sum += x[i+j]*k for j ascending.
static void direct_ma(const double* x, double* out, std::int64_t b, std::int64_t e, std::int64_t window, double k) {
    const std::int64_t B = 2048;
    for (std::int64_t i0 = b; i0 < e; i0 += B) {
        std::int64_t i1 = std::min(e, i0 + B);
        double* o = out;
        for (std::int64_t i = i0; i < i1; i++) o[i] = 0.0;
        for (std::int64_t j = 0; j < window; j++) {
            const double* xj = x + j;
            for (std::int64_t i = i0; i < i1; i++) o[i] += xj[i] * k;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: prog <in_dir> <out_dir>\n");
        return 1;
    }
    {
        const char* s = std::getenv("OMP_NUM_THREADS");
        int t = 0;
        if (s) t = std::atoi(s);
        if (t <= 0) t = (int)std::thread::hardware_concurrency();
        if (t <= 0) t = 1;
        g_threads = t;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (x.ndim() != 1) throw std::runtime_error("x must be 1-d");
        if (wa.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = wa.data[0];
        std::int64_t n = (std::int64_t)x.size();

        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum which has no identity");
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");

        const double* xd = x.data.data();
        const std::int64_t MINP = 1 << 15;

        // ---- softmax: max (NaN-propagating), also finite / max-abs info ----
        int nt = num_used(n, MINP);
        std::vector<double> tmax(nt, -std::numeric_limits<double>::infinity());
        std::vector<int> tnan(nt, 0);
        std::vector<int> tnonfin(nt, 0);
        std::vector<double> tabs(nt, 0.0);
        par_for(n, MINP, [&](std::int64_t b, std::int64_t e, int t) {
            double m = xd[b];
            bool hasnan = false;
            double ma = 0.0;
            bool nonfin = false;
            for (std::int64_t i = b; i < e; i++) {
                double v = xd[i];
                if (v != v) { hasnan = true; nonfin = true; continue; }
                if (v > m || m != m) m = v;
                double a = std::fabs(v);
                if (a > ma) ma = a;
            }
            for (std::int64_t i = b; i < e && !nonfin; i++) if (std::isinf(xd[i])) nonfin = true;
            tmax[t] = m; tnan[t] = hasnan; tabs[t] = ma; tnonfin[t] = nonfin;
        });
        bool anynan = false, anynonfin = false;
        double mx = -std::numeric_limits<double>::infinity();
        double maxabs = 0.0;
        for (int t = 0; t < nt; t++) {
            if (tnan[t]) anynan = true;
            if (tnonfin[t]) anynonfin = true;
            if (tmax[t] > mx) mx = tmax[t];
            if (tabs[t] > maxabs) maxabs = tabs[t];
        }
        if (anynan) mx = std::numeric_limits<double>::quiet_NaN();

        npy::Array<double> out0;
        out0.shape = {(std::size_t)n};
        out0.data.resize(n);
        double* o0 = out0.data.data();
        std::vector<double> tsum(nt, 0.0);
        par_for(n, MINP, [&](std::int64_t b, std::int64_t e, int t) {
            double acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            std::int64_t i = b;
            for (; i + 8 <= e; i += 8) {
                for (int q = 0; q < 8; q++) {
                    double ev = std::exp(xd[i + q] - mx);
                    o0[i + q] = ev;
                    acc[q] += ev;
                }
            }
            double s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
            for (; i < e; i++) { double ev = std::exp(xd[i] - mx); o0[i] = ev; s += ev; }
            tsum[t] = s;
        });
        double s = 0.0;
        for (int t = 0; t < nt; t++) s += tsum[t];
        par_for(n, MINP, [&](std::int64_t b, std::int64_t e, int) {
            for (std::int64_t i = b; i < e; i++) o0[i] = o0[i] / s;
        });

        // ---- moving average ----
        double k = 1.0 / (double)window;
        npy::Array<double> out1;
        if (window <= n) {
            std::int64_t len = n - window + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            double* o1 = out1.data.data();
            bool sliding = window > 32 && !anynonfin && maxabs < 1e300;
            if (!sliding) {
                std::int64_t minp = std::max<std::int64_t>(1, MINP / std::max<std::int64_t>(1, window));
                if (minp < 256) minp = 256;
                par_for(len, minp, [&](std::int64_t b, std::int64_t e, int) {
                    direct_ma(xd, o1, b, e, window, k);
                });
            } else {
                std::int64_t minp = std::max<std::int64_t>(MINP, 4 * window);
                par_for(len, minp, [&](std::int64_t b, std::int64_t e, int) {
                    double hi = 0.0, lo = 0.0;
                    auto add = [&](double v) {
                        double t2 = hi + v;
                        double bp = t2 - hi;
                        double er = (hi - (t2 - bp)) + (v - bp);
                        lo += er;
                        double q = t2 + lo;
                        lo = lo - (q - t2);
                        hi = q;
                    };
                    for (std::int64_t j = 0; j < window; j++) add(xd[b + j] * k);
                    o1[b] = hi + lo;
                    for (std::int64_t i = b + 1; i < e; i++) {
                        add(xd[i + window - 1] * k);
                        add(-(xd[i - 1] * k));
                        o1[i] = hi + lo;
                    }
                });
            }
        } else {
            std::int64_t len = window - n + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            double sum = 0.0;
            for (std::int64_t j = 0; j < n; j++) sum += k * xd[n - 1 - j];
            double* o1 = out1.data.data();
            par_for(len, 1 << 18, [&](std::int64_t b, std::int64_t e, int) {
                for (std::int64_t i = b; i < e; i++) o1[i] = sum;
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