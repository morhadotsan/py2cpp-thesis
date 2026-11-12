```cpp
#include "npy.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <cstdint>
#include <thread>
#include <atomic>
#include <cstdlib>

static double pairwise_sum(const double* a, std::int64_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int t = 0; t < 8; t++) r[t] = a[t];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int t = 0; t < 8; t++) r[t] += a[i + t];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static int num_threads() {
    const char* e = std::getenv("OMP_NUM_THREADS");
    int t = 0;
    if (e) t = std::atoi(e);
    if (t <= 0) t = (int)std::thread::hardware_concurrency();
    if (t <= 0) t = 1;
    return t;
}

template <class F>
static void parallel_for(size_t total, int nt, F f) {
    if (total == 0) return;
    size_t T = std::min<size_t>((size_t)nt, total);
    if (T <= 1) { f(0, total); return; }
    std::vector<std::thread> th;
    size_t chunk = (total + T - 1) / T;
    for (size_t t = 0; t < T; t++) {
        size_t b = t * chunk, e = std::min(total, b + chunk);
        if (b >= e) break;
        th.emplace_back([=]() { f(b, e); });
    }
    for (auto& x : th) x.join();
}

// median of s[0..n) (s is modified)
static double median_inplace(double* s, std::int64_t n) {
    std::int64_t idx = n / 2;
    std::nth_element(s, s + idx, s + n);
    if (n % 2 == 1) {
        double res = -0.0;
        res += s[idx];
        return res / 1.0;
    } else {
        double lo = *std::max_element(s, s + idx);
        double res = -0.0;
        res += lo;
        res += s[idx];
        return res / 2.0;
    }
}

static void process_column(const double* col, std::int64_t n, double* s, double& c_out, double& s_out) {
    std::copy(col, col + n, s);
    double med = median_inplace(s, n);
    std::int64_t idx = n / 2;
    std::int64_t k = n / 8;
    double c;
    if (n - 2 * k < 4) {
        c = med;
    } else {
        if (k > 0) {
            std::nth_element(s, s + k, s + idx);
            std::int64_t hi = n - k - 1;
            if (hi > idx) std::nth_element(s + idx + 1, s + hi, s + n);
        }
        c = pairwise_sum(s + k, n - 2 * k) / (double)(n - 2 * k);
    }
    // spread
    for (std::int64_t i = 0; i < n; i++) s[i] = std::fabs(col[i] - med);
    double mad = median_inplace(s, n);
    double sp;
    if (mad > 0) sp = 1.4826 * mad;
    else {
        for (std::int64_t i = 0; i < n; i++) s[i] = std::fabs(col[i] - med);
        double md = pairwise_sum(s, n) / (double)n;
        if (md > 0) sp = 1.2533 * md;
        else sp = 1.0;
    }
    c_out = c;
    s_out = sp;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n";
            return 1;
        }
        int nt = num_threads();
        size_t n = X.shape[0], m = X.shape[1];
        const double* xd = X.data.data();
        std::vector<double> cols(n * m);
        double* cd = cols.data();
        std::atomic<bool> bad(false);
        parallel_for(n, nt, [&](size_t b, size_t e) {
            bool lb = false;
            for (size_t i = b; i < e; i++) {
                const double* row = xd + i * m;
                for (size_t j = 0; j < m; j++) {
                    double v = row[j];
                    if (!std::isfinite(v)) lb = true;
                    cd[j * n + i] = v;
                }
            }
            if (lb) bad = true;
        });
        if (bad) {
            std::cerr << "normalise does not accept NaN or infinite values\n";
            return 1;
        }
        std::vector<double> cs(m), ss(m);
        {
            size_t T = std::min<size_t>((size_t)nt, m);
            if (T < 1) T = 1;
            std::atomic<size_t> next(0);
            std::vector<std::thread> th;
            auto worker = [&]() {
                std::vector<double> buf(n);
                while (true) {
                    size_t j = next.fetch_add(1);
                    if (j >= m) break;
                    process_column(cd + j * n, (std::int64_t)n, buf.data(), cs[j], ss[j]);
                }
            };
            if (m > 0) {
                if (T == 1) worker();
                else {
                    for (size_t t = 0; t < T; t++) th.emplace_back(worker);
                    for (auto& x : th) x.join();
                }
            }
        }
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        double* od = out.data.data();
        const double clip = 4.0;
        parallel_for(n, nt, [&](size_t b, size_t e) {
            for (size_t i = b; i < e; i++) {
                const double* row = xd + i * m;
                double* orow = od + i * m;
                for (size_t j = 0; j < m; j++) {
                    double z = (row[j] - cs[j]) / ss[j];
                    double az = std::fabs(z);
                    if (az > clip) {
                        double sg = (z > 0) ? 1.0 : ((z < 0) ? -1.0 : 0.0);
                        z = sg * (clip + std::log1p(az - clip));
                    }
                    orow[j] = z;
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