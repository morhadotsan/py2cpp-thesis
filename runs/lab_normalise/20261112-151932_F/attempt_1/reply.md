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

static double mean_of(const double* a, std::int64_t n) {
    return pairwise_sum(a, n) / (double)n;
}

static void psort(std::vector<double>& v, int T) {
    size_t n = v.size();
    if (T <= 1 || n < 50000) { std::sort(v.begin(), v.end()); return; }
    int P = T;
    std::vector<size_t> b(P + 1);
    for (int i = 0; i <= P; i++) b[i] = n * (size_t)i / P;
    {
        std::vector<std::thread> th;
        for (int i = 0; i < P; i++)
            th.emplace_back([&, i] { std::sort(v.begin() + b[i], v.begin() + b[i + 1]); });
        for (auto& t : th) t.join();
    }
    std::vector<double> tmp(n);
    while (b.size() > 2) {
        size_t runs = b.size() - 1;
        std::vector<size_t> nb;
        std::vector<std::thread> th;
        for (size_t r = 0; r < runs; r += 2) {
            nb.push_back(b[r]);
            if (r + 1 < runs) {
                size_t lo = b[r], mid = b[r + 1], hi = b[r + 2];
                th.emplace_back([&, lo, mid, hi] {
                    std::merge(v.begin() + lo, v.begin() + mid, v.begin() + mid, v.begin() + hi, tmp.begin() + lo);
                });
            } else {
                size_t lo = b[r], hi = b[r + 1];
                th.emplace_back([&, lo, hi] {
                    std::copy(v.begin() + lo, v.begin() + hi, tmp.begin() + lo);
                });
            }
        }
        nb.push_back(n);
        for (auto& t : th) t.join();
        v.swap(tmp);
        b = nb;
    }
}

static double median_sorted(const std::vector<double>& s) {
    std::int64_t sz = (std::int64_t)s.size();
    std::int64_t idx = sz / 2;
    if (sz % 2 == 1) return mean_of(&s[idx], 1);
    return mean_of(&s[idx - 1], 2);
}

static double median_select(std::vector<double>& v) {
    std::int64_t sz = (std::int64_t)v.size();
    std::int64_t idx = sz / 2;
    std::nth_element(v.begin(), v.begin() + idx, v.end());
    double hi = v[idx];
    if (sz % 2 == 1) return mean_of(&hi, 1);
    double lo = *std::max_element(v.begin(), v.begin() + idx);
    double pr[2] = {lo, hi};
    return mean_of(pr, 2);
}

static void col_stats(const std::vector<double>& col, int T, double& c, double& s) {
    std::int64_t n = (std::int64_t)col.size();
    std::vector<double> srt = col;
    psort(srt, T);
    std::int64_t k = n / 8;
    double med = median_sorted(srt);
    if (n - 2 * k < 4) c = med;
    else c = mean_of(&srt[k], n - 2 * k);
    // reuse srt buffer for deviations (original order)
    std::vector<double>& dev = srt;
    for (std::int64_t i = 0; i < n; i++) dev[i] = std::fabs(col[i] - med);
    double mad = median_select(dev);
    if (mad > 0) { s = 1.4826 * mad; return; }
    double md = mean_of(dev.data(), n);
    if (md > 0) { s = 1.2533 * md; return; }
    s = 1.0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        int T = 0;
        const char* env = std::getenv("OMP_NUM_THREADS");
        if (env) T = std::atoi(env);
        if (T <= 0) T = (int)std::thread::hardware_concurrency();
        if (T <= 0) T = 1;

        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n";
            return 1;
        }
        size_t total = X.size();
        {
            std::atomic<bool> bad(false);
            int TT = (total < 100000) ? 1 : T;
            std::vector<std::thread> th;
            for (int t = 0; t < TT; t++) {
                th.emplace_back([&, t] {
                    size_t lo = total * t / TT, hi = total * (t + 1) / TT;
                    bool b = false;
                    for (size_t i = lo; i < hi; i++) b |= !std::isfinite(X.data[i]);
                    if (b) bad = true;
                });
            }
            for (auto& x : th) x.join();
            if (bad) {
                std::cerr << "normalise does not accept NaN or infinite values\n";
                return 1;
            }
        }
        size_t n = X.shape[0], m = X.shape[1];
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        std::vector<double> C(m), S(m);

        if (m > 0) {
            if ((size_t)T <= 1 || m >= (size_t)T || n < 100000) {
                std::atomic<size_t> next(0);
                int TT = (int)std::min<size_t>((size_t)T, m);
                if (n * m < 20000) TT = 1;
                std::vector<std::thread> th;
                for (int t = 0; t < TT; t++) {
                    th.emplace_back([&] {
                        std::vector<double> col(n);
                        while (true) {
                            size_t j = next.fetch_add(1);
                            if (j >= m) break;
                            for (size_t i = 0; i < n; i++) col[i] = X.data[i * m + j];
                            col_stats(col, 1, C[j], S[j]);
                        }
                    });
                }
                for (auto& x : th) x.join();
            } else {
                std::vector<double> col(n);
                for (size_t j = 0; j < m; j++) {
                    for (size_t i = 0; i < n; i++) col[i] = X.data[i * m + j];
                    col_stats(col, T, C[j], S[j]);
                }
            }
        }

        const double clip = 4.0;
        {
            int TT = (total < 100000) ? 1 : T;
            std::vector<std::thread> th;
            for (int t = 0; t < TT; t++) {
                th.emplace_back([&, t] {
                    size_t lo = n * t / TT, hi = n * (t + 1) / TT;
                    for (size_t i = lo; i < hi; i++) {
                        const double* xr = &X.data[i * m];
                        double* orow = &out.data[i * m];
                        for (size_t j = 0; j < m; j++) {
                            double z = (xr[j] - C[j]) / S[j];
                            double az = std::fabs(z);
                            if (az > clip) {
                                double sg = (z > 0) ? 1.0 : ((z < 0) ? -1.0 : 0.0);
                                z = sg * (clip + std::log1p(az - clip));
                            }
                            orow[j] = z;
                        }
                    }
                });
            }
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