The program below gives the same results as the original and rejects the same inputs. The changes:

- **One sort per column.** Each column is copied into a column-major buffer and sorted once. The trimmed mean and the median both come from that sorted copy. The trimmed mean is still summed over the sorted values in the same order, so it matches exactly.
- **Selection for the MAD.** The median of the deviations uses `std::nth_element` instead of a full sort. The even-length case takes the maximum of the lower part, so the two middle values and their sum are identical.
- **Same-order fallback mean.** The fallback mean of the deviations is only needed when the MAD is zero. In that case the deviations are recomputed in their original order and summed the same way as before.
- **Threads.**
  - Threads split the transpose, the per-column statistics (when there are at least as many columns as threads) and the final clipped-z pass.
  - With few columns, each column's sort is split into chunks that are sorted in parallel and then merged.
  - The thread count comes from `OMP_NUM_THREADS`, or `std::thread::hardware_concurrency()` if it is not set.
- **Checks.** The input checks and their messages are unchanged.

```cpp
#include "npy.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <cstdint>
#include <thread>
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

static int g_threads = 1;

template <class F>
static void parallel_for(int nt, size_t count, F f) {
    if (nt <= 1 || count < 2) { f((size_t)0, count); return; }
    size_t t = std::min((size_t)nt, count);
    std::vector<std::thread> th;
    size_t chunk = (count + t - 1) / t;
    for (size_t k = 0; k < t; k++) {
        size_t b = k * chunk, e = std::min(count, b + chunk);
        if (b >= e) break;
        th.emplace_back([=]() { f(b, e); });
    }
    for (auto& x : th) x.join();
}

static void parallel_sort(double* a, size_t n, int nt, std::vector<double>& buf) {
    if (nt <= 1 || n < 50000) { std::sort(a, a + n); return; }
    size_t p = std::min((size_t)nt, n / 10000);
    if (p < 2) { std::sort(a, a + n); return; }
    std::vector<size_t> bounds(p + 1);
    for (size_t k = 0; k <= p; k++) bounds[k] = n * k / p;
    {
        std::vector<std::thread> th;
        for (size_t k = 0; k < p; k++)
            th.emplace_back([=]() { std::sort(a + bounds[k], a + bounds[k + 1]); });
        for (auto& x : th) x.join();
    }
    buf.resize(n);
    double* src = a;
    double* dst = buf.data();
    while (bounds.size() > 2) {
        std::vector<size_t> nb;
        std::vector<std::thread> th;
        size_t segs = bounds.size() - 1;
        for (size_t k = 0; k < segs; k += 2) {
            if (k + 1 < segs) {
                size_t b0 = bounds[k], b1 = bounds[k + 1], b2 = bounds[k + 2];
                th.emplace_back([=]() { std::merge(src + b0, src + b1, src + b1, src + b2, dst + b0); });
                nb.push_back(b0);
            } else {
                size_t b0 = bounds[k], b1 = bounds[k + 1];
                th.emplace_back([=]() { std::copy(src + b0, src + b1, dst + b0); });
                nb.push_back(b0);
            }
        }
        nb.push_back(n);
        for (auto& x : th) x.join();
        bounds.swap(nb);
        std::swap(src, dst);
    }
    if (src != a) std::copy(src, src + n, a);
}

static void column_stats(const double* col, double* s, size_t nn, int nt,
                         double& c_out, double& s_out) {
    std::int64_t n = (std::int64_t)nn;
    std::vector<double> buf;
    std::copy(col, col + nn, s);
    parallel_sort(s, nn, nt, buf);
    std::int64_t idx = n / 2;
    double med = (n % 2 == 1) ? s[idx] : (s[idx - 1] + s[idx]) / 2.0;
    std::int64_t k = n / 8;
    double c;
    if (n - 2 * k < 4) c = med;
    else c = pairwise_sum(s + k, n - 2 * k) / (double)(n - 2 * k);
    // dev into s (sorted copy no longer needed)
    double* dev = s;
    for (std::int64_t i = 0; i < n; i++) dev[i] = std::fabs(col[i] - med);
    std::nth_element(dev, dev + idx, dev + n);
    double mad;
    if (n % 2 == 1) mad = dev[idx];
    else {
        double hi = dev[idx];
        double lo = *std::max_element(dev, dev + idx);
        mad = (lo + hi) / 2.0;
    }
    double sp;
    if (mad > 0) sp = 1.4826 * mad;
    else {
        for (std::int64_t i = 0; i < n; i++) dev[i] = std::fabs(col[i] - med);
        double md = pairwise_sum(dev, n) / (double)n;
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
    {
        const char* e = std::getenv("OMP_NUM_THREADS");
        int t = 0;
        if (e) t = std::atoi(e);
        if (t <= 0) t = (int)std::thread::hardware_concurrency();
        if (t <= 0) t = 1;
        g_threads = t;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n";
            return 1;
        }
        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isfinite(X.data[i])) {
                std::cerr << "normalise does not accept NaN or infinite values\n";
                return 1;
            }
        }
        size_t n = X.shape[0], m = X.shape[1];
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        const double* xd = X.data.data();
        double* od = out.data.data();
        size_t total = n * m;
        int nt = g_threads;
        if (total < 100000) nt = 1;

        if (m > 0) {
            std::vector<double> T(total), S(total);
            double* Td = T.data();
            // transpose
            parallel_for(nt, n, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; i++) {
                    const double* row = xd + i * m;
                    for (size_t j = 0; j < m; j++) Td[j * n + i] = row[j];
                }
            });
            std::vector<double> cv(m), sv(m);
            if ((size_t)nt <= m) {
                parallel_for(nt, m, [&](size_t b, size_t e) {
                    for (size_t j = b; j < e; j++)
                        column_stats(Td + j * n, S.data() + j * n, n, 1, cv[j], sv[j]);
                });
            } else {
                int per = nt / (int)m;
                if (per < 1) per = 1;
                parallel_for((int)m, m, [&](size_t b, size_t e) {
                    for (size_t j = b; j < e; j++)
                        column_stats(Td + j * n, S.data() + j * n, n, per, cv[j], sv[j]);
                });
            }
            const double clip = 4.0;
            parallel_for(nt, n, [&](size_t b, size_t e) {
                for (size_t i = b; i < e; i++) {
                    const double* row = xd + i * m;
                    double* orow = od + i * m;
                    for (size_t j = 0; j < m; j++) {
                        double z = (row[j] - cv[j]) / sv[j];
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
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```