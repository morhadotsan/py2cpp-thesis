```cpp
#include "npy.hpp"
#include <cblas.h>
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <thread>
#include <atomic>
#include <cstdlib>

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

__attribute__((optimize("no-math-errno")))
static void to_dist(double* __restrict g, const double* __restrict xxj, double xi, size_t jb) {
    for (size_t j = 0; j < jb; j++) {
        double d = (-2.0 * g[j] + xi) + xxj[j];
        d = (d < 0.0) ? 0.0 : d;
        g[j] = std::sqrt(d);
    }
}

static double range_sum(const double* __restrict a, size_t len) {
    double r[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    size_t i = 0;
    for (; i + 8 <= len; i += 8)
        for (int k = 0; k < 8; k++) r[k] += a[i + k];
    double s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < len; i++) s += a[i];
    return s;
}

static inline double nanmin(double a, double b) {
    if (std::isnan(a) || std::isnan(b)) return std::nan("");
    return b < a ? b : a;
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage: prog in_dir out_dir");
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    npy::Array<std::int64_t> L;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
        L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
    } catch (const std::exception& e) {
        fail(std::string("load error: ") + e.what());
    }
    if (X.ndim() == 0) fail("Expected 2D array, got scalar array instead");
    if (X.ndim() == 1) fail("Expected 2D array, got 1D array instead");
    if (X.ndim() >= 3) fail("Found array with dim >= 3");
    for (size_t i = 0; i < X.data.size(); i++)
        if (!std::isfinite(X.data[i])) fail("Input X contains NaN or infinity.");
    size_t n = X.shape[0], f = X.shape[1];
    if (n < 1) fail("Found array with 0 sample(s)");
    if (f < 1) fail("Found array with 0 feature(s)");
    size_t nl = 0;
    if (L.ndim() == 1) nl = L.shape[0];
    else if (L.ndim() == 2 && L.shape[1] == 1) nl = L.shape[0];
    else fail("y should be a 1d array");
    if (nl != n) fail("Found input variables with inconsistent numbers of samples");
    std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<long> lab(n);
    for (size_t i = 0; i < n; i++)
        lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
    size_t K = uniq.size();
    std::vector<long> freqi(K, 0);
    for (size_t i = 0; i < n; i++) freqi[lab[i]]++;
    if (!(1 < K && K < n)) fail("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");

    // sort by label (counting sort)
    std::vector<size_t> cstart(K + 1, 0);
    for (size_t k = 0; k < K; k++) cstart[k + 1] = cstart[k] + freqi[k];
    std::vector<size_t> ord(n), pos(cstart.begin(), cstart.end() - 1);
    for (size_t i = 0; i < n; i++) ord[pos[lab[i]]++] = i;
    std::vector<double> Xs(n * f), XXs(n);
    std::vector<long> cl(n);
    for (size_t s = 0; s < n; s++) {
        size_t o = ord[s];
        const double* src = &X.data[o * f];
        double* dst = &Xs[s * f];
        double sum = 0.0;
        for (size_t k = 0; k < f; k++) { dst[k] = src[k]; sum += src[k] * src[k]; }
        XXs[s] = sum;
        cl[s] = lab[o];
    }

    std::vector<double> intra(n), inter(n);

    int nt = 0;
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env) nt = std::atoi(env);
    if (nt <= 0) nt = (int)std::thread::hardware_concurrency();
    if (nt <= 0) nt = 1;
    openblas_set_num_threads(1);

    const size_t RB = 64, CB = 512;
    size_t nblocks = (n + RB - 1) / RB;
    if ((size_t)nt > nblocks) nt = (int)nblocks;
    std::atomic<size_t> next(0);
    const double INF = std::numeric_limits<double>::infinity();

    auto worker = [&]() {
        std::vector<double> G(RB * CB);
        std::vector<double> cur(RB), mn(RB), ia(RB);
        while (true) {
            size_t b = next.fetch_add(1);
            size_t i0 = b * RB;
            if (i0 >= n) break;
            size_t m = std::min(RB, n - i0);
            for (size_t r = 0; r < m; r++) { cur[r] = 0.0; mn[r] = INF; ia[r] = 0.0; }
            for (size_t j0 = 0; j0 < n; j0 += CB) {
                size_t jb = std::min(CB, n - j0);
                size_t j1 = j0 + jb;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)m, (int)jb, (int)f,
                            1.0, &Xs[i0 * f], (int)f, &Xs[j0 * f], (int)f, 0.0, G.data(), (int)CB);
                for (size_t r = 0; r < m; r++) {
                    size_t i = i0 + r;
                    double* g = &G[r * CB];
                    to_dist(g, &XXs[j0], XXs[i], jb);
                    if (i >= j0 && i < j1) g[i - j0] = 0.0;
                    long ci = cl[i];
                    size_t c = (size_t)cl[j0];
                    while (c < K && cstart[c] < j1) {
                        size_t s = std::max(cstart[c], j0);
                        size_t e = std::min(cstart[c + 1], j1);
                        cur[r] += range_sum(g + (s - j0), e - s);
                        if (e == cstart[c + 1]) {
                            if ((long)c == ci) {
                                ia[r] = cur[r];
                                mn[r] = nanmin(mn[r], INF);
                            } else {
                                mn[r] = nanmin(mn[r], cur[r] / (double)freqi[c]);
                            }
                            cur[r] = 0.0;
                        }
                        c++;
                    }
                }
            }
            for (size_t r = 0; r < m; r++) {
                size_t o = ord[i0 + r];
                intra[o] = ia[r];
                inter[o] = mn[r];
            }
        }
    };
    std::vector<std::thread> th;
    for (int t = 1; t < nt; t++) th.emplace_back(worker);
    worker();
    for (auto& t : th) t.join();

    std::vector<double> sil(n);
    for (size_t i = 0; i < n; i++) {
        double denom = (double)(freqi[lab[i]] - 1);
        double a = intra[i] / denom;
        double b = inter[i];
        double s = b - a;
        double mm;
        if (std::isnan(a) || std::isnan(b)) mm = std::nan("");
        else mm = std::max(a, b);
        s /= mm;
        if (std::isnan(s)) s = 0.0;
        else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
        sil[i] = s;
    }
    double total = pairwise_sum(sil.data(), (long)n);
    double mean = total / (double)n;
    try {
        npy::save_scalar<double>(out_dir + "/out_0.npy", mean);
    } catch (const std::exception& e) {
        fail(std::string("save error: ") + e.what());
    }
    return 0;
}
```