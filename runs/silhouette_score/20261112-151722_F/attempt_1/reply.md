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
    std::vector<double> freqs(K, 0.0);
    std::vector<long> freqi(K, 0);
    for (size_t i = 0; i < n; i++) freqi[lab[i]]++;
    for (size_t k = 0; k < K; k++) freqs[k] = (double)freqi[k];
    if (!(1 < K && K < n)) fail("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");

    // permute points so clusters are contiguous
    std::vector<size_t> start(K + 1, 0);
    for (size_t k = 0; k < K; k++) start[k + 1] = start[k] + freqi[k];
    std::vector<size_t> perm(n);  // perm[p] = original index
    {
        std::vector<size_t> pos(start.begin(), start.end() - 1);
        for (size_t i = 0; i < n; i++) perm[pos[lab[i]]++] = i;
    }
    std::vector<double> Xp(n * f);
    std::vector<long> labp(n);
    std::vector<double> XX(n);
    for (size_t p = 0; p < n; p++) {
        size_t i = perm[p];
        const double* src = X.data.data() + i * f;
        double* dst = Xp.data() + p * f;
        double s = 0.0;
        for (size_t k = 0; k < f; k++) { dst[k] = src[k]; s += src[k] * src[k]; }
        XX[p] = s;
        labp[p] = lab[i];
    }

    openblas_set_num_threads(1);
    int T = 0;
    if (const char* e = std::getenv("OMP_NUM_THREADS")) T = std::atoi(e);
    if (T <= 0) T = (int)std::thread::hardware_concurrency();
    if (T <= 0) T = 1;

    const size_t BM = 64, CN = 1024;
    size_t nblocks = (n + BM - 1) / BM;
    if ((size_t)T > nblocks) T = (int)nblocks;

    std::vector<double> sil(n);
    std::atomic<size_t> next(0);
    const double INF = std::numeric_limits<double>::infinity();

    auto worker = [&]() {
        std::vector<double> G(BM * CN);
        std::vector<double> tmp(CN);
        std::vector<double> cdB(BM * K);
        for (;;) {
            size_t b = next.fetch_add(1);
            if (b >= nblocks) break;
            size_t i0 = b * BM, i1 = std::min(n, i0 + BM), bm = i1 - i0;
            std::fill(cdB.begin(), cdB.begin() + bm * K, 0.0);
            for (size_t j0 = 0; j0 < n; j0 += CN) {
                size_t j1 = std::min(n, j0 + CN), cn = j1 - j0;
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)bm, (int)cn, (int)f,
                            1.0, Xp.data() + i0 * f, (int)f, Xp.data() + j0 * f, (int)f,
                            0.0, G.data(), (int)cn);
                for (size_t r = 0; r < bm; r++) {
                    size_t i = i0 + r;
                    const double* g = G.data() + r * cn;
                    double xi = XX[i];
                    const double* xj = XX.data() + j0;
                    double* t = tmp.data();
                    for (size_t c = 0; c < cn; c++) {
                        double d = -2.0 * g[c];
                        d += xi;
                        d += xj[c];
                        d = (d >= 0.0) ? d : (d != d ? d : 0.0);
                        t[c] = d;
                    }
                    if (i >= j0 && i < j1) t[i - j0] = 0.0;
                    for (size_t c = 0; c < cn; c++) t[c] = std::sqrt(t[c]);
                    double* cd = cdB.data() + r * K;
                    size_t pos = j0;
                    long k = labp[j0];
                    while (pos < j1) {
                        size_t end = std::min(start[k + 1], j1);
                        double s = 0.0;
                        for (size_t c = pos - j0; c < end - j0; c++) s += t[c];
                        cd[k] += s;
                        pos = end;
                        k++;
                    }
                }
            }
            for (size_t r = 0; r < bm; r++) {
                size_t i = i0 + r;
                double* cd = cdB.data() + r * K;
                long li = labp[i];
                double intra = cd[li];
                cd[li] = INF;
                double mn = INF;
                bool first = true;
                for (size_t k = 0; k < K; k++) {
                    double v = cd[k] / freqs[k];
                    if (first) { mn = v; first = false; }
                    else if (std::isnan(mn) || std::isnan(v)) mn = std::nan("");
                    else if (v < mn) mn = v;
                }
                double denom = (double)(freqi[li] - 1);
                double a = intra / denom;
                double bb = mn;
                double s = bb - a;
                double m;
                if (std::isnan(a) || std::isnan(bb)) m = std::nan("");
                else m = std::max(a, bb);
                s /= m;
                if (std::isnan(s)) s = 0.0;
                else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
                sil[perm[i]] = s;
            }
        }
    };
    if (T <= 1) worker();
    else {
        std::vector<std::thread> th;
        for (int t = 0; t < T; t++) th.emplace_back(worker);
        for (auto& t : th) t.join();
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