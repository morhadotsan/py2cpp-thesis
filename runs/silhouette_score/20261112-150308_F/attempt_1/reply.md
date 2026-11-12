```cpp
#include "npy.hpp"
#include <cblas.h>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>
#include <thread>
#include <atomic>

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

    // permute rows by label (counting sort, stable)
    std::vector<size_t> start(K + 1, 0);
    for (size_t k = 0; k < K; k++) start[k + 1] = start[k] + freqi[k];
    std::vector<size_t> perm(n);
    {
        std::vector<size_t> pos(start.begin(), start.end() - 1);
        for (size_t i = 0; i < n; i++) perm[pos[lab[i]]++] = i;
    }
    std::vector<double> Xp(n * f);
    std::vector<long> labp(n);
    std::vector<double> XXp(n);
    for (size_t p = 0; p < n; p++) {
        const double* src = &X.data[perm[p] * f];
        double* dst = &Xp[p * f];
        double s = 0.0;
        for (size_t k = 0; k < f; k++) { dst[k] = src[k]; s += src[k] * src[k]; }
        XXp[p] = s;
        labp[p] = lab[perm[p]];
    }

    std::vector<double> intra(n), inter(n);

    const size_t BR = 64, BC = 1024;
    size_t nblocks = (n + BR - 1) / BR;
    int T = 0;
    const char* env = std::getenv("OMP_NUM_THREADS");
    if (env) T = std::atoi(env);
    if (T <= 0) T = (int)std::thread::hardware_concurrency();
    if (T <= 0) T = 1;
    if ((size_t)T > nblocks) T = (int)nblocks;
    openblas_set_num_threads(1);

    std::atomic<size_t> next(0);
    auto worker = [&]() {
        std::vector<double> G(BR * BC);
        std::vector<double> acc(BR), mn(BR);
        std::vector<char> nanf(BR);
        std::vector<double> intraR(BR);
        const double INF = std::numeric_limits<double>::infinity();
        while (true) {
            size_t b = next.fetch_add(1);
            if (b >= nblocks) break;
            size_t r0 = b * BR;
            size_t rn = std::min(BR, n - r0);
            for (size_t r = 0; r < rn; r++) { acc[r] = 0.0; mn[r] = INF; nanf[r] = 0; intraR[r] = 0.0; }
            for (size_t c0 = 0; c0 < n; c0 += BC) {
                size_t cn = std::min(BC, n - c0);
                cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)rn, (int)cn, (int)f,
                            1.0, &Xp[r0 * f], (int)f, &Xp[c0 * f], (int)f, 0.0, G.data(), (int)cn);
                long k0 = labp[c0];
                const double* xxc = &XXp[c0];
                for (size_t r = 0; r < rn; r++) {
                    double* row = &G[r * cn];
                    double xi = XXp[r0 + r];
                    for (size_t j = 0; j < cn; j++) {
                        double d = -2.0 * row[j];
                        d += xi;
                        d += xxc[j];
                        d = (d < 0.0) ? 0.0 : d;
                        row[j] = std::sqrt(d);
                    }
                    size_t gi = r0 + r;
                    if (gi >= c0 && gi < c0 + cn) row[gi - c0] = 0.0;
                    long own = labp[gi];
                    size_t pos = c0, cend = c0 + cn;
                    long k = k0;
                    double a = acc[r];
                    while (pos < cend) {
                        size_t segEnd = start[k + 1];
                        size_t e = std::min(segEnd, cend);
                        const double* p = row + (pos - c0);
                        size_t len = e - pos;
                        double s = 0.0;
                        for (size_t j = 0; j < len; j++) s += p[j];
                        a += s;
                        if (e == segEnd) {
                            if (k == own) intraR[r] = a;
                            else {
                                double v = a / freqs[k];
                                if (std::isnan(v)) nanf[r] = 1;
                                else if (v < mn[r]) mn[r] = v;
                            }
                            a = 0.0;
                            k++;
                        }
                        pos = e;
                    }
                    acc[r] = a;
                }
            }
            for (size_t r = 0; r < rn; r++) {
                size_t oi = perm[r0 + r];
                intra[oi] = intraR[r];
                inter[oi] = nanf[r] ? std::nan("") : mn[r];
            }
        }
    };
    if (T <= 1) worker();
    else {
        std::vector<std::thread> th;
        for (int t = 0; t < T; t++) th.emplace_back(worker);
        for (auto& t : th) t.join();
    }

    std::vector<double> sil(n);
    for (size_t i = 0; i < n; i++) {
        double denom = (double)(freqi[lab[i]] - 1);
        double a = intra[i] / denom;
        double b = inter[i];
        double s = b - a;
        double m;
        if (std::isnan(a) || std::isnan(b)) m = std::nan("");
        else m = std::max(a, b);
        s /= m;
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