```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <set>
#include <stdexcept>

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double euclid(const double* a, const double* b, int nf, bool squared) {
    int n = nf / 4, rem = nf % 4;
    double result = 0;
    for (int t = 0; t < n; t++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static void fail(const std::string& m) {
    fprintf(stderr, "%s\n", m.c_str());
    exit(1);
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> Xa, Ia;
    npy::Array<std::int64_t> MIa;
    npy::Array<double> Ta;
    try {
        Xa = npy::load<double>(in + "/in_X.npy");
        Ia = npy::load<double>(in + "/in_init.npy");
        MIa = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        Ta = npy::load<double>(in + "/in_tol.npy");
    } catch (std::exception& e) { fail(e.what()); }
    if (Xa.ndim() != 2 || Ia.ndim() != 2) fail("bad ndim");
    if (MIa.size() != 1 || Ta.size() != 1) fail("bad scalar");
    long n = Xa.shape[0], d = Xa.shape[1], K = Ia.shape[0];
    std::int64_t max_iter = MIa.data[0];
    double tol = Ta.data[0];
    if (n < 1 || d < 1) fail("empty X");
    if (K < 1) fail("n_clusters < 1");
    if (max_iter < 1) fail("max_iter < 1");
    if (std::isnan(tol) || tol < 0) fail("bad tol");
    if (tol == 0) fail("tol == 0 unsupported");
    for (double v : Xa.data) if (!std::isfinite(v)) fail("X non-finite");
    for (double v : Ia.data) if (!std::isfinite(v)) fail("init non-finite");
    if (n < K) fail("n_samples < n_clusters");
    if ((long)Ia.shape[1] != d) fail("init shape mismatch");

    std::vector<double> X = Xa.data, C = Ia.data;
    // tolerance
    std::vector<double> mean(d, 0.0), var(d, 0.0);
    {
        std::vector<double> s(d);
        for (long k = 0; k < d; k++) s[k] = X[k];
        for (long i = 1; i < n; i++) for (long k = 0; k < d; k++) s[k] += X[i * d + k];
        for (long k = 0; k < d; k++) mean[k] = s[k] / (double)n;
        std::vector<double> v(d);
        for (long k = 0; k < d; k++) { double t = X[k] - mean[k]; v[k] = t * t; }
        for (long i = 1; i < n; i++) for (long k = 0; k < d; k++) { double t = X[i * d + k] - mean[k]; v[k] += t * t; }
        for (long k = 0; k < d; k++) var[k] = v[k] / (double)n;
    }
    double tolv = (pairwise_sum(var.data(), d) / (double)d) * tol;
    // X_mean (same computation as mean)
    std::vector<double> Xmean = mean;
    for (long i = 0; i < n; i++) for (long k = 0; k < d; k++) X[i * d + k] -= Xmean[k];
    for (long j = 0; j < K; j++) for (long k = 0; k < d; k++) C[j * d + k] -= Xmean[k];

    std::vector<double> centers = C, centers_new(K * d, 0.0);
    std::vector<int32_t> labels(n, -1), labels_old(n, -1);
    std::vector<double> wic(K, 0.0), shift(K, 0.0);
    std::vector<double> sw(n, 1.0);
    bool strict = false;
    long it = 0;
    for (it = 0; it < max_iter; it++) {
        // lloyd iter
        std::vector<double> cn(K);
        for (long j = 0; j < K; j++) {
            double s = 0;
            for (long k = 0; k < d; k++) s += centers[j * d + k] * centers[j * d + k];
            cn[j] = s;
        }
        std::vector<double> cnew_chunk(K * d, 0.0), w_chunk(K, 0.0);
        for (long i = 0; i < n; i++) {
            const double* x = &X[i * d];
            double best = 0; int lab = 0;
            for (long j = 0; j < K; j++) {
                double dot = 0;
                for (long k = 0; k < d; k++) dot += x[k] * centers[j * d + k];
                double pd = cn[j] + (-2.0) * dot;
                if (j == 0) { best = pd; lab = 0; }
                else if (pd < best) { best = pd; lab = (int)j; }
            }
            labels[i] = lab;
            w_chunk[lab] += sw[i];
            for (long k = 0; k < d; k++) cnew_chunk[lab * d + k] += x[k] * sw[i];
        }
        for (long j = 0; j < K; j++) {
            wic[j] = 0.0 + w_chunk[j];
            for (long k = 0; k < d; k++) centers_new[j * d + k] = 0.0 + cnew_chunk[j * d + k];
        }
        // relocate empty clusters
        std::vector<int> empty;
        for (long j = 0; j < K; j++) if (wic[j] == 0) empty.push_back((int)j);
        if (!empty.empty()) {
            std::vector<double> dist(n), tmp(d);
            double mx = -INFINITY;
            for (long i = 0; i < n; i++) {
                for (long k = 0; k < d; k++) { double t = X[i * d + k] - centers[labels[i] * d + k]; tmp[k] = t * t; }
                dist[i] = pairwise_sum(tmp.data(), d);
                mx = std::max(mx, dist[i]);
            }
            if (!(mx == 0)) {
                std::vector<long> idx(n);
                std::iota(idx.begin(), idx.end(), 0);
                std::stable_sort(idx.begin(), idx.end(), [&](long a, long b) { return dist[a] > dist[b]; });
                for (size_t e = 0; e < empty.size(); e++) {
                    int nc = empty[e];
                    long far = idx[e];
                    double w = sw[far];
                    int oc = labels[far];
                    for (long k = 0; k < d; k++) {
                        centers_new[oc * d + k] -= X[far * d + k] * w;
                        centers_new[nc * d + k] = X[far * d + k] * w;
                    }
                    wic[nc] = w;
                    wic[oc] -= w;
                }
            }
        }
        // average centers
        long am = 0;
        for (long j = 1; j < K; j++) if (wic[j] > wic[am]) am = j;
        for (long j = 0; j < K; j++) {
            if (wic[j] > 0) {
                double alpha = 1.0 / wic[j];
                for (long k = 0; k < d; k++) centers_new[j * d + k] *= alpha;
            } else {
                for (long k = 0; k < d; k++) centers_new[j * d + k] = centers_new[am * d + k];
            }
        }
        for (long j = 0; j < K; j++) shift[j] = euclid(&centers_new[j * d], &centers[j * d], (int)d, false);
        std::swap(centers, centers_new);
        if (labels == labels_old) { strict = true; break; }
        std::vector<double> sq(K);
        for (long j = 0; j < K; j++) sq[j] = shift[j] * shift[j];
        double tot = pairwise_sum(sq.data(), K);
        if (tot <= tolv) fail("converged at tolerance: unsupported path");
        labels_old = labels;
    }
    if (!strict) fail("no strict convergence: unsupported path");
    double inertia = 0.0;
    for (long i = 0; i < n; i++) {
        int j = labels[i];
        double sd = euclid(&X[i * d], &centers[j * d], (int)d, true);
        inertia += sd * sw[i];
    }
    for (long j = 0; j < K; j++) for (long k = 0; k < d; k++) centers[j * d + k] += Xmean[k];
    std::set<int32_t> distinct(labels.begin(), labels.end());
    if ((long)distinct.size() < K) fail("fewer distinct clusters than n_clusters: unsupported path");

    try {
        npy::Array<std::int32_t> L; L.shape = {(size_t)n}; L.data = labels;
        npy::Array<double> Cc; Cc.shape = {(size_t)K, (size_t)d}; Cc.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", Cc);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(it + 1));
    } catch (std::exception& e) { fail(e.what()); }
    return 0;
}
```