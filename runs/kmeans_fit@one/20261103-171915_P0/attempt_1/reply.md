```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int j = 0; j < 8; j++) r[j] = a[j * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

// sum over axis 0 of (n,d) C-contiguous array, numpy ordering
static std::vector<double> sum_axis0(const std::vector<double>& A, long n, long d) {
    std::vector<double> out(d, 0.0);
    if (d == 1) {
        out[0] = pairwise_sum(A.data(), n, 1);
        return out;
    }
    for (long j = 0; j < d; j++) out[j] = A[j];
    for (long i = 1; i < n; i++)
        for (long j = 0; j < d; j++) out[j] = out[j] + A[i * d + j];
    return out;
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

// numpy introselect (arg variant), approximate (no median-of-medians fallback)
static void arg_introselect(const std::vector<double>& v, std::vector<long>& t, long num, long kth) {
    long low = 0, high = num - 1;
    auto less = [&](double a, double b) { return a < b; };
    if (kth - low < 3) {
        for (long i = 0; i <= kth; i++) {
            long minidx = i; double minval = v[t[i]];
            for (long k = i + 1; k < num; k++)
                if (less(v[t[k]], minval)) { minidx = k; minval = v[t[k]]; }
            std::swap(t[i], t[minidx]);
        }
        return;
    } else if (kth == num - 1) {
        long maxidx = low; double maxval = v[t[low]];
        for (long k = low + 1; k < num; k++)
            if (!less(v[t[k]], maxval)) { maxidx = k; maxval = v[t[k]]; }
        std::swap(t[kth], t[maxidx]);
        return;
    }
    for (; low + 1 < high;) {
        long ll = low + 1, hh = high;
        long mid = low + (high - low) / 2;
        if (less(v[t[high]], v[t[mid]])) std::swap(t[high], t[mid]);
        if (less(v[t[high]], v[t[low]])) std::swap(t[high], t[low]);
        if (less(v[t[low]], v[t[mid]])) std::swap(t[low], t[mid]);
        std::swap(t[mid], t[low + 1]);
        double pivot = v[t[low]];
        for (;;) {
            do { ll++; } while (less(v[t[ll]], pivot));
            do { hh--; } while (less(pivot, v[t[hh]]));
            if (hh < ll) break;
            std::swap(t[ll], t[hh]);
        }
        std::swap(t[low], t[hh]);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (high == low + 1) {
        if (less(v[t[high]], v[t[low]])) std::swap(t[high], t[low]);
    }
}

int main(int argc, char** argv) {
    if (argc != 3) fail("usage: prog in_dir out_dir");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> Xa, Ia;
    npy::Array<std::int64_t> MI;
    npy::Array<double> TO;
    try {
        Xa = npy::load<double>(in + "/in_X.npy");
        Ia = npy::load<double>(in + "/in_init.npy");
        MI = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        TO = npy::load<double>(in + "/in_tol.npy");
    } catch (std::exception& e) { fail(e.what()); }
    if (Xa.ndim() != 2 || Ia.ndim() != 2) fail("X and init must be 2-d");
    if (MI.size() != 1 || TO.size() != 1) fail("bad scalars");
    long n = (long)Xa.shape[0], d = (long)Xa.shape[1];
    long K = (long)Ia.shape[0];
    std::int64_t max_iter = MI.data[0];
    double tol = TO.data[0];
    if (n < 1 || d < 1) fail("empty X");
    if (K < 1) fail("n_clusters must be >= 1");
    if (max_iter < 1) fail("max_iter must be >= 1");
    if (std::isnan(tol) || tol < 0) fail("invalid tol");
    for (double v : Xa.data) if (!std::isfinite(v)) fail("X not finite");
    for (double v : Ia.data) if (!std::isfinite(v)) fail("init not finite");
    if (n < K) fail("n_samples < n_clusters");
    if (tol == 0) fail("tol == 0 unsupported");
    if ((long)Ia.shape[1] != d) fail("init shape mismatch");

    std::vector<double> X = Xa.data;
    // tolerance: var on original X
    double tolv;
    {
        std::vector<double> m = sum_axis0(X, n, d);
        for (long j = 0; j < d; j++) m[j] = m[j] / (double)n;
        std::vector<double> sq(n * d);
        for (long i = 0; i < n; i++)
            for (long j = 0; j < d; j++) {
                double x = X[i * d + j] - m[j];
                sq[i * d + j] = x * x;
            }
        std::vector<double> var = sum_axis0(sq, n, d);
        for (long j = 0; j < d; j++) var[j] = var[j] / (double)n;
        double mv = pairwise_sum(var.data(), d, 1) / (double)d;
        tolv = mv * tol;
    }
    std::vector<double> Xmean = sum_axis0(X, n, d);
    for (long j = 0; j < d; j++) Xmean[j] = Xmean[j] / (double)n;
    for (long i = 0; i < n; i++)
        for (long j = 0; j < d; j++) X[i * d + j] -= Xmean[j];
    std::vector<double> centers = Ia.data;
    for (long c = 0; c < K; c++)
        for (long j = 0; j < d; j++) centers[c * d + j] -= Xmean[j];

    std::vector<double> centers_new(K * d, 0.0);
    std::vector<int32_t> labels(n, -1), labels_old(n, -1);
    std::vector<double> wic(K, 0.0), shift(K, 0.0);
    bool strict = false;
    std::int64_t it;
    for (it = 0; it < max_iter; it++) {
        // centers squared norms
        std::vector<double> cn(K);
        for (long c = 0; c < K; c++) {
            double s = 0;
            for (long j = 0; j < d; j++) s += centers[c * d + j] * centers[c * d + j];
            cn[c] = s;
        }
        std::fill(centers_new.begin(), centers_new.end(), 0.0);
        std::fill(wic.begin(), wic.end(), 0.0);
        std::vector<double> cchunk(K * d, 0.0), wchunk(K, 0.0);
        for (long i = 0; i < n; i++) {
            const double* x = &X[i * d];
            double minv = 0; int lab = 0;
            for (long c = 0; c < K; c++) {
                double dot = 0;
                for (long j = 0; j < d; j++) dot += x[j] * centers[c * d + j];
                double pd = cn[c] + (-2.0 * dot);
                if (c == 0) minv = pd;
                else if (pd < minv) { minv = pd; lab = (int)c; }
            }
            labels[i] = lab;
            wchunk[lab] += 1.0;
            for (long j = 0; j < d; j++) cchunk[lab * d + j] += x[j] * 1.0;
        }
        for (long c = 0; c < K; c++) {
            wic[c] += wchunk[c];
            for (long j = 0; j < d; j++) centers_new[c * d + j] += cchunk[c * d + j];
        }
        // relocate empty clusters
        {
            std::vector<long> empty;
            for (long c = 0; c < K; c++) if (wic[c] == 0) empty.push_back(c);
            long n_empty = (long)empty.size();
            if (n_empty > 0) {
                std::vector<double> dist(n);
                std::vector<double> tmp(d);
                double mx = -INFINITY;
                for (long i = 0; i < n; i++) {
                    for (long j = 0; j < d; j++) {
                        double t = X[i * d + j] - centers[labels[i] * d + j];
                        tmp[j] = t * t;
                    }
                    dist[i] = pairwise_sum(tmp.data(), d, 1);
                    if (dist[i] > mx) mx = dist[i];
                }
                std::vector<long> idx(n);
                std::iota(idx.begin(), idx.end(), 0L);
                arg_introselect(dist, idx, n, n - n_empty);
                if (!(mx == 0)) {
                    for (long q = 0; q < n_empty; q++) {
                        long newc = empty[q];
                        long far = idx[n - 1 - q];
                        double w = 1.0;
                        long oldc = labels[far];
                        for (long j = 0; j < d; j++) {
                            centers_new[oldc * d + j] -= X[far * d + j] * w;
                            centers_new[newc * d + j] = X[far * d + j] * w;
                        }
                        wic[newc] = w;
                        wic[oldc] -= w;
                    }
                }
            }
        }
        // average centers
        {
            long am = 0;
            for (long c = 1; c < K; c++) if (wic[c] > wic[am]) am = c;
            for (long c = 0; c < K; c++) {
                if (wic[c] > 0) {
                    double alpha = 1.0 / wic[c];
                    for (long j = 0; j < d; j++) centers_new[c * d + j] *= alpha;
                } else {
                    for (long j = 0; j < d; j++) centers_new[c * d + j] = centers_new[am * d + j];
                }
            }
        }
        for (long c = 0; c < K; c++)
            shift[c] = euclid(&centers_new[c * d], &centers[c * d], (int)d, false);
        std::swap(centers, centers_new);
        if (labels == labels_old) { strict = true; break; }
        std::vector<double> s2(K);
        for (long c = 0; c < K; c++) s2[c] = shift[c] * shift[c];
        double tot = pairwise_sum(s2.data(), K, 1);
        if (tot <= tolv) fail("center_shift_tot <= tol path unsupported");
        labels_old = labels;
    }
    if (!strict) fail("no strict convergence: unsupported");
    double inertia = 0.0;
    for (long i = 0; i < n; i++) {
        int j = labels[i];
        double sq = euclid(&X[i * d], &centers[j * d], (int)d, true);
        inertia += sq * 1.0;
    }
    for (long c = 0; c < K; c++)
        for (long j = 0; j < d; j++) centers[c * d + j] += Xmean[j];
    std::set<int32_t> distinct(labels.begin(), labels.end());
    if ((long)distinct.size() < K) fail("distinct clusters < n_clusters: unsupported");

    try {
        npy::Array<std::int32_t> L; L.shape = {(size_t)n}; L.data = labels;
        npy::save(out + "/out_0.npy", L);
        npy::Array<double> C; C.shape = {(size_t)K, (size_t)d}; C.data = centers;
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(it + 1));
    } catch (std::exception& e) { fail(e.what()); }
    return 0;
}
```