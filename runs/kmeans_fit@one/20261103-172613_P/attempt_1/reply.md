```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using std::vector;

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int t = 0; t < 8; t++) r[t] = a[t * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int t = 0; t < 8; t++) r[t] += a[(i + t) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}
static double reduce_sum(const double* a, long n, long stride) { return 0.0 + pairwise_sum(a, n, stride); }

// sum along axis 0 of (n,d) C-contiguous
static vector<double> colsum(const vector<double>& X, long n, long d) {
    vector<double> out(d, 0.0);
    if (d == 1) { out[0] = reduce_sum(X.data(), n, 1); return out; }
    for (long i = 0; i < n; i++)
        for (long j = 0; j < d; j++) out[j] = out[j] + X[i * d + j];
    return out;
}

static double euc(const double* a, const double* b, int d, bool sq) {
    int n = d / 4, rem = d % 4;
    double r = 0;
    for (int t = 0; t < n; t++) {
        r += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
              (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) r += (a[i] - b[i]) * (a[i] - b[i]);
    return sq ? r : std::sqrt(r);
}

// ---------- argpartition (introselect, arg version) ----------
static inline bool lessd(double a, double b) { return a < b || (b != b && a == a); }
static void dumb_select(const double* v, long* ts, long num, long kth) {
    for (long i = 0; i <= kth; i++) {
        long minidx = i; double minval = v[ts[i]];
        for (long k = i + 1; k < num; k++)
            if (lessd(v[ts[k]], minval)) { minidx = k; minval = v[ts[k]]; }
        std::swap(ts[i], ts[minidx]);
    }
}
static void median3_swap(const double* v, long* ts, long low, long mid, long high) {
    if (lessd(v[ts[high]], v[ts[mid]])) std::swap(ts[high], ts[mid]);
    if (lessd(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    if (lessd(v[ts[low]], v[ts[mid]])) std::swap(ts[low], ts[mid]);
    std::swap(ts[mid], ts[low + 1]);
}
static long median5(const double* v, long* ts) {
    if (lessd(v[ts[1]], v[ts[0]])) std::swap(ts[1], ts[0]);
    if (lessd(v[ts[4]], v[ts[3]])) std::swap(ts[4], ts[3]);
    if (lessd(v[ts[3]], v[ts[0]])) std::swap(ts[3], ts[0]);
    if (lessd(v[ts[4]], v[ts[1]])) std::swap(ts[4], ts[1]);
    if (lessd(v[ts[2]], v[ts[1]])) std::swap(ts[2], ts[1]);
    if (lessd(v[ts[3]], v[ts[2]])) {
        if (lessd(v[ts[3]], v[ts[1]])) return 1;
        return 3;
    }
    return 2;
}
static void unguarded_partition(const double* v, long* ts, double pivot, long* ll, long* hh) {
    for (;;) {
        do { (*ll)++; } while (lessd(v[ts[*ll]], pivot));
        do { (*hh)--; } while (lessd(pivot, v[ts[*hh]]));
        if (*hh < *ll) break;
        std::swap(ts[*ll], ts[*hh]);
    }
}
static int msb(unsigned long n) { int d = 0; while (n >>= 1) d++; return d; }
static void introselect(const double* v, long* ts, long num, long kth);
static long mom5(const double* v, long* ts, long num) {
    long right = num - 1;
    long nmed = (right + 1) / 5;
    long i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        long m = median5(v, ts + subleft);
        std::swap(ts[subleft + m], ts[i]);
    }
    if (nmed > 2) introselect(v, ts, nmed, nmed / 2);
    return nmed / 2;
}
static void introselect(const double* v, long* ts, long num, long kth) {
    long low = 0, high = num - 1;
    if (kth - low < 3) { dumb_select(v, ts, high - low + 1, kth - low); return; }
    else if (kth == num - 1) {
        long maxidx = low; double maxval = v[ts[low]];
        for (long k = low + 1; k < num; k++)
            if (!lessd(v[ts[k]], maxval)) { maxidx = k; maxval = v[ts[k]]; }
        std::swap(ts[kth], ts[maxidx]);
        return;
    }
    int depth = msb((unsigned long)num) * 2;
    for (; low + 1 < high;) {
        long ll = low + 1, hh = high;
        if (depth > 0 || hh - ll < 5) {
            long mid = low + (high - low) / 2;
            median3_swap(v, ts, low, mid, high);
        } else {
            long mid = ll + mom5(v, ts + ll, hh - ll);
            mid -= 1;
            std::swap(ts[mid], ts[low]);
            ll--; hh++;
        }
        depth--;
        unguarded_partition(v, ts, v[ts[low]], &ll, &hh);
        std::swap(ts[low], ts[hh]);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (high == low + 1) {
        if (lessd(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    }
}

// ---------- Lloyd ----------
static long N, D, K;

static void lloyd(const vector<double>& X, const vector<double>& cold, vector<double>& cnew,
                  vector<double>& w, vector<int>& labels, vector<double>& shift, bool update) {
    vector<double> cnorm(K);
    for (long j = 0; j < K; j++) {
        double s = 0;
        for (long k = 0; k < D; k++) s += cold[j * D + k] * cold[j * D + k];
        cnorm[j] = s;
    }
    vector<double> ch_c(K * D, 0.0), ch_w(K, 0.0);
    for (long i = 0; i < N; i++) {
        const double* x = &X[i * D];
        double mind = 0; int lab = 0;
        for (long j = 0; j < K; j++) {
            double dot = 0;
            for (long k = 0; k < D; k++) dot += x[k] * cold[j * D + k];
            double dist = cnorm[j] + (-2.0) * dot;
            if (j == 0) mind = dist;
            else if (dist < mind) { mind = dist; lab = (int)j; }
        }
        labels[i] = lab;
        if (update) {
            ch_w[lab] += 1.0;
            for (long k = 0; k < D; k++) ch_c[lab * D + k] += x[k] * 1.0;
        }
    }
    if (!update) return;
    for (long j = 0; j < K; j++) {
        w[j] = 0.0 + ch_w[j];
        for (long k = 0; k < D; k++) cnew[j * D + k] = 0.0 + ch_c[j * D + k];
    }
    // relocate empty clusters
    vector<long> empty;
    for (long j = 0; j < K; j++) if (w[j] == 0) empty.push_back(j);
    long n_empty = (long)empty.size();
    if (n_empty > 0) {
        vector<double> dist(N), tmp(D);
        for (long i = 0; i < N; i++) {
            for (long k = 0; k < D; k++) {
                double df = X[i * D + k] - cold[labels[i] * D + k];
                tmp[k] = df * df;
            }
            dist[i] = reduce_sum(tmp.data(), D, 1);
        }
        vector<long> ts(N);
        for (long i = 0; i < N; i++) ts[i] = i;
        introselect(dist.data(), ts.data(), N, N - n_empty);
        vector<long> far(n_empty);
        for (long t = 0; t < n_empty; t++) far[t] = ts[N - 1 - t];
        double mx = dist[0];
        for (long i = 1; i < N; i++) if (dist[i] > mx) mx = dist[i];
        if (!(mx == 0)) {
            for (long idx = 0; idx < n_empty; idx++) {
                long nc = empty[idx];
                long fi = far[idx];
                double weight = 1.0;
                long oc = labels[fi];
                for (long k = 0; k < D; k++) {
                    cnew[oc * D + k] -= X[fi * D + k] * weight;
                    cnew[nc * D + k] = X[fi * D + k] * weight;
                }
                w[nc] = weight;
                w[oc] -= weight;
            }
        }
    }
    // average
    long am = 0;
    for (long j = 1; j < K; j++) if (w[j] > w[am]) am = j;
    for (long j = 0; j < K; j++) {
        if (w[j] > 0) {
            double alpha = 1.0 / w[j];
            for (long k = 0; k < D; k++) cnew[j * D + k] *= alpha;
        } else {
            for (long k = 0; k < D; k++) cnew[j * D + k] = cnew[am * D + k];
        }
    }
    for (long j = 0; j < K; j++) shift[j] = euc(&cnew[j * D], &cold[j * D], (int)D, false);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage\n"; return 1; }
    std::string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) throw std::runtime_error("arrays must be 2-d");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("scalars expected");
        N = (long)Xa.shape[0]; D = (long)Xa.shape[1]; K = (long)Ia.shape[0];
        std::int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (N < 1 || D < 1) throw std::runtime_error("empty X");
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (!(tol >= 0) || std::isinf(tol)) throw std::runtime_error("invalid tol");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X not finite");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init not finite");
        if (N < K) throw std::runtime_error("n_samples should be >= n_clusters");
        if ((long)Ia.shape[1] != D) throw std::runtime_error("init shape mismatch");

        vector<double> X = Xa.data;
        // tolerance
        double tol_eff = 0;
        if (tol != 0) {
            vector<double> s = colsum(X, N, D);
            vector<double> mean(D);
            for (long j = 0; j < D; j++) mean[j] = s[j] / (double)N;
            vector<double> sq(N * D);
            for (long i = 0; i < N; i++)
                for (long j = 0; j < D; j++) {
                    double v = X[i * D + j] - mean[j];
                    sq[i * D + j] = v * v;
                }
            vector<double> vs = colsum(sq, N, D);
            for (long j = 0; j < D; j++) vs[j] = vs[j] / (double)N;
            double mv = reduce_sum(vs.data(), D, 1) / (double)D;
            tol_eff = mv * tol;
        }
        // center data
        vector<double> s = colsum(X, N, D);
        vector<double> Xmean(D);
        for (long j = 0; j < D; j++) Xmean[j] = s[j] / (double)N;
        for (long i = 0; i < N; i++)
            for (long j = 0; j < D; j++) X[i * D + j] -= Xmean[j];
        vector<double> centers = Ia.data;
        for (long i = 0; i < K; i++)
            for (long j = 0; j < D; j++) centers[i * D + j] -= Xmean[j];

        vector<double> centers_new(K * D, 0.0), w(K, 0.0), shift(K, 0.0);
        vector<int> labels(N, -1), labels_old(N, -1);
        bool strict = false;
        std::int64_t n_iter = max_iter;
        for (std::int64_t it = 0; it < max_iter; it++) {
            lloyd(X, centers, centers_new, w, labels, shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; n_iter = it + 1; break; }
            vector<double> sh2(K);
            for (long j = 0; j < K; j++) sh2[j] = shift[j] * shift[j];
            double tot = reduce_sum(sh2.data(), K, 1);
            if (tot <= tol_eff) { n_iter = it + 1; break; }
            labels_old = labels;
        }
        if (!strict) {
            vector<double> dummy;
            lloyd(X, centers, dummy, w, labels, shift, false);
        }
        double inertia = 0.0;
        for (long i = 0; i < N; i++) {
            double sd = euc(&X[i * D], &centers[labels[i] * D], (int)D, true);
            inertia += sd * 1.0;
        }
        inertia = 0.0 + inertia;
        for (long i = 0; i < K; i++)
            for (long j = 0; j < D; j++) centers[i * D + j] += Xmean[j];

        npy::Array<std::int32_t> L; L.shape = {(size_t)N}; L.data.resize(N);
        for (long i = 0; i < N; i++) L.data[i] = labels[i];
        npy::Array<double> C; C.shape = {(size_t)K, (size_t)D}; C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", n_iter);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```