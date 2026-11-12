```cpp
#include "npy.hpp"
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>
#include <algorithm>

typedef std::int64_t i64;

static double pairwise_sum(const double* a, i64 n) {
    if (n < 8) {
        double res = -0.0;
        for (i64 i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        i64 i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        i64 n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double eucl(const double* a, const double* b, int d, bool squared) {
    int n = d / 4, rem = d % 4;
    double result = 0;
    for (int t = 0; t < n; t++) {
        result += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                  (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

// ---------- numpy introselect (arg version) ----------
static inline bool LT(double a, double b) { return a < b || (b != b && a == a); }

static void dumb_select(const double* v, i64* ts, i64 num, i64 kth) {
    for (i64 i = 0; i <= kth; i++) {
        i64 minidx = i;
        double minval = v[ts[i]];
        for (i64 k = i + 1; k < num; k++) {
            if (LT(v[ts[k]], minval)) { minidx = k; minval = v[ts[k]]; }
        }
        std::swap(ts[i], ts[minidx]);
    }
}
static void median3_swap(const double* v, i64* ts, i64 low, i64 mid, i64 high) {
    if (LT(v[ts[high]], v[ts[mid]])) std::swap(ts[high], ts[mid]);
    if (LT(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    if (LT(v[ts[low]], v[ts[mid]])) std::swap(ts[low], ts[mid]);
    std::swap(ts[mid], ts[low + 1]);
}
static i64 median5(const double* v, i64* ts) {
    if (LT(v[ts[1]], v[ts[0]])) std::swap(ts[1], ts[0]);
    if (LT(v[ts[4]], v[ts[3]])) std::swap(ts[4], ts[3]);
    if (LT(v[ts[3]], v[ts[0]])) std::swap(ts[3], ts[0]);
    if (LT(v[ts[4]], v[ts[1]])) std::swap(ts[4], ts[1]);
    if (LT(v[ts[2]], v[ts[1]])) std::swap(ts[2], ts[1]);
    if (LT(v[ts[3]], v[ts[2]])) {
        if (LT(v[ts[3]], v[ts[1]])) return 1;
        return 3;
    }
    return 2;
}
static void unguarded_partition(const double* v, i64* ts, double pivot, i64* ll, i64* hh) {
    for (;;) {
        do { (*ll)++; } while (LT(v[ts[*ll]], pivot));
        do { (*hh)--; } while (LT(pivot, v[ts[*hh]]));
        if (*hh < *ll) break;
        std::swap(ts[*ll], ts[*hh]);
    }
}
static void introselect(const double* v, i64* ts, i64 num, i64 kth);
static i64 median_of_median5(const double* v, i64* ts, i64 num) {
    i64 right = num - 1;
    i64 nmed = (right + 1) / 5;
    i64 i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        i64 m = median5(v, ts + subleft);
        std::swap(ts[subleft + m], ts[i]);
    }
    if (nmed > 2) introselect(v, ts, nmed, nmed / 2);
    return nmed / 2;
}
static int get_msb(i64 n) { int d = 0; while (n >>= 1) d++; return d; }
static void introselect(const double* v, i64* ts, i64 num, i64 kth) {
    i64 low = 0, high = num - 1;
    if (kth - low < 3) {
        dumb_select(v, ts + low, high - low + 1, kth - low);
        return;
    } else if (kth == num - 1) {
        i64 maxidx = low;
        double maxval = v[ts[low]];
        for (i64 k = low + 1; k < num; k++) {
            if (!LT(v[ts[k]], maxval)) { maxidx = k; maxval = v[ts[k]]; }
        }
        std::swap(ts[kth], ts[maxidx]);
        return;
    }
    int depth_limit = get_msb(num) * 2;
    for (; low + 1 < high;) {
        i64 ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            i64 mid = low + (high - low) / 2;
            median3_swap(v, ts, low, mid, high);
        } else {
            i64 mid = ll + median_of_median5(v, ts + ll, hh - ll);
            std::swap(ts[mid], ts[low]);
            ll--; hh++;
        }
        depth_limit--;
        unguarded_partition(v, ts, v[ts[low]], &ll, &hh);
        std::swap(ts[low], ts[hh]);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (high == low + 1) {
        if (LT(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    }
}

// ---------- kmeans ----------
static int N, D, K;

static void lloyd_iter(const std::vector<double>& X, const std::vector<double>& sw,
                       const std::vector<double>& cold, std::vector<double>& cnew,
                       std::vector<double>& wic, std::vector<int32_t>& labels,
                       std::vector<double>& shift, bool update) {
    std::vector<double> cn(K);
    for (int j = 0; j < K; j++) {
        double s = 0;
        for (int k = 0; k < D; k++) s += cold[j * D + k] * cold[j * D + k];
        cn[j] = s;
    }
    std::vector<double> cbuf, wbuf;
    if (update) { cbuf.assign((size_t)K * D, 0.0); wbuf.assign(K, 0.0); }
    for (int i = 0; i < N; i++) {
        const double* x = &X[(size_t)i * D];
        double minv = 0; int label = 0;
        for (int j = 0; j < K; j++) {
            double dot = 0;
            for (int k = 0; k < D; k++) dot += x[k] * cold[j * D + k];
            double pd = cn[j] + (-2.0 * dot);
            if (j == 0) minv = pd;
            else if (pd < minv) { minv = pd; label = j; }
        }
        labels[i] = label;
        if (update) {
            wbuf[label] += sw[i];
            for (int k = 0; k < D; k++) cbuf[label * D + k] += x[k] * sw[i];
        }
    }
    if (!update) return;
    for (int j = 0; j < K; j++) {
        wic[j] = 0.0 + wbuf[j];
        for (int k = 0; k < D; k++) cnew[j * D + k] = 0.0 + cbuf[j * D + k];
    }
    // relocate empty clusters
    std::vector<int> empty;
    for (int j = 0; j < K; j++) if (wic[j] == 0) empty.push_back(j);
    int n_empty = (int)empty.size();
    if (n_empty > 0) {
        std::vector<double> dist(N);
        std::vector<double> tmp(D);
        for (int i = 0; i < N; i++) {
            int l = labels[i];
            for (int k = 0; k < D; k++) {
                double t = X[(size_t)i * D + k] - cold[l * D + k];
                tmp[k] = t * t;
            }
            dist[i] = pairwise_sum(tmp.data(), D);
        }
        double mx = dist[0];
        for (int i = 1; i < N; i++) if (dist[i] > mx || std::isnan(dist[i])) mx = dist[i];
        if (!(mx == 0)) {
            std::vector<i64> ts(N);
            for (int i = 0; i < N; i++) ts[i] = i;
            introselect(dist.data(), ts.data(), N, (i64)N - n_empty);
            std::vector<int> far(n_empty);
            for (int t = 0; t < n_empty; t++) far[t] = (int)ts[N - 1 - t];
            for (int idx = 0; idx < n_empty; idx++) {
                int newc = empty[idx];
                int fi = far[idx];
                double w = sw[fi];
                int oldc = labels[fi];
                for (int k = 0; k < D; k++) {
                    cnew[oldc * D + k] -= X[(size_t)fi * D + k] * w;
                    cnew[newc * D + k] = X[(size_t)fi * D + k] * w;
                }
                wic[newc] = w;
                wic[oldc] -= w;
            }
        }
    }
    // average centers
    int am = 0;
    for (int j = 1; j < K; j++) if (wic[j] > wic[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (wic[j] > 0) {
            double alpha = 1.0 / wic[j];
            for (int k = 0; k < D; k++) cnew[j * D + k] *= alpha;
        } else {
            for (int k = 0; k < D; k++) cnew[j * D + k] = cnew[am * D + k];
        }
    }
    for (int j = 0; j < K; j++) shift[j] = eucl(&cnew[j * D], &cold[j * D], D, false);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage\n"); return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<i64>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) throw std::runtime_error("bad ndim");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        N = (int)Xa.shape[0]; D = (int)Xa.shape[1]; K = (int)Ia.shape[0];
        i64 max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (N < 1 || D < 1) throw std::runtime_error("empty X");
        if (K < 1) throw std::runtime_error("n_clusters < 1");
        if (max_iter < 1) throw std::runtime_error("max_iter < 1");
        if (!(tol >= 0) || std::isinf(tol)) {
            if (!(tol >= 0)) throw std::runtime_error("bad tol");
        }
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X not finite");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init not finite");
        if (N < K) throw std::runtime_error("n_samples < n_clusters");
        if ((int)Ia.shape[1] != D) throw std::runtime_error("init feature mismatch");

        std::vector<double> X = Xa.data;
        // tolerance
        double tol_eff = 0;
        if (tol != 0) {
            std::vector<double> mean(D), var(D);
            for (int k = 0; k < D; k++) mean[k] = X[k];
            for (int i = 1; i < N; i++) for (int k = 0; k < D; k++) mean[k] += X[(size_t)i * D + k];
            for (int k = 0; k < D; k++) mean[k] = mean[k] / (double)N;
            for (int k = 0; k < D; k++) { double t = X[k] - mean[k]; var[k] = t * t; }
            for (int i = 1; i < N; i++) for (int k = 0; k < D; k++) {
                double t = X[(size_t)i * D + k] - mean[k]; var[k] += t * t;
            }
            for (int k = 0; k < D; k++) var[k] = var[k] / (double)N;
            double m = pairwise_sum(var.data(), D) / (double)D;
            tol_eff = m * tol;
        }
        // X mean
        std::vector<double> xm(D);
        for (int k = 0; k < D; k++) xm[k] = X[k];
        for (int i = 1; i < N; i++) for (int k = 0; k < D; k++) xm[k] += X[(size_t)i * D + k];
        for (int k = 0; k < D; k++) xm[k] = xm[k] / (double)N;
        for (int i = 0; i < N; i++) for (int k = 0; k < D; k++) X[(size_t)i * D + k] -= xm[k];
        std::vector<double> centers = Ia.data;
        for (int j = 0; j < K; j++) for (int k = 0; k < D; k++) centers[j * D + k] -= xm[k];

        std::vector<double> sw(N, 1.0);
        std::vector<double> centers_new((size_t)K * D, 0.0);
        std::vector<int32_t> labels(N, -1), labels_old(N, -1);
        std::vector<double> wic(K, 0.0), shift(K, 0.0);
        bool strict = false;
        i64 it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd_iter(X, sw, centers, centers_new, wic, labels, shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            std::vector<double> sq(K);
            for (int j = 0; j < K; j++) sq[j] = shift[j] * shift[j];
            double tot = pairwise_sum(sq.data(), K);
            if (tot <= tol_eff) break;
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            std::vector<double> dummy;
            lloyd_iter(X, sw, centers, dummy, wic, labels, shift, false);
        }
        double inertia = 0.0;
        for (int i = 0; i < N; i++) {
            int j = labels[i];
            double sq = eucl(&X[(size_t)i * D], &centers[j * D], D, true);
            inertia += sq * sw[i];
        }
        inertia = 0.0 + inertia;
        for (int j = 0; j < K; j++) for (int k = 0; k < D; k++) centers[j * D + k] += xm[k];

        npy::Array<std::int32_t> lo; lo.shape = {(size_t)N}; lo.data = labels;
        npy::Array<double> co; co.shape = {(size_t)K, (size_t)D}; co.data = centers;
        npy::save(out + "/out_0.npy", lo);
        npy::save(out + "/out_1.npy", co);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<i64>(out + "/out_3.npy", it + 1);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
```