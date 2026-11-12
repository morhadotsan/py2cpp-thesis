```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using std::vector;

static double pw(const double* a, long n, long s) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * s];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j * s];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * s];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * s];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pw(a, n2, s) + pw(a + n2 * s, n - n2, s);
    }
}

// sum over axis 0 of (n,d) C array
static vector<double> sum_axis0(const vector<double>& X, long n, long d) {
    vector<double> out(d, 0.0);
    if (d == 1) {
        out[0] = 0.0 + pw(X.data(), n, 1);
    } else {
        for (long i = 0; i < n; i++)
            for (long k = 0; k < d; k++) out[k] += X[i * d + k];
    }
    return out;
}

static double eu(const double* a, const double* b, int d) {
    int nn = d / 4, rem = d % 4;
    double r = 0;
    for (int t = 0; t < nn; t++) {
        r += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
              (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) r += (a[i] - b[i]) * (a[i] - b[i]);
    return r;
}

// ---------- numpy introselect (arg version) ----------
static inline bool lt(double a, double b) { return a < b || (b != b && a == a); }

static void median3_swap(const double* v, long* ts, long low, long mid, long high) {
    if (lt(v[ts[high]], v[ts[mid]])) std::swap(ts[high], ts[mid]);
    if (lt(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    if (lt(v[ts[low]], v[ts[mid]])) std::swap(ts[low], ts[mid]);
    std::swap(ts[mid], ts[low + 1]);
}
static long median5(const double* v, long* ts) {
    if (lt(v[ts[1]], v[ts[0]])) std::swap(ts[1], ts[0]);
    if (lt(v[ts[4]], v[ts[3]])) std::swap(ts[4], ts[3]);
    if (lt(v[ts[3]], v[ts[0]])) std::swap(ts[3], ts[0]);
    if (lt(v[ts[4]], v[ts[1]])) std::swap(ts[4], ts[1]);
    if (lt(v[ts[2]], v[ts[1]])) std::swap(ts[2], ts[1]);
    if (lt(v[ts[3]], v[ts[2]])) {
        if (lt(v[ts[3]], v[ts[1]])) return 1;
        return 3;
    }
    return 2;
}
static void unguarded_partition(const double* v, long* ts, double pivot, long* ll, long* hh) {
    for (;;) {
        do { (*ll)++; } while (lt(v[ts[*ll]], pivot));
        do { (*hh)--; } while (lt(pivot, v[ts[*hh]]));
        if (*hh < *ll) break;
        std::swap(ts[*ll], ts[*hh]);
    }
}
static void dumb_select(const double* v, long* ts, long num, long kth) {
    for (long i = 0; i <= kth; i++) {
        long minidx = i;
        double minval = v[ts[i]];
        for (long k = i + 1; k < num; k++) {
            if (lt(v[ts[k]], minval)) { minidx = k; minval = v[ts[k]]; }
        }
        std::swap(ts[i], ts[minidx]);
    }
}
static void introselect(const double* v, long* ts, long num, long kth);
static long median_of_median5(const double* v, long* ts, long num) {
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
    if (kth - low < 3) {
        dumb_select(v, ts + low, high - low + 1, kth - low);
        return;
    } else if (kth == num - 1) {
        long maxidx = low;
        double maxval = v[ts[low]];
        for (long k = low + 1; k < num; k++) {
            if (!lt(v[ts[k]], maxval)) { maxidx = k; maxval = v[ts[k]]; }
        }
        std::swap(ts[kth], ts[maxidx]);
        return;
    }
    int depth_limit = 0;
    { unsigned long u = (unsigned long)num; int dd = 0; while (u >>= 1) dd++; depth_limit = dd * 2; }
    for (; low + 1 < high;) {
        long ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            long mid = low + (high - low) / 2;
            median3_swap(v, ts, low, mid, high);
        } else {
            long mid = ll + median_of_median5(v, ts + ll, hh - ll);
            std::swap(ts[mid], ts[low]);
            ll--; hh++;
        }
        depth_limit--;
        unguarded_partition(v, ts, v[ts[low]], &ll, &hh);
        std::swap(ts[low], ts[hh]);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (low + 1 == high) {
        if (lt(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    }
}

// ---------- Lloyd ----------
struct Ctx {
    long n, d, K;
    const vector<double>* X;
    vector<double> sw;
};

static void lloyd_iter(Ctx& c, const vector<double>& centers_old, vector<double>& centers_new,
                       vector<double>& wic, vector<int32_t>& labels, vector<double>& center_shift,
                       bool update) {
    long n = c.n, d = c.d, K = c.K;
    const vector<double>& X = *c.X;
    if (n == 0) return;
    vector<double> cn(K);
    for (long j = 0; j < K; j++) {
        double s = 0;
        for (long k = 0; k < d; k++) s += centers_old[j * d + k] * centers_old[j * d + k];
        cn[j] = s;
    }
    vector<double> cchunk(K * d, 0.0), wchunk(K, 0.0);
    vector<double> dist(K);
    for (long i = 0; i < n; i++) {
        for (long j = 0; j < K; j++) {
            double dot = 0;
            for (long k = 0; k < d; k++) dot += X[i * d + k] * centers_old[j * d + k];
            dist[j] = (-2.0) * dot + cn[j];
        }
        double mn = dist[0];
        int lab = 0;
        for (long j = 1; j < K; j++) {
            if (dist[j] < mn) { mn = dist[j]; lab = (int)j; }
        }
        labels[i] = lab;
        if (update) {
            wchunk[lab] += c.sw[i];
            for (long k = 0; k < d; k++) cchunk[lab * d + k] += X[i * d + k] * c.sw[i];
        }
    }
    if (!update) return;
    for (long j = 0; j < K; j++) {
        wic[j] = 0.0;
        for (long k = 0; k < d; k++) centers_new[j * d + k] = 0.0;
    }
    for (long j = 0; j < K; j++) {
        wic[j] += wchunk[j];
        for (long k = 0; k < d; k++) centers_new[j * d + k] += cchunk[j * d + k];
    }
    // relocate empty clusters
    vector<int> empty;
    for (long j = 0; j < K; j++) if (wic[j] == 0) empty.push_back((int)j);
    long n_empty = (long)empty.size();
    if (n_empty > 0) {
        vector<double> distances(n);
        vector<double> tmp(d);
        for (long i = 0; i < n; i++) {
            int l = labels[i];
            for (long k = 0; k < d; k++) {
                double df = X[i * d + k] - centers_old[l * d + k];
                tmp[k] = df * df;
            }
            distances[i] = 0.0 + pw(tmp.data(), d, 1);
        }
        vector<long> ts(n);
        for (long i = 0; i < n; i++) ts[i] = i;
        long kth = n - n_empty;
        if (kth < 0 || kth >= n) throw std::runtime_error("kth out of bounds");
        introselect(distances.data(), ts.data(), n, kth);
        vector<long> far(n_empty);
        for (long t = 0; t < n_empty; t++) far[t] = ts[n - 1 - t];
        double mx = distances[0];
        for (long i = 1; i < n; i++) if (distances[i] > mx || std::isnan(distances[i])) mx = distances[i];
        if (!(mx == 0)) {
            for (long idx = 0; idx < n_empty; idx++) {
                int nid = empty[idx];
                long fi = far[idx];
                double w = c.sw[fi];
                int oid = labels[fi];
                for (long k = 0; k < d; k++) {
                    centers_new[oid * d + k] -= X[fi * d + k] * w;
                    centers_new[nid * d + k] = X[fi * d + k] * w;
                }
                wic[nid] = w;
                wic[oid] -= w;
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
    for (long j = 0; j < K; j++)
        center_shift[j] = std::sqrt(eu(&centers_new[j * d], &centers_old[j * d], (int)d));
}

int main(int argc, char** argv) {
    if (argc != 3) { fprintf(stderr, "usage: prog in_dir out_dir\n"); return 1; }
    std::string in = argv[1], outd = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        long long max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (Xa.ndim() != 2) throw std::runtime_error("X must be 2-d");
        if (Ia.ndim() != 2) throw std::runtime_error("init must be 2-d");
        long n = (long)Xa.shape[0], d = (long)Xa.shape[1];
        long K = (long)Ia.shape[0];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (!(tol >= 0) || std::isinf(tol)) {
            if (!(tol >= 0)) throw std::runtime_error("tol must be >= 0");
        }
        if (n < 1) throw std::runtime_error("X has 0 samples");
        if (d < 1) throw std::runtime_error("X has 0 features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X contains non-finite");
        if (n < K) throw std::runtime_error("n_samples should be >= n_clusters");
        // tolerance
        vector<double> X = Xa.data;
        double tol_eff = 0;
        if (tol != 0) {
            vector<double> s = sum_axis0(X, n, d);
            vector<double> m(d);
            for (long k = 0; k < d; k++) m[k] = s[k] / (double)n;
            vector<double> x2(n * d);
            for (long i = 0; i < n; i++)
                for (long k = 0; k < d; k++) {
                    double t = X[i * d + k] - m[k];
                    x2[i * d + k] = t * t;
                }
            vector<double> vs = sum_axis0(x2, n, d);
            for (long k = 0; k < d; k++) vs[k] = vs[k] / (double)n;
            double mv = (0.0 + pw(vs.data(), d, 1)) / (double)d;
            tol_eff = mv * tol;
        }
        // init validation
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init contains non-finite");
        if ((long)Ia.shape[1] != d) throw std::runtime_error("init features mismatch");
        vector<double> init = Ia.data;
        // center
        vector<double> Xs = sum_axis0(X, n, d);
        vector<double> Xmean(d);
        for (long k = 0; k < d; k++) Xmean[k] = Xs[k] / (double)n;
        for (long i = 0; i < n; i++)
            for (long k = 0; k < d; k++) X[i * d + k] -= Xmean[k];
        for (long j = 0; j < K; j++)
            for (long k = 0; k < d; k++) init[j * d + k] -= Xmean[k];

        Ctx c;
        c.n = n; c.d = d; c.K = K; c.X = &X;
        c.sw.assign(n, 1.0);

        vector<double> centers = init, centers_new(K * d, 0.0);
        vector<int32_t> labels(n, -1), labels_old(n, -1);
        vector<double> wic(K, 0.0), cshift(K, 0.0);
        bool strict = false;
        long long it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd_iter(c, centers, centers_new, wic, labels, cshift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            vector<double> sq(K);
            for (long j = 0; j < K; j++) sq[j] = cshift[j] * cshift[j];
            double tot = 0.0 + pw(sq.data(), K, 1);
            if (tot <= tol_eff) break;
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            lloyd_iter(c, centers, centers, wic, labels, cshift, false);
        }
        double inertia = 0.0;
        for (long i = 0; i < n; i++) {
            int j = labels[i];
            double sq = eu(&X[i * d], &centers[j * d], (int)d);
            inertia += sq * c.sw[i];
        }
        for (long j = 0; j < K; j++)
            for (long k = 0; k < d; k++) centers[j * d + k] += Xmean[k];

        npy::Array<std::int32_t> o0;
        o0.shape = {(size_t)n};
        o0.data = labels;
        npy::Array<double> o1;
        o1.shape = {(size_t)K, (size_t)d};
        o1.data = centers;
        npy::save(outd + "/out_0.npy", o0);
        npy::save(outd + "/out_1.npy", o1);
        npy::save_scalar<double>(outd + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(outd + "/out_3.npy", (std::int64_t)(it + 1));
    } catch (const std::exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
```