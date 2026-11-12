```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace std;

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int t = 0; t < 8; t++) r[t] = a[t];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int t = 0; t < 8; t++) r[t] += a[i + t];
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
    for (int q = 0; q < n; q++) {
        result += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                  (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

// ---- numpy introselect (arg version) ----
static inline bool lessd(double a, double b) { return a < b || (b != b && a == a); }
#define IDX(x) ts[x]
#define SW(a, b) std::swap(ts[a], ts[b])

static void dumb_select(const double* v, long* ts, long num, long kth) {
    for (long i = 0; i <= kth; i++) {
        long minidx = i;
        double minval = v[IDX(i)];
        for (long k = i + 1; k < num; k++) {
            if (lessd(v[IDX(k)], minval)) { minidx = k; minval = v[IDX(k)]; }
        }
        SW(i, minidx);
    }
}
static void median3_swap(const double* v, long* ts, long low, long mid, long high) {
    if (lessd(v[IDX(high)], v[IDX(low)])) SW(high, low);
    if (lessd(v[IDX(high)], v[IDX(mid)])) SW(high, mid);
    if (lessd(v[IDX(low)], v[IDX(mid)])) SW(low, mid);
    SW(mid, low + 1);
}
static long median5(const double* v, long* ts) {
    if (lessd(v[IDX(1)], v[IDX(0)])) SW(1, 0);
    if (lessd(v[IDX(4)], v[IDX(3)])) SW(4, 3);
    if (lessd(v[IDX(3)], v[IDX(0)])) SW(3, 0);
    if (lessd(v[IDX(4)], v[IDX(1)])) SW(4, 1);
    if (lessd(v[IDX(2)], v[IDX(1)])) SW(2, 1);
    if (lessd(v[IDX(3)], v[IDX(2)])) {
        if (lessd(v[IDX(3)], v[IDX(1)])) return 1;
        return 3;
    }
    return 2;
}
static void unguarded_partition(const double* v, long* ts, double pivot, long* ll, long* hh) {
    for (;;) {
        do { (*ll)++; } while (lessd(v[IDX(*ll)], pivot));
        do { (*hh)--; } while (lessd(pivot, v[IDX(*hh)]));
        if (*hh < *ll) break;
        SW(*ll, *hh);
    }
}
static void introselect(const double* v, long* ts, long num, long kth);
static long median_of_median5(const double* v, long* ts, long num) {
    long right = num - 1;
    long nmed = (right + 1) / 5;
    long i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        long m = median5(v, ts + subleft);
        SW(subleft + m, i);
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
        double maxval = v[IDX(low)];
        for (long k = low + 1; k < num; k++) {
            if (!lessd(v[IDX(k)], maxval)) { maxidx = k; maxval = v[IDX(k)]; }
        }
        SW(kth, maxidx);
        return;
    }
    int depth_limit = 0;
    { unsigned long u = (unsigned long)num; while (u >>= 1) depth_limit++; }
    depth_limit *= 2;
    for (; low + 1 < high;) {
        long ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            long mid = low + (high - low) / 2;
            median3_swap(v, ts, low, mid, high);
        } else {
            long mid = ll + median_of_median5(v, ts + ll, hh - ll);
            SW(mid, low);
            ll--; hh++;
        }
        depth_limit--;
        unguarded_partition(v, ts, v[IDX(low)], &ll, &hh);
        SW(low, hh);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (low + 1 == high) {
        if (lessd(v[IDX(high)], v[IDX(low)])) SW(high, low);
    }
}
#undef IDX
#undef SW

struct Ctx {
    int n, d, K;
    vector<double> X;
};

static void lloyd_iter(const Ctx& c, const vector<double>& cold, vector<double>& cnew,
                       vector<double>& w, vector<int32_t>& labels, vector<double>& shift, bool update) {
    int n = c.n, d = c.d, K = c.K;
    const vector<double>& X = c.X;
    vector<double> norms(K);
    for (int j = 0; j < K; j++) {
        double s = 0;
        for (int k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        norms[j] = s;
    }
    vector<double> cbuf, wbuf;
    if (update) { cbuf.assign((size_t)K * d, 0.0); wbuf.assign(K, 0.0); }
    vector<double> dist(K);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < K; j++) {
            double dot = 0;
            for (int k = 0; k < d; k++) dot += X[(size_t)i * d + k] * cold[j * d + k];
            dist[j] = norms[j] + (-2.0) * dot;
        }
        double mn = dist[0];
        int label = 0;
        for (int j = 1; j < K; j++) if (dist[j] < mn) { mn = dist[j]; label = j; }
        labels[i] = label;
        if (update) {
            wbuf[label] += 1.0;
            for (int k = 0; k < d; k++) cbuf[label * d + k] += X[(size_t)i * d + k] * 1.0;
        }
    }
    if (!update) return;
    for (int j = 0; j < K; j++) {
        w[j] = 0.0 + wbuf[j];
        for (int k = 0; k < d; k++) cnew[j * d + k] = 0.0 + cbuf[j * d + k];
    }
    // relocate empty clusters
    vector<int> empty;
    for (int j = 0; j < K; j++) if (w[j] == 0) empty.push_back(j);
    int n_empty = (int)empty.size();
    if (n_empty > 0) {
        vector<double> distances(n), tmp(d);
        for (int i = 0; i < n; i++) {
            int l = labels[i];
            for (int k = 0; k < d; k++) {
                double t = X[(size_t)i * d + k] - cold[l * d + k];
                tmp[k] = t * t;
            }
            distances[i] = pairwise_sum(tmp.data(), d);
        }
        vector<long> ts(n);
        for (int i = 0; i < n; i++) ts[i] = i;
        introselect(distances.data(), ts.data(), n, n - n_empty);
        double mx = distances[0];
        for (int i = 1; i < n; i++) if (distances[i] > mx || std::isnan(distances[i])) mx = distances[i];
        if (!(mx == 0)) {
            for (int idx = 0; idx < n_empty; idx++) {
                int newc = empty[idx];
                long far = ts[n - 1 - idx];
                double wt = 1.0;
                int oldc = labels[far];
                for (int k = 0; k < d; k++) {
                    cnew[oldc * d + k] -= X[(size_t)far * d + k] * wt;
                    cnew[newc * d + k] = X[(size_t)far * d + k] * wt;
                }
                w[newc] = wt;
                w[oldc] -= wt;
            }
        }
    }
    // average centers
    int am = 0;
    for (int j = 1; j < K; j++) if (w[j] > w[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (w[j] > 0) {
            double alpha = 1.0 / w[j];
            for (int k = 0; k < d; k++) cnew[j * d + k] *= alpha;
        } else {
            for (int k = 0; k < d; k++) cnew[j * d + k] = cnew[am * d + k];
        }
    }
    for (int j = 0; j < K; j++) shift[j] = euclid(&cnew[j * d], &cold[j * d], d, false);
}

int main(int argc, char** argv) {
    if (argc < 3) { cerr << "usage: prog in_dir out_dir\n"; return 1; }
    string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2) throw runtime_error("X must be 2-d");
        if (Ia.ndim() != 2) throw runtime_error("init must be 2-d");
        if (Ma.size() != 1 || Ta.size() != 1) throw runtime_error("bad scalar");
        int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        int n = (int)Xa.shape[0], d = (int)Xa.shape[1];
        int K = (int)Ia.shape[0];
        if (K < 1) throw runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw runtime_error("max_iter must be >= 1");
        if (!(tol >= 0)) throw runtime_error("tol must be >= 0");
        if (n < 1) throw runtime_error("X has 0 samples");
        if (d < 1) throw runtime_error("X has 0 features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw runtime_error("X contains NaN or inf");
        if (n < K) throw runtime_error("n_samples should be >= n_clusters");
        // tolerance
        double tolv = 0;
        if (tol != 0) {
            vector<double> var(d);
            for (int k = 0; k < d; k++) {
                double s = 0;
                for (int i = 0; i < n; i++) s += Xa.data[(size_t)i * d + k];
                double m = s / n;
                double ss = 0;
                for (int i = 0; i < n; i++) {
                    double t = Xa.data[(size_t)i * d + k] - m;
                    ss += t * t;
                }
                var[k] = ss / n;
            }
            tolv = (pairwise_sum(var.data(), d) / d) * tol;
        }
        if (Ia.shape[1] != (size_t)d) throw runtime_error("init shape mismatch");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init contains NaN or inf");

        Ctx c;
        c.n = n; c.d = d; c.K = K;
        c.X = Xa.data;
        vector<double> xmean(d);
        for (int k = 0; k < d; k++) {
            double s = 0;
            for (int i = 0; i < n; i++) s += c.X[(size_t)i * d + k];
            xmean[k] = s / n;
        }
        for (int i = 0; i < n; i++)
            for (int k = 0; k < d; k++) c.X[(size_t)i * d + k] -= xmean[k];
        vector<double> centers = Ia.data;
        for (int j = 0; j < K; j++)
            for (int k = 0; k < d; k++) centers[j * d + k] -= xmean[k];

        vector<double> centers_new((size_t)K * d, 0.0);
        vector<int32_t> labels(n, -1), labels_old(n, -1);
        vector<double> w(K, 0.0), shift(K, 0.0);
        bool strict = false;
        int64_t it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd_iter(c, centers, centers_new, w, labels, shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            vector<double> sq(K);
            for (int j = 0; j < K; j++) sq[j] = shift[j] * shift[j];
            double tot = pairwise_sum(sq.data(), K);
            if (tot <= tolv) break;
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            vector<double> dummy;
            lloyd_iter(c, centers, centers, w, labels, shift, false);
        }
        double inertia = 0.0;
        for (int i = 0; i < n; i++) {
            double sqd = euclid(&c.X[(size_t)i * d], &centers[labels[i] * d], d, true);
            inertia += sqd * 1.0;
        }
        for (int j = 0; j < K; j++)
            for (int k = 0; k < d; k++) centers[j * d + k] += xmean[k];

        npy::Array<int32_t> lo;
        lo.shape = {(size_t)n};
        lo.data = labels;
        npy::Array<double> co;
        co.shape = {(size_t)K, (size_t)d};
        co.data = centers;
        npy::save(out + "/out_0.npy", lo);
        npy::save(out + "/out_1.npy", co);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<int64_t>(out + "/out_3.npy", it + 1);
    } catch (const exception& e) {
        cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```