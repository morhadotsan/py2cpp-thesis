```cpp
#include "npy.hpp"
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <string>

using std::vector;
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

// ---------------- numpy introselect (arg version) ----------------
static void dumb_select(const double* v, i64* ts, i64 num, i64 kth) {
    for (i64 i = 0; i <= kth; i++) {
        i64 minidx = i;
        double minval = v[ts[i]];
        for (i64 k = i + 1; k < num; k++) {
            if (v[ts[k]] < minval) { minidx = k; minval = v[ts[k]]; }
        }
        std::swap(ts[i], ts[minidx]);
    }
}
static void median3_swap(const double* v, i64* ts, i64 low, i64 mid, i64 high) {
    if (v[ts[high]] < v[ts[mid]]) std::swap(ts[high], ts[mid]);
    if (v[ts[high]] < v[ts[low]]) std::swap(ts[high], ts[low]);
    if (v[ts[low]] < v[ts[mid]]) std::swap(ts[low], ts[mid]);
    std::swap(ts[mid], ts[low + 1]);
}
static i64 median5(const double* v, i64* ts) {
    if (v[ts[1]] < v[ts[0]]) std::swap(ts[1], ts[0]);
    if (v[ts[4]] < v[ts[3]]) std::swap(ts[4], ts[3]);
    if (v[ts[3]] < v[ts[0]]) std::swap(ts[3], ts[0]);
    if (v[ts[4]] < v[ts[1]]) std::swap(ts[4], ts[1]);
    if (v[ts[2]] < v[ts[1]]) std::swap(ts[2], ts[1]);
    if (v[ts[3]] < v[ts[2]]) {
        if (v[ts[3]] < v[ts[1]]) return 1;
        else return 3;
    }
    return 2;
}
static void unguarded_partition(const double* v, i64* ts, double pivot, i64* ll, i64* hh) {
    for (;;) {
        do { (*ll)++; } while (v[ts[*ll]] < pivot);
        do { (*hh)--; } while (pivot < v[ts[*hh]]);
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
static int get_msb(unsigned long long u) { int d = 0; while (u >>= 1) d++; return d; }
static void introselect(const double* v, i64* ts, i64 num, i64 kth) {
    i64 low = 0, high = num - 1;
    if (kth - low < 3) {
        dumb_select(v, ts + low, high - low + 1, kth - low);
        return;
    } else if (kth == num - 1) {
        i64 maxidx = low;
        double maxval = v[ts[low]];
        for (i64 k = low + 1; k < num; k++) {
            if (!(v[ts[k]] < maxval)) { maxidx = k; maxval = v[ts[k]]; }
        }
        std::swap(ts[kth], ts[maxidx]);
        return;
    }
    int depth_limit = get_msb((unsigned long long)num) * 2;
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
        if (v[ts[high]] < v[ts[low]]) std::swap(ts[high], ts[low]);
    }
}

// ---------------- kmeans pieces ----------------
static double euclid(const double* a, const double* b, int d, bool squared) {
    int n4 = d / 4, rem = d % 4;
    double result = 0;
    for (int t = 0; t < n4; t++) {
        result += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                  (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static void lloyd(const vector<double>& X, int n, int d, int K,
                  const vector<double>& cold, vector<double>* cnew,
                  vector<double>& wic, vector<std::int32_t>& labels,
                  vector<double>& shift, bool update) {
    vector<double> norms(K);
    for (int j = 0; j < K; j++) {
        double s = 0;
        for (int k = 0; k < d; k++) s += cold[(size_t)j * d + k] * cold[(size_t)j * d + k];
        norms[j] = s;
    }
    if (update) {
        std::fill(cnew->begin(), cnew->end(), 0.0);
        std::fill(wic.begin(), wic.end(), 0.0);
    }
    vector<double> pd(K);
    for (int i = 0; i < n; i++) {
        const double* x = &X[(size_t)i * d];
        for (int j = 0; j < K; j++) {
            double dot = 0;
            const double* c = &cold[(size_t)j * d];
            for (int k = 0; k < d; k++) dot += x[k] * c[k];
            pd[j] = norms[j] + (-2.0) * dot;
        }
        double mn = pd[0]; int label = 0;
        for (int j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; label = j; }
        labels[i] = label;
        if (update) {
            wic[label] += 1.0;
            for (int k = 0; k < d; k++) (*cnew)[(size_t)label * d + k] += x[k] * 1.0;
        }
    }
    if (!update) return;
    vector<double>& cn = *cnew;
    // relocate empty clusters
    vector<int> empty;
    for (int j = 0; j < K; j++) if (wic[j] == 0) empty.push_back(j);
    int n_empty = (int)empty.size();
    if (n_empty > 0) {
        vector<double> dist(n);
        for (int i = 0; i < n; i++) {
            const double* x = &X[(size_t)i * d];
            const double* c = &cold[(size_t)labels[i] * d];
            double s = 0;
            for (int k = 0; k < d; k++) { double t = x[k] - c[k]; s += t * t; }
            dist[i] = s;
        }
        vector<i64> ts(n);
        for (int i = 0; i < n; i++) ts[i] = i;
        introselect(dist.data(), ts.data(), n, (i64)n - n_empty);
        double mx = dist[0];
        for (int i = 1; i < n; i++) if (dist[i] > mx) mx = dist[i];
        if (!(mx == 0)) {
            for (int idx = 0; idx < n_empty; idx++) {
                int newc = empty[idx];
                int far = (int)ts[n - 1 - idx];
                double w = 1.0;
                int oldc = labels[far];
                for (int k = 0; k < d; k++) {
                    cn[(size_t)oldc * d + k] -= X[(size_t)far * d + k] * w;
                    cn[(size_t)newc * d + k] = X[(size_t)far * d + k] * w;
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
            for (int k = 0; k < d; k++) cn[(size_t)j * d + k] *= alpha;
        } else {
            for (int k = 0; k < d; k++) cn[(size_t)j * d + k] = cn[(size_t)am * d + k];
        }
    }
    for (int j = 0; j < K; j++)
        shift[j] = euclid(&cn[(size_t)j * d], &cold[(size_t)j * d], d, false);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<i64>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) throw std::runtime_error("expected 2-d arrays");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        int n = (int)Xa.shape[0], d = (int)Xa.shape[1];
        int K = (int)Ia.shape[0];
        i64 max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (std::isnan(tol) || tol < 0) throw std::runtime_error("tol must be >= 0");
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (d < 1) throw std::runtime_error("need at least 1 feature");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X not finite");
        if (n < K) throw std::runtime_error("n_samples should be >= n_clusters");
        if ((int)Ia.shape[1] != d) throw std::runtime_error("init shape mismatch");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init not finite");

        vector<double> X = Xa.data;
        vector<double> centers = Ia.data;

        // tolerance (on uncentered X)
        vector<double> mean(d, 0.0);
        for (int j = 0; j < d; j++) mean[j] = X[j];
        for (int i = 1; i < n; i++) for (int j = 0; j < d; j++) mean[j] += X[(size_t)i * d + j];
        for (int j = 0; j < d; j++) mean[j] = mean[j] / (double)n;
        double tol_s;
        if (tol == 0) tol_s = 0;
        else {
            vector<double> var(d);
            for (int j = 0; j < d; j++) { double t = X[j] - mean[j]; var[j] = t * t; }
            for (int i = 1; i < n; i++) for (int j = 0; j < d; j++) {
                double t = X[(size_t)i * d + j] - mean[j]; var[j] += t * t;
            }
            for (int j = 0; j < d; j++) var[j] = var[j] / (double)n;
            double mv = pairwise_sum(var.data(), d) / (double)d;
            tol_s = mv * tol;
        }
        // center
        for (int i = 0; i < n; i++) for (int j = 0; j < d; j++) X[(size_t)i * d + j] -= mean[j];
        for (int c = 0; c < K; c++) for (int j = 0; j < d; j++) centers[(size_t)c * d + j] -= mean[j];

        vector<double> centers_new(centers.size(), 0.0);
        vector<std::int32_t> labels(n, -1), labels_old(n, -1);
        vector<double> wic(K, 0.0), shift(K, 0.0);
        bool strict = false;
        i64 it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd(X, n, d, K, centers, &centers_new, wic, labels, shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            else {
                double tot = shift[0] * shift[0];
                for (int j = 1; j < K; j++) tot += shift[j] * shift[j];
                if (tot <= tol_s) break;
            }
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) lloyd(X, n, d, K, centers, nullptr, wic, labels, shift, false);
        double inertia = 0.0;
        for (int i = 0; i < n; i++) {
            double sq = euclid(&X[(size_t)i * d], &centers[(size_t)labels[i] * d], d, true);
            inertia += sq * 1.0;
        }
        for (int c = 0; c < K; c++) for (int j = 0; j < d; j++) centers[(size_t)c * d + j] += mean[j];

        npy::Array<std::int32_t> lo; lo.shape = {(size_t)n}; lo.data = labels;
        npy::Array<double> co; co.shape = {(size_t)K, (size_t)d}; co.data = centers;
        npy::save(out + "/out_0.npy", lo);
        npy::save(out + "/out_1.npy", co);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<i64>(out + "/out_3.npy", it + 1);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```