```cpp
#include "npy.hpp"
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <string>

typedef std::int64_t i64;

static double pairwise_sum(const double* a, i64 n, i64 stride) {
    if (n < 8) {
        double res = 0.;
        for (i64 i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j * stride];
        i64 i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        i64 n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

// ---------- numpy introselect (arg version) ----------
static const double* gv;
#define VV(x) gv[ts[x]]
#define SWP(a, b) { i64 _t = ts[a]; ts[a] = ts[b]; ts[b] = _t; }

static int msb(i64 n) { int d = 0; while (n >>= 1) d++; return d; }

static void dumb_select(i64* ts, i64 num, i64 kth) {
    for (i64 i = 0; i <= kth; i++) {
        i64 minidx = i; double minval = VV(i);
        for (i64 k = i + 1; k < num; k++) {
            if (VV(k) < minval) { minidx = k; minval = VV(k); }
        }
        SWP(i, minidx);
    }
}
static void median3_swap(i64* ts, i64 low, i64 mid, i64 high) {
    if (VV(high) < VV(mid)) SWP(high, mid);
    if (VV(high) < VV(low)) SWP(high, low);
    if (VV(low) < VV(mid)) SWP(low, mid);
    SWP(mid, low + 1);
}
static void unguarded_partition(i64* ts, double pivot, i64* ll, i64* hh) {
    for (;;) {
        do { (*ll)++; } while (VV(*ll) < pivot);
        do { (*hh)--; } while (pivot < VV(*hh));
        if (*hh < *ll) break;
        SWP(*ll, *hh);
    }
}
static i64 median5(i64* ts) {
    if (VV(1) < VV(0)) SWP(1, 0);
    if (VV(4) < VV(3)) SWP(4, 3);
    if (VV(3) < VV(0)) SWP(3, 0);
    if (VV(4) < VV(1)) SWP(4, 1);
    if (VV(2) < VV(1)) SWP(2, 1);
    if (VV(3) < VV(2)) {
        if (VV(3) < VV(1)) return 1; else return 3;
    }
    return 2;
}
static void introselect(i64* ts, i64 num, i64 kth);
static i64 median_of_median5(i64* ts, i64 num) {
    i64 right = num - 1;
    i64 nmed = (right + 1) / 5;
    i64 i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        i64 m = median5(ts + subleft);
        SWP(subleft + m, i);
    }
    if (nmed > 2) introselect(ts, nmed, nmed / 2);
    return nmed / 2;
}
static void introselect(i64* ts, i64 num, i64 kth) {
    i64 low = 0, high = num - 1;
    if (kth - low < 3) {
        dumb_select(ts + low, high - low + 1, kth - low);
        return;
    } else if (kth == num - 1) {
        i64 maxidx = low; double maxval = VV(low);
        for (i64 k = low + 1; k < num; k++) {
            if (!(VV(k) <= maxval)) { maxidx = k; maxval = VV(k); }
        }
        SWP(kth, maxidx);
        return;
    }
    int depth_limit = msb(num) * 2;
    for (; low + 1 < high;) {
        i64 ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            i64 mid = low + (high - low) / 2;
            median3_swap(ts, low, mid, high);
        } else {
            i64 mid = ll + median_of_median5(ts + ll, hh - ll);
            SWP(mid, low);
            ll--; hh++;
        }
        depth_limit--;
        unguarded_partition(ts, VV(low), &ll, &hh);
        SWP(low, hh);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (low + 1 == high) {
        if (VV(high) < VV(low)) SWP(high, low);
    }
}

// ---------- kmeans ----------
static i64 n, d, K;
static std::vector<double> X;

static double euclid_sq(const double* a, const double* b, i64 nf) {
    i64 q = nf / 4, rem = nf % 4;
    double result = 0;
    for (i64 i = 0; i < q; i++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (i64 i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return result;
}

static void lloyd_iter(const std::vector<double>& cold, std::vector<double>& cnew,
                       std::vector<double>& w, std::vector<std::int32_t>& labels,
                       std::vector<double>& shift, bool update) {
    std::vector<double> cn(K);
    for (i64 j = 0; j < K; j++) {
        double s = 0;
        for (i64 k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        cn[j] = s;
    }
    if (update) {
        std::fill(cnew.begin(), cnew.end(), 0.0);
        std::fill(w.begin(), w.end(), 0.0);
    }
    std::vector<double> pd(K);
    for (i64 i = 0; i < n; i++) {
        const double* xi = &X[i * d];
        for (i64 j = 0; j < K; j++) {
            double dot = 0;
            for (i64 k = 0; k < d; k++) dot += xi[k] * cold[j * d + k];
            pd[j] = -2.0 * dot + cn[j];
        }
        double mn = pd[0]; int lab = 0;
        for (i64 j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = (int)j; }
        labels[i] = lab;
        if (update) {
            w[lab] += 1.0;
            for (i64 k = 0; k < d; k++) cnew[lab * d + k] += xi[k] * 1.0;
        }
    }
    if (!update) return;
    // relocate empty clusters
    std::vector<i64> empty;
    for (i64 j = 0; j < K; j++) if (w[j] == 0) empty.push_back(j);
    i64 ne = (i64)empty.size();
    if (ne > 0) {
        std::vector<double> dist(n), tmp(d);
        for (i64 i = 0; i < n; i++) {
            for (i64 k = 0; k < d; k++) {
                double t = X[i * d + k] - cold[labels[i] * d + k];
                tmp[k] = t * t;
            }
            dist[i] = pairwise_sum(tmp.data(), d, 1);
        }
        std::vector<i64> ts(n);
        for (i64 i = 0; i < n; i++) ts[i] = i;
        gv = dist.data();
        introselect(ts.data(), n, n - ne);
        double mx = dist[0];
        for (i64 i = 1; i < n; i++) if (dist[i] > mx) mx = dist[i];
        if (!(mx == 0)) {
            for (i64 idx = 0; idx < ne; idx++) {
                i64 nc = empty[idx];
                i64 far = ts[n - 1 - idx];
                double weight = 1.0;
                i64 oc = labels[far];
                for (i64 k = 0; k < d; k++) {
                    cnew[oc * d + k] -= X[far * d + k] * weight;
                    cnew[nc * d + k] = X[far * d + k] * weight;
                }
                w[nc] = weight;
                w[oc] -= weight;
            }
        }
    }
    for (i64 j = 0; j < K; j++) {
        if (w[j] > 0) {
            double alpha = 1.0 / w[j];
            for (i64 k = 0; k < d; k++) cnew[j * d + k] *= alpha;
        }
    }
    for (i64 j = 0; j < K; j++) shift[j] = std::sqrt(euclid_sq(&cnew[j * d], &cold[j * d], d));
}

int main(int argc, char** argv) {
    try {
        if (argc < 3) throw std::runtime_error("usage");
        std::string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<i64>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        i64 max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (Ia.ndim() != 2) throw std::runtime_error("init must be 2d");
        K = (i64)Ia.shape[0];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (!(tol >= 0)) throw std::runtime_error("tol must be >= 0");
        if (Xa.ndim() != 2) throw std::runtime_error("X must be 2d");
        n = (i64)Xa.shape[0]; d = (i64)Xa.shape[1];
        if (n < 1) throw std::runtime_error("need at least 1 sample");
        if (d < 1) throw std::runtime_error("need at least 1 feature");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X non-finite");
        if (n < K) throw std::runtime_error("n_samples < n_clusters");
        X = Xa.data;
        // tolerance on uncentered X
        double _tol;
        std::vector<double> mean(d, 0.0);
        auto colsum = [&](const std::vector<double>& A, std::vector<double>& res) {
            if (d == 1) { res[0] = pairwise_sum(A.data(), n, 1); }
            else {
                std::fill(res.begin(), res.end(), 0.0);
                for (i64 i = 0; i < n; i++)
                    for (i64 k = 0; k < d; k++) res[k] += A[i * d + k];
            }
        };
        colsum(X, mean);
        for (i64 k = 0; k < d; k++) mean[k] = mean[k] / (double)n;
        if (tol == 0) _tol = 0;
        else {
            std::vector<double> sq(n * d);
            for (i64 i = 0; i < n; i++)
                for (i64 k = 0; k < d; k++) {
                    double t = X[i * d + k] - mean[k];
                    sq[i * d + k] = t * t;
                }
            std::vector<double> var(d);
            colsum(sq, var);
            for (i64 k = 0; k < d; k++) var[k] = var[k] / (double)n;
            double mv = pairwise_sum(var.data(), d, 1) / (double)d;
            _tol = mv * tol;
        }
        // init validation
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init non-finite");
        if ((i64)Ia.shape[1] != d) throw std::runtime_error("init shape mismatch");
        std::vector<double> centers = Ia.data;
        for (i64 i = 0; i < n; i++)
            for (i64 k = 0; k < d; k++) X[i * d + k] -= mean[k];
        for (i64 j = 0; j < K; j++)
            for (i64 k = 0; k < d; k++) centers[j * d + k] -= mean[k];

        std::vector<double> cnew(K * d, 0.0), w(K, 0.0), shift(K, 0.0);
        std::vector<std::int32_t> labels(n, -1), labels_old(n, -1);
        bool strict = false;
        i64 n_iter = 0;
        for (i64 it = 0; it < max_iter; it++) {
            n_iter = it + 1;
            lloyd_iter(centers, cnew, w, labels, shift, true);
            std::swap(centers, cnew);
            if (labels == labels_old) { strict = true; break; }
            else {
                std::vector<double> s2(K);
                for (i64 j = 0; j < K; j++) s2[j] = shift[j] * shift[j];
                double tot = pairwise_sum(s2.data(), K, 1);
                if (tot <= _tol) break;
            }
            labels_old = labels;
        }
        if (!strict) {
            std::vector<double> dummy;
            lloyd_iter(centers, dummy, w, labels, shift, false);
        }
        double inertia = 0;
        for (i64 i = 0; i < n; i++)
            inertia += euclid_sq(&X[i * d], &centers[labels[i] * d], d) * 1.0;
        for (i64 j = 0; j < K; j++)
            for (i64 k = 0; k < d; k++) centers[j * d + k] += mean[k];

        npy::Array<std::int32_t> L; L.shape = {(std::size_t)n}; L.data = labels;
        npy::Array<double> C; C.shape = {(std::size_t)K, (std::size_t)d}; C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar(out + "/out_2.npy", inertia);
        npy::save_scalar(out + "/out_3.npy", (i64)n_iter);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
```