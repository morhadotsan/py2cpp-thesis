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

using std::int64_t;

static double pairwise_sum(const double* a, int64_t n) {
    if (n < 8) {
        double res = 0.;
        for (int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        int64_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}
static double np_sum(const double* a, int64_t n) { return 0.0 + pairwise_sum(a, n); }

// ---- numpy introselect (arg version) ----
static inline bool lt(double a, double b) { return a < b || (b != b && a == a); }

static void dumb_select(const double* v, int64_t* ts, int64_t num, int64_t kth) {
    for (int64_t i = 0; i <= kth; i++) {
        int64_t minidx = i;
        double minval = v[ts[i]];
        for (int64_t k = i + 1; k < num; k++) {
            if (lt(v[ts[k]], minval)) { minidx = k; minval = v[ts[k]]; }
        }
        std::swap(ts[i], ts[minidx]);
    }
}
static void median3_swap(const double* v, int64_t* ts, int64_t low, int64_t mid, int64_t high) {
    if (lt(v[ts[high]], v[ts[mid]])) std::swap(ts[high], ts[mid]);
    if (lt(v[ts[high]], v[ts[low]])) std::swap(ts[high], ts[low]);
    if (lt(v[ts[low]], v[ts[mid]])) std::swap(ts[low], ts[mid]);
    std::swap(ts[mid], ts[low + 1]);
}
static int64_t median5(const double* v, int64_t* ts) {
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
static void introselect(const double* v, int64_t* ts, int64_t num, int64_t kth);
static int64_t median_of_median5(const double* v, int64_t* ts, int64_t num) {
    int64_t right = num - 1;
    int64_t nmed = (right + 1) / 5;
    int64_t i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        int64_t m = median5(v, ts + subleft);
        std::swap(ts[subleft + m], ts[i]);
    }
    if (nmed > 2) introselect(v, ts, nmed, nmed / 2);
    return nmed / 2;
}
static void unguarded_partition(const double* v, int64_t* ts, double pivot, int64_t* ll, int64_t* hh) {
    for (;;) {
        do { (*ll)++; } while (lt(v[ts[*ll]], pivot));
        do { (*hh)--; } while (lt(pivot, v[ts[*hh]]));
        if (*hh < *ll) break;
        std::swap(ts[*ll], ts[*hh]);
    }
}
static int msb(uint64_t u) { int d = 0; while (u >>= 1) d++; return d; }
static void introselect(const double* v, int64_t* ts, int64_t num, int64_t kth) {
    int64_t low = 0, high = num - 1;
    if (kth - low < 3) { dumb_select(v, ts + low, high - low + 1, kth - low); return; }
    else if (kth == num - 1) {
        int64_t maxidx = low;
        double maxval = v[ts[low]];
        for (int64_t k = low + 1; k < num; k++) {
            if (!lt(v[ts[k]], maxval)) { maxidx = k; maxval = v[ts[k]]; }
        }
        std::swap(ts[kth], ts[maxidx]);
        return;
    }
    int depth_limit = msb((uint64_t)num) * 2;
    for (; low + 1 < high;) {
        int64_t ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            int64_t mid = low + (high - low) / 2;
            median3_swap(v, ts, low, mid, high);
        } else {
            int64_t mid = ll + median_of_median5(v, ts + ll, hh - ll);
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

static double euclid(const double* a, const double* b, int64_t nf, bool squared) {
    int64_t n = nf / 4, rem = nf % 4;
    double result = 0;
    for (int64_t i = 0; i < n; i++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int64_t i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (Ia.ndim() != 2) throw std::runtime_error("init must be 2d");
        int64_t K = (int64_t)Ia.shape[0];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (std::isnan(tol) || !(tol >= 0) || std::isinf(tol)) throw std::runtime_error("bad tol");
        if (Xa.ndim() != 2) throw std::runtime_error("X must be 2d");
        int64_t N = (int64_t)Xa.shape[0], D = (int64_t)Xa.shape[1];
        if (N < 1 || D < 1) throw std::runtime_error("empty X");
        for (double x : Xa.data) if (!std::isfinite(x)) throw std::runtime_error("X not finite");
        if (N < K) throw std::runtime_error("n_samples < n_clusters");
        int64_t ID = (int64_t)Ia.shape[1];
        if (ID < 1) throw std::runtime_error("init no features");
        for (double x : Ia.data) if (!std::isfinite(x)) throw std::runtime_error("init not finite");
        if (ID != D) throw std::runtime_error("init shape mismatch");

        std::vector<double> X = Xa.data;
        // tolerance
        double tol_ = 0.0;
        {
            std::vector<double> m(D, 0.0), var(D, 0.0);
            for (int64_t i = 0; i < N; i++) for (int64_t j = 0; j < D; j++) m[j] += X[i * D + j];
            for (int64_t j = 0; j < D; j++) m[j] = m[j] / (double)N;
            for (int64_t i = 0; i < N; i++) for (int64_t j = 0; j < D; j++) {
                double t = X[i * D + j] - m[j];
                var[j] += t * t;
            }
            for (int64_t j = 0; j < D; j++) var[j] = var[j] / (double)N;
            if (tol == 0) tol_ = 0.0;
            else tol_ = (np_sum(var.data(), D) / (double)D) * tol;
        }
        // mean subtract
        std::vector<double> mean(D, 0.0);
        for (int64_t i = 0; i < N; i++) for (int64_t j = 0; j < D; j++) mean[j] += X[i * D + j];
        for (int64_t j = 0; j < D; j++) mean[j] = mean[j] / (double)N;
        for (int64_t i = 0; i < N; i++) for (int64_t j = 0; j < D; j++) X[i * D + j] -= mean[j];
        std::vector<double> centers = Ia.data;
        for (int64_t i = 0; i < K; i++) for (int64_t j = 0; j < D; j++) centers[i * D + j] -= mean[j];

        std::vector<double> centers_new(K * D, 0.0);
        std::vector<int32_t> labels(N, -1), labels_old(N, -1);
        std::vector<double> weight(K, 0.0), shift(K, 0.0);

        auto lloyd = [&](const std::vector<double>& cold, std::vector<double>& cnew, bool update) {
            std::vector<double> cn(K);
            for (int64_t j = 0; j < K; j++) {
                double s = 0;
                for (int64_t k = 0; k < D; k++) s += cold[j * D + k] * cold[j * D + k];
                cn[j] = s;
            }
            std::vector<double> cchunk(K * D, 0.0), wchunk(K, 0.0);
            std::vector<double> pd(K);
            for (int64_t i = 0; i < N; i++) {
                const double* xi = &X[i * D];
                for (int64_t j = 0; j < K; j++) {
                    double dot = 0;
                    for (int64_t k = 0; k < D; k++) dot += xi[k] * cold[j * D + k];
                    pd[j] = cn[j] + (-2.0 * dot);
                }
                double mn = pd[0]; int32_t lab = 0;
                for (int64_t j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = (int32_t)j; }
                labels[i] = lab;
                if (update) {
                    wchunk[lab] += 1.0;
                    for (int64_t k = 0; k < D; k++) cchunk[lab * D + k] += xi[k] * 1.0;
                }
            }
            if (!update) return;
            for (int64_t j = 0; j < K; j++) {
                weight[j] = 0.0 + wchunk[j];
                for (int64_t k = 0; k < D; k++) cnew[j * D + k] = 0.0 + cchunk[j * D + k];
            }
            // relocate empty clusters
            std::vector<int64_t> empty;
            for (int64_t j = 0; j < K; j++) if (weight[j] == 0) empty.push_back(j);
            int64_t ne = (int64_t)empty.size();
            if (ne > 0) {
                std::vector<double> dist(N), tmp(D);
                for (int64_t i = 0; i < N; i++) {
                    int32_t l = labels[i];
                    for (int64_t k = 0; k < D; k++) {
                        double t = X[i * D + k] - cold[l * D + k];
                        tmp[k] = t * t;
                    }
                    dist[i] = np_sum(tmp.data(), D);
                }
                std::vector<int64_t> ts(N);
                for (int64_t i = 0; i < N; i++) ts[i] = i;
                introselect(dist.data(), ts.data(), N, N - ne);
                for (int64_t idx = 0; idx < ne; idx++) {
                    int64_t nid = empty[idx];
                    int64_t far = ts[N - 1 - idx];
                    double w = 1.0;
                    int32_t oid = labels[far];
                    for (int64_t k = 0; k < D; k++) {
                        cnew[oid * D + k] -= X[far * D + k] * w;
                        cnew[nid * D + k] = X[far * D + k] * w;
                    }
                    weight[nid] = w;
                    weight[oid] -= w;
                }
            }
            for (int64_t j = 0; j < K; j++) {
                if (weight[j] > 0) {
                    double alpha = 1.0 / weight[j];
                    for (int64_t k = 0; k < D; k++) cnew[j * D + k] *= alpha;
                }
            }
            for (int64_t j = 0; j < K; j++) shift[j] = euclid(&cnew[j * D], &cold[j * D], D, false);
        };

        bool strict = false;
        int64_t it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd(centers, centers_new, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            std::vector<double> sq(K);
            for (int64_t j = 0; j < K; j++) sq[j] = shift[j] * shift[j];
            double tot = np_sum(sq.data(), K);
            if (tot <= tol_) break;
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            std::vector<double> dummy = centers;
            lloyd(centers, dummy, false);
        }
        double inertia = 0.0;
        for (int64_t i = 0; i < N; i++) {
            int32_t j = labels[i];
            inertia += euclid(&X[i * D], &centers[j * D], D, true) * 1.0;
        }
        for (int64_t j = 0; j < K; j++) for (int64_t k = 0; k < D; k++) centers[j * D + k] += mean[k];

        npy::Array<int32_t> L; L.shape = {(size_t)N}; L.data = labels;
        npy::Array<double> C; C.shape = {(size_t)K, (size_t)D}; C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<int64_t>(out + "/out_3.npy", it + 1);
    } catch (const std::exception& e) {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```