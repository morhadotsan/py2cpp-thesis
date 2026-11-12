```cpp
#include "npy.hpp"
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <string>

typedef std::ptrdiff_t idx_t;

static double pairwise_sum(const double* a, idx_t n, idx_t stride) {
    if (n < 8) {
        double res = 0.;
        for (idx_t i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j * stride];
        idx_t i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        idx_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

// numpy sum along axis 0 of C-contiguous (n,d)
static std::vector<double> sum_axis0(const std::vector<double>& M, idx_t n, idx_t d) {
    std::vector<double> out(d, 0.0);
    if (d == 1) {
        out[0] = 0.0 + pairwise_sum(M.data(), n, 1);
    } else {
        for (idx_t i = 0; i < n; i++)
            for (idx_t j = 0; j < d; j++) out[j] += M[i * d + j];
    }
    return out;
}

static double euclid(const double* a, const double* b, idx_t nf, bool squared) {
    double result = 0;
    idx_t n = nf / 4, rem = nf % 4;
    for (idx_t i = 0; i < n; i++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (idx_t i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

// ---- numpy argpartition (generic introselect, arg version) ----
static const double* gv;
static inline bool lessv(idx_t a, idx_t b) { return gv[a] < gv[b]; }
#define VAL(t, x) gv[(t)[x]]

static void dumb_select(idx_t* t, idx_t num, idx_t kth) {
    for (idx_t i = 0; i <= kth; i++) {
        idx_t minidx = i; double minval = VAL(t, i);
        for (idx_t k = i + 1; k < num; k++) {
            if (VAL(t, k) < minval) { minidx = k; minval = VAL(t, k); }
        }
        std::swap(t[i], t[minidx]);
    }
}
static void median3_swap(idx_t* t, idx_t low, idx_t mid, idx_t high) {
    if (VAL(t, high) < VAL(t, mid)) std::swap(t[high], t[mid]);
    if (VAL(t, high) < VAL(t, low)) std::swap(t[high], t[low]);
    if (VAL(t, low) < VAL(t, mid)) std::swap(t[low], t[mid]);
    std::swap(t[mid], t[low + 1]);
}
static idx_t median5(idx_t* t) {
    if (VAL(t, 1) < VAL(t, 0)) std::swap(t[1], t[0]);
    if (VAL(t, 4) < VAL(t, 3)) std::swap(t[4], t[3]);
    if (VAL(t, 3) < VAL(t, 0)) std::swap(t[3], t[0]);
    if (VAL(t, 4) < VAL(t, 1)) std::swap(t[4], t[1]);
    if (VAL(t, 2) < VAL(t, 1)) std::swap(t[2], t[1]);
    if (VAL(t, 3) < VAL(t, 2)) {
        if (VAL(t, 3) < VAL(t, 1)) return 1;
        return 3;
    }
    return 2;
}
static void unguarded_partition(idx_t* t, double pivot, idx_t* ll, idx_t* hh) {
    for (;;) {
        do { (*ll)++; } while (VAL(t, *ll) < pivot);
        do { (*hh)--; } while (pivot < VAL(t, *hh));
        if (*hh < *ll) break;
        std::swap(t[*ll], t[*hh]);
    }
}
static void introselect(idx_t* t, idx_t num, idx_t kth);
static idx_t median_of_median5(idx_t* t, idx_t num) {
    idx_t right = num - 1;
    idx_t nmed = (right + 1) / 5;
    idx_t i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        idx_t m = median5(t + subleft);
        std::swap(t[subleft + m], t[i]);
    }
    if (nmed > 2) introselect(t, nmed, nmed / 2);
    return nmed / 2;
}
static int msb(idx_t unum) { int d = 0; while (unum >>= 1) d++; return d; }
static void introselect(idx_t* t, idx_t num, idx_t kth) {
    idx_t low = 0, high = num - 1;
    if (kth - low < 3) {
        dumb_select(t + low, high - low + 1, kth - low);
        return;
    } else if (kth == num - 1) {
        idx_t maxidx = low; double maxval = VAL(t, low);
        for (idx_t k = low + 1; k < num; k++) {
            if (!(VAL(t, k) < maxval)) { maxidx = k; maxval = VAL(t, k); }
        }
        std::swap(t[kth], t[maxidx]);
        return;
    }
    int depth_limit = msb(num) * 2;
    for (; low + 1 < high;) {
        idx_t ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            idx_t mid = low + (high - low) / 2;
            median3_swap(t, low, mid, high);
        } else {
            idx_t mid = ll + median_of_median5(t + ll, hh - ll);
            std::swap(t[mid], t[low]);
            ll--; hh++;
        }
        depth_limit--;
        unguarded_partition(t, VAL(t, low), &ll, &hh);
        std::swap(t[low], t[hh]);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (low + 1 == high) {
        if (VAL(t, high) < VAL(t, low)) std::swap(t[high], t[low]);
    }
}

struct State {
    idx_t n, d, k;
    const std::vector<double>* X;
};

static void lloyd_iter(const State& s, const std::vector<double>& centers_old, std::vector<double>* centers_new,
                       std::vector<double>& weights, std::vector<std::int32_t>& labels,
                       std::vector<double>& center_shift, bool update) {
    const idx_t n = s.n, d = s.d, K = s.k;
    const std::vector<double>& X = *s.X;
    if (update) {
        std::fill(centers_new->begin(), centers_new->end(), 0.0);
        std::fill(weights.begin(), weights.end(), 0.0);
    }
    std::vector<double> csq(K);
    for (idx_t j = 0; j < K; j++) {
        double r = 0;
        for (idx_t f = 0; f < d; f++) r += centers_old[j * d + f] * centers_old[j * d + f];
        csq[j] = r;
    }
    std::vector<double> pd(K);
    for (idx_t i = 0; i < n; i++) {
        for (idx_t j = 0; j < K; j++) {
            double dot = 0;
            for (idx_t f = 0; f < d; f++) dot += X[i * d + f] * centers_old[j * d + f];
            pd[j] = csq[j] + (-2.0) * dot;
        }
        double mn = pd[0]; std::int32_t lab = 0;
        for (idx_t j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = (std::int32_t)j; }
        labels[i] = lab;
        if (update) {
            weights[lab] += 1.0;
            for (idx_t f = 0; f < d; f++) (*centers_new)[lab * d + f] += X[i * d + f] * 1.0;
        }
    }
    if (!update) return;
    std::vector<double>& cn = *centers_new;
    // relocate empty clusters
    idx_t n_empty = 0;
    for (idx_t j = 0; j < K; j++) if (weights[j] == 0) n_empty++;
    if (n_empty > 0) {
        std::vector<idx_t> empty;
        for (idx_t j = 0; j < K; j++) if (weights[j] == 0) empty.push_back(j);
        std::vector<double> dist(n);
        std::vector<double> row(d);
        for (idx_t i = 0; i < n; i++) {
            for (idx_t f = 0; f < d; f++) {
                double t = X[i * d + f] - centers_old[(idx_t)labels[i] * d + f];
                row[f] = t * t;
            }
            dist[i] = 0.0 + pairwise_sum(row.data(), d, 1);
        }
        std::vector<idx_t> tos(n);
        for (idx_t i = 0; i < n; i++) tos[i] = i;
        gv = dist.data();
        introselect(tos.data(), n, n - n_empty);
        for (idx_t idx = 0; idx < n_empty; idx++) {
            idx_t newc = empty[idx];
            idx_t far = tos[n - 1 - idx];
            double w = 1.0;
            idx_t oldc = labels[far];
            for (idx_t f = 0; f < d; f++) {
                cn[oldc * d + f] -= X[far * d + f] * w;
                cn[newc * d + f] = X[far * d + f] * w;
            }
            weights[newc] = w;
            weights[oldc] -= w;
        }
    }
    // average
    for (idx_t j = 0; j < K; j++) {
        if (weights[j] > 0) {
            double alpha = 1.0 / weights[j];
            for (idx_t f = 0; f < d; f++) cn[j * d + f] *= alpha;
        }
    }
    for (idx_t j = 0; j < K; j++)
        center_shift[j] = euclid(&cn[j * d], &centers_old[j * d], d, false);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage\n"; return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        if (Ia.ndim() < 1) throw std::runtime_error("init must be array");
        idx_t K = (idx_t)Ia.shape[0];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        std::int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (!(tol >= 0)) throw std::runtime_error("tol must be >= 0");
        if (Xa.ndim() != 2) throw std::runtime_error("X must be 2d");
        idx_t n = (idx_t)Xa.shape[0], d = (idx_t)Xa.shape[1];
        if (n < 1 || d < 1) throw std::runtime_error("X empty");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X not finite");
        if (n < K) throw std::runtime_error("n_samples < n_clusters");
        if (Ia.ndim() != 2) throw std::runtime_error("init must be 2d");
        if (Ia.shape[1] < 1) throw std::runtime_error("init no features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init not finite");
        if ((idx_t)Ia.shape[1] != d) throw std::runtime_error("init feature mismatch");

        std::vector<double> X = Xa.data;
        // tolerance
        std::vector<double> s = sum_axis0(X, n, d);
        std::vector<double> mean(d);
        for (idx_t j = 0; j < d; j++) mean[j] = s[j] / (double)n;
        double tol_eff;
        if (tol == 0) tol_eff = 0;
        else {
            std::vector<double> sq(n * d);
            for (idx_t i = 0; i < n; i++)
                for (idx_t j = 0; j < d; j++) {
                    double t = X[i * d + j] - mean[j];
                    sq[i * d + j] = t * t;
                }
            std::vector<double> vs = sum_axis0(sq, n, d);
            for (idx_t j = 0; j < d; j++) vs[j] = vs[j] / (double)n;
            double mv = (0.0 + pairwise_sum(vs.data(), d, 1)) / (double)d;
            tol_eff = mv * tol;
        }
        for (idx_t i = 0; i < n; i++)
            for (idx_t j = 0; j < d; j++) X[i * d + j] -= mean[j];
        std::vector<double> centers = Ia.data;
        for (idx_t i = 0; i < K; i++)
            for (idx_t j = 0; j < d; j++) centers[i * d + j] -= mean[j];

        State st{n, d, K, &X};
        std::vector<double> centers_new(K * d, 0.0);
        std::vector<std::int32_t> labels(n, -1), labels_old(n, -1);
        std::vector<double> weights(K, 0.0), shift(K, 0.0);
        bool strict = false;
        std::int64_t i;
        for (i = 0; i < max_iter; i++) {
            lloyd_iter(st, centers, &centers_new, weights, labels, shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            std::vector<double> s2(K);
            for (idx_t j = 0; j < K; j++) s2[j] = shift[j] * shift[j];
            double tot = 0.0 + pairwise_sum(s2.data(), K, 1);
            if (tot <= tol_eff) break;
            labels_old = labels;
        }
        if (i == max_iter) i = max_iter - 1;
        if (!strict) {
            lloyd_iter(st, centers, nullptr, weights, labels, shift, false);
        }
        double inertia = 0.0;
        for (idx_t r = 0; r < n; r++) {
            idx_t j = labels[r];
            inertia += euclid(&X[r * d], &centers[j * d], d, true) * 1.0;
        }
        for (idx_t a = 0; a < K; a++)
            for (idx_t j = 0; j < d; j++) centers[a * d + j] += mean[j];

        npy::Array<std::int32_t> L; L.shape = {(std::size_t)n}; L.data = labels;
        npy::Array<double> C; C.shape = {(std::size_t)K, (std::size_t)d}; C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(i + 1));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```