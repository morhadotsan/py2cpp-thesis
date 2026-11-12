```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <string>
#include <algorithm>
#include <stdexcept>
#include <numeric>

using namespace std;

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

static double eucl(const double* a, const double* b, int d, bool squared) {
    int n4 = d / 4, rem = d % 4;
    double result = 0;
    for (int t = 0; t < n4; t++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static double sqnorm_einsum(const double* a, int d) {
    double l0 = 0.0, l1 = 0.0;
    for (int k = 0; k < d; k++) {
        if (k % 2 == 0) l0 = l0 + a[k] * a[k];
        else l1 = l1 + a[k] * a[k];
    }
    return l0 + l1;
}

// column-wise sum along axis 0
static vector<double> col_sum(const vector<double>& A, int n, int d) {
    vector<double> s(d, 0.0);
    if (d == 1) {
        s[0] = reduce_sum(A.data(), n, 1);
    } else {
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d; j++) s[j] = s[j] + A[(size_t)i * d + j];
    }
    return s;
}

struct KM {
    int n, d, K;
    const vector<double>* X;
};

static void lloyd(const KM& km, const vector<double>& cold, vector<double>& cnew, vector<double>& wic,
                  vector<int>& labels, vector<double>& shift, bool update) {
    int n = km.n, d = km.d, K = km.K;
    const vector<double>& X = *km.X;
    vector<double> norms(K);
    for (int j = 0; j < K; j++) norms[j] = sqnorm_einsum(&cold[(size_t)j * d], d);
    vector<double> cchunk, wchunk;
    if (update) { cchunk.assign((size_t)K * d, 0.0); wchunk.assign(K, 0.0); }
    for (int i = 0; i < n; i++) {
        const double* x = &X[(size_t)i * d];
        double mind = 0; int label = 0;
        for (int j = 0; j < K; j++) {
            const double* c = &cold[(size_t)j * d];
            double dot = 0.0;
            for (int k = 0; k < d; k++) dot += x[k] * c[k];
            double pd = norms[j] + (-2.0 * dot);
            if (j == 0) { mind = pd; label = 0; }
            else if (pd < mind) { mind = pd; label = j; }
        }
        labels[i] = label;
        if (update) {
            wchunk[label] += 1.0;
            for (int k = 0; k < d; k++) cchunk[(size_t)label * d + k] += x[k] * 1.0;
        }
    }
    if (!update) return;
    for (int j = 0; j < K; j++) {
        wic[j] = 0.0 + wchunk[j];
        for (int k = 0; k < d; k++) cnew[(size_t)j * d + k] = 0.0 + cchunk[(size_t)j * d + k];
    }
    // relocate empty clusters
    vector<int> empty;
    for (int j = 0; j < K; j++) if (wic[j] == 0) empty.push_back(j);
    if (!empty.empty()) {
        int ne = (int)empty.size();
        vector<double> dist(n);
        vector<double> tmp(d);
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < d; k++) {
                double v = X[(size_t)i * d + k] - cold[(size_t)labels[i] * d + k];
                tmp[k] = v * v;
            }
            dist[i] = reduce_sum(tmp.data(), d, 1);
        }
        double mx = dist[0];
        for (int i = 1; i < n; i++) if (dist[i] > mx) mx = dist[i];
        if (!(mx == 0)) {
            vector<int> order(n);
            iota(order.begin(), order.end(), 0);
            stable_sort(order.begin(), order.end(), [&](int a, int b) { return dist[a] < dist[b]; });
            for (int idx = 0; idx < ne; idx++) {
                int nc = empty[idx];
                int far = order[n - 1 - idx];
                double w = 1.0;
                int oc = labels[far];
                for (int k = 0; k < d; k++) {
                    cnew[(size_t)oc * d + k] -= X[(size_t)far * d + k] * w;
                    cnew[(size_t)nc * d + k] = X[(size_t)far * d + k] * w;
                }
                wic[nc] = w;
                wic[oc] -= w;
            }
        }
    }
    // average centers
    int am = 0;
    for (int j = 1; j < K; j++) if (wic[j] > wic[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (wic[j] > 0) {
            double alpha = 1.0 / wic[j];
            for (int k = 0; k < d; k++) cnew[(size_t)j * d + k] *= alpha;
        } else {
            for (int k = 0; k < d; k++) cnew[(size_t)j * d + k] = cnew[(size_t)am * d + k];
        }
    }
    for (int j = 0; j < K; j++) shift[j] = eucl(&cnew[(size_t)j * d], &cold[(size_t)j * d], d, false);
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage\n"); return 1; }
    string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2) throw runtime_error("X must be 2-d");
        if (Ia.ndim() != 2) throw runtime_error("init must be 2-d");
        if (Ma.size() != 1 || Ta.size() != 1) throw runtime_error("bad scalar");
        long long max_iter = Ma.data[0];
        double tol = Ta.data[0];
        int n = (int)Xa.shape[0], d = (int)Xa.shape[1];
        int K = (int)Ia.shape[0];
        if (K < 1) throw runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw runtime_error("max_iter must be >= 1");
        if (!(tol >= 0) || std::isinf(tol)) { if (!(tol >= 0)) throw runtime_error("tol invalid"); }
        if (n < 1) throw runtime_error("0 samples");
        if (d < 1) throw runtime_error("0 features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw runtime_error("X non-finite");
        if (n < K) throw runtime_error("n_samples < n_clusters");
        if ((int)Ia.shape[1] < 1) throw runtime_error("init 0 features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init non-finite");
        if ((int)Ia.shape[1] != d) throw runtime_error("init features mismatch");

        vector<double> X = Xa.data;
        // tolerance
        double tol_ = 0.0;
        if (tol != 0) {
            vector<double> s = col_sum(X, n, d);
            vector<double> mean(d);
            for (int j = 0; j < d; j++) mean[j] = s[j] / (double)n;
            vector<double> sq((size_t)n * d);
            for (int i = 0; i < n; i++)
                for (int j = 0; j < d; j++) {
                    double v = X[(size_t)i * d + j] - mean[j];
                    sq[(size_t)i * d + j] = v * v;
                }
            vector<double> vs = col_sum(sq, n, d);
            vector<double> var(d);
            for (int j = 0; j < d; j++) var[j] = vs[j] / (double)n;
            double mv = reduce_sum(var.data(), d, 1) / (double)d;
            tol_ = mv * tol;
        }
        // center
        vector<double> s = col_sum(X, n, d);
        vector<double> Xmean(d);
        for (int j = 0; j < d; j++) Xmean[j] = s[j] / (double)n;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < d; j++) X[(size_t)i * d + j] -= Xmean[j];
        vector<double> centers = Ia.data;
        for (int i = 0; i < K; i++)
            for (int j = 0; j < d; j++) centers[(size_t)i * d + j] -= Xmean[j];

        KM km{n, d, K, &X};
        vector<double> centers_new((size_t)K * d, 0.0);
        vector<int> labels(n, -1), labels_old(n, -1);
        vector<double> wic(K, 0.0), shift(K, 0.0);
        bool strict = false;
        long long i;
        for (i = 0; i < max_iter; i++) {
            lloyd(km, centers, centers_new, wic, labels, shift, true);
            swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            else {
                vector<double> sh2(K);
                for (int j = 0; j < K; j++) sh2[j] = shift[j] * shift[j];
                double tot = reduce_sum(sh2.data(), K, 1);
                if (tot <= tol_) break;
            }
            labels_old = labels;
        }
        if (i == max_iter) i = max_iter - 1;
        if (!strict) {
            vector<double> dummy;
            lloyd(km, centers, dummy, wic, labels, shift, false);
        }
        double inertia = 0.0;
        for (int r = 0; r < n; r++) {
            double sq = eucl(&X[(size_t)r * d], &centers[(size_t)labels[r] * d], d, true);
            inertia += sq * 1.0;
        }
        inertia = 0.0 + inertia;
        for (int a = 0; a < K; a++)
            for (int j = 0; j < d; j++) centers[(size_t)a * d + j] += Xmean[j];

        npy::Array<std::int32_t> L;
        L.shape = {(size_t)n};
        L.data.resize(n);
        for (int r = 0; r < n; r++) L.data[r] = labels[r];
        npy::Array<double> C;
        C.shape = {(size_t)K, (size_t)d};
        C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(i + 1));
    } catch (const exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
```