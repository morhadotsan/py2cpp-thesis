```cpp
#include "npy.hpp"
#include <vector>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <algorithm>
#include <numeric>
#include <string>
#include <stdexcept>

using namespace std;

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double eucl(const double* a, const double* b, int nf, bool squared) {
    int n = nf / 4, rem = nf % 4;
    double result = 0;
    for (int t = 0; t < n; t++) {
        result += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                  (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : sqrt(result);
}

// column sums along axis 0 (sequential, or pairwise if single feature)
static vector<double> colsum(const vector<double>& A, size_t n, size_t m) {
    vector<double> s(m, 0.0);
    if (m == 1) { s[0] = pairwise_sum(A.data(), (long)n); return s; }
    for (size_t j = 0; j < m; j++) s[j] = A[j];
    for (size_t i = 1; i < n; i++)
        for (size_t j = 0; j < m; j++) s[j] += A[i * m + j];
    return s;
}

int main(int argc, char** argv) {
    if (argc < 3) { cerr << "usage\n"; return 1; }
    try {
        string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) throw runtime_error("need 2d arrays");
        if (Ma.size() != 1 || Ta.size() != 1) throw runtime_error("bad scalars");
        size_t n = Xa.shape[0], m = Xa.shape[1];
        size_t K = Ia.shape[0];
        int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (K < 1) throw runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw runtime_error("max_iter must be >= 1");
        if (!(tol >= 0) || std::isinf(tol)) {
            if (!(tol >= 0)) throw runtime_error("tol invalid");
        }
        if (n < 1 || m < 1) throw runtime_error("empty X");
        for (double v : Xa.data) if (!std::isfinite(v)) throw runtime_error("X not finite");
        if (n < K) throw runtime_error("n_samples should be >= n_clusters");
        // tolerance
        double tolv;
        if (tol == 0) tolv = 0;
        else {
            vector<double> mu = colsum(Xa.data, n, m);
            for (auto& v : mu) v /= (double)n;
            vector<double> x(n * m);
            for (size_t i = 0; i < n; i++)
                for (size_t j = 0; j < m; j++) { double d = Xa.data[i * m + j] - mu[j]; x[i * m + j] = d * d; }
            vector<double> var = colsum(x, n, m);
            for (auto& v : var) v /= (double)n;
            double mv = pairwise_sum(var.data(), (long)m) / (double)m;
            tolv = mv * tol;
        }
        if (Ia.shape[1] != m) throw runtime_error("init shape mismatch");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init not finite");
        vector<double> X = Xa.data;
        vector<double> Xmean = colsum(X, n, m);
        for (auto& v : Xmean) v /= (double)n;
        for (size_t i = 0; i < n; i++) for (size_t j = 0; j < m; j++) X[i * m + j] -= Xmean[j];
        vector<double> centers = Ia.data;
        for (size_t i = 0; i < K; i++) for (size_t j = 0; j < m; j++) centers[i * m + j] -= Xmean[j];
        vector<double> centers_new(K * m, 0.0);
        vector<int32_t> labels(n, -1), labels_old(n, -1);
        vector<double> wic(K, 0.0), shift(K, 0.0);
        int nf = (int)m;

        auto lloyd = [&](const vector<double>& cold, vector<double>& cnew, bool update) {
            vector<double> cn(K);
            for (size_t j = 0; j < K; j++) {
                double s = 0; for (size_t k = 0; k < m; k++) s += cold[j * m + k] * cold[j * m + k];
                cn[j] = s;
            }
            if (update) { fill(cnew.begin(), cnew.end(), 0.0); fill(wic.begin(), wic.end(), 0.0); }
            vector<double> pd(K);
            for (size_t i = 0; i < n; i++) {
                for (size_t j = 0; j < K; j++) {
                    double dot = 0;
                    for (size_t k = 0; k < m; k++) dot += X[i * m + k] * cold[j * m + k];
                    pd[j] = -2.0 * dot + cn[j];
                }
                double mn = pd[0]; int lab = 0;
                for (size_t j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = (int)j; }
                labels[i] = lab;
                if (update) {
                    wic[lab] += 1.0;
                    for (size_t k = 0; k < m; k++) cnew[lab * m + k] += X[i * m + k] * 1.0;
                }
            }
            if (!update) return;
            // relocate empty clusters
            vector<int> empty;
            for (size_t j = 0; j < K; j++) if (wic[j] == 0) empty.push_back((int)j);
            if (!empty.empty()) {
                vector<double> dist(n);
                for (size_t i = 0; i < n; i++) {
                    vector<double> t(m);
                    for (size_t k = 0; k < m; k++) { double d = X[i * m + k] - cold[labels[i] * m + k]; t[k] = d * d; }
                    dist[i] = pairwise_sum(t.data(), (long)m);
                }
                double mx = *max_element(dist.begin(), dist.end());
                if (!(mx == 0)) {
                    vector<int> idx(n); iota(idx.begin(), idx.end(), 0);
                    stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return dist[a] > dist[b]; });
                    for (size_t e = 0; e < empty.size(); e++) {
                        int nc = empty[e];
                        int fi = idx[e];
                        double w = 1.0;
                        int oc = labels[fi];
                        for (size_t k = 0; k < m; k++) {
                            cnew[oc * m + k] -= X[fi * m + k] * w;
                            cnew[nc * m + k] = X[fi * m + k] * w;
                        }
                        wic[nc] = w;
                        wic[oc] -= w;
                    }
                }
            }
            // average
            size_t am = 0;
            for (size_t j = 1; j < K; j++) if (wic[j] > wic[am]) am = j;
            for (size_t j = 0; j < K; j++) {
                if (wic[j] > 0) {
                    double alpha = 1.0 / wic[j];
                    for (size_t k = 0; k < m; k++) cnew[j * m + k] *= alpha;
                } else {
                    for (size_t k = 0; k < m; k++) cnew[j * m + k] = cnew[am * m + k];
                }
            }
            for (size_t j = 0; j < K; j++) shift[j] = eucl(&cnew[j * m], &cold[j * m], nf, false);
        };

        bool strict = false;
        int64_t it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd(centers, centers_new, true);
            swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            else {
                vector<double> sq(K);
                for (size_t j = 0; j < K; j++) sq[j] = shift[j] * shift[j];
                double tot = pairwise_sum(sq.data(), (long)K);
                if (tot <= tolv) break;
            }
            labels_old = labels;
        }
        int64_t n_iter;
        if (it == max_iter) n_iter = max_iter; else n_iter = it + 1;
        if (!strict) {
            vector<double> dummy;
            lloyd(centers, dummy, false);
        }
        double inertia = 0.0;
        for (size_t i = 0; i < n; i++) {
            double sd = eucl(&X[i * m], &centers[labels[i] * m], nf, true);
            inertia += sd * 1.0;
        }
        for (size_t j = 0; j < K; j++) for (size_t k = 0; k < m; k++) centers[j * m + k] += Xmean[k];

        npy::Array<int32_t> L; L.shape = {n}; L.data = labels;
        npy::Array<double> C; C.shape = {K, m}; C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar(out + "/out_2.npy", inertia);
        npy::save_scalar(out + "/out_3.npy", (int64_t)n_iter);
    } catch (const exception& e) {
        cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```