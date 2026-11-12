```cpp
#include "npy.hpp"
#include <cmath>
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <cstdint>

static double pw(const double* a, long n) {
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
        return pw(a, n2) + pw(a + n2, n - n2);
    }
}
static double npsum(const double* a, long n) { return 0.0 + pw(a, n); }

static double euclid(const double* a, const double* b, int nf, bool squared) {
    int n = nf / 4, rem = nf % 4;
    double result = 0;
    for (int t = 0; t < n; t++) {
        result += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                  (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static int N, D, K;

// column sum over axis 0 (numpy add.reduce axis=0 on C-contig)
static std::vector<double> colsum(const std::vector<double>& A) {
    std::vector<double> s(D, 0.0);
    if (D == 1) {
        s[0] = npsum(A.data(), N);
    } else {
        for (int i = 0; i < N; i++)
            for (int k = 0; k < D; k++) s[k] += A[(size_t)i * D + k];
    }
    return s;
}

static void lloyd(const std::vector<double>& X, const std::vector<double>& cold,
                  std::vector<double>& cnew, std::vector<double>& w,
                  std::vector<int32_t>& labels, std::vector<double>& shift, bool update) {
    std::vector<double> cn(K);
    for (int j = 0; j < K; j++) {
        double s = 0;
        for (int k = 0; k < D; k++) s += cold[(size_t)j * D + k] * cold[(size_t)j * D + k];
        cn[j] = s;
    }
    if (update) {
        std::fill(cnew.begin(), cnew.end(), 0.0);
        std::fill(w.begin(), w.end(), 0.0);
    }
    std::vector<double> pd(K);
    for (int i = 0; i < N; i++) {
        const double* x = &X[(size_t)i * D];
        for (int j = 0; j < K; j++) {
            double acc = 0.0;
            const double* c = &cold[(size_t)j * D];
            for (int k = 0; k < D; k++) acc = std::fma(x[k], c[k], acc);
            pd[j] = cn[j] + (-2.0) * acc;
        }
        double mn = pd[0]; int lab = 0;
        for (int j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = j; }
        labels[i] = lab;
        if (update) {
            w[lab] += 1.0;
            for (int k = 0; k < D; k++) cnew[(size_t)lab * D + k] += x[k] * 1.0;
        }
    }
    if (!update) return;
    // relocate empty clusters
    std::vector<int> empty;
    for (int j = 0; j < K; j++) if (w[j] == 0) empty.push_back(j);
    if (!empty.empty()) {
        int ne = (int)empty.size();
        std::vector<double> dist(N);
        std::vector<double> tmp(D);
        for (int i = 0; i < N; i++) {
            for (int k = 0; k < D; k++) {
                double df = X[(size_t)i * D + k] - cold[(size_t)labels[i] * D + k];
                tmp[k] = df * df;
            }
            dist[i] = npsum(tmp.data(), D);
        }
        double mx = dist[0];
        for (int i = 1; i < N; i++) if (dist[i] > mx) mx = dist[i];
        if (!(mx == 0)) {
            std::vector<int> idx(N);
            for (int i = 0; i < N; i++) idx[i] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return dist[a] > dist[b]; });
            for (int t = 0; t < ne; t++) {
                int nid = empty[t];
                int far = idx[t];
                double wt = 1.0;
                int oid = labels[far];
                for (int k = 0; k < D; k++) {
                    cnew[(size_t)oid * D + k] -= X[(size_t)far * D + k] * wt;
                    cnew[(size_t)nid * D + k] = X[(size_t)far * D + k] * wt;
                }
                w[nid] = wt;
                w[oid] -= wt;
            }
        }
    }
    // average
    int am = 0;
    for (int j = 1; j < K; j++) if (w[j] > w[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (w[j] > 0) {
            double alpha = 1.0 / w[j];
            for (int k = 0; k < D; k++) cnew[(size_t)j * D + k] *= alpha;
        } else {
            for (int k = 0; k < D; k++) cnew[(size_t)j * D + k] = cnew[(size_t)am * D + k];
        }
    }
    for (int j = 0; j < K; j++)
        shift[j] = euclid(&cnew[(size_t)j * D], &cold[(size_t)j * D], D, false);
}

int main(int argc, char** argv) {
    if (argc != 3) { std::cerr << "usage\n"; return 1; }
    try {
        std::string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) throw std::runtime_error("bad ndim");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        N = (int)Xa.shape[0]; D = (int)Xa.shape[1]; K = (int)Ia.shape[0];
        if (N < 1 || D < 1) throw std::runtime_error("empty X");
        if (K < 1 || Ia.shape[1] < 1) throw std::runtime_error("empty init");
        std::int64_t max_iter = Ma[0];
        double tol = Ta[0];
        if (max_iter < 1) throw std::runtime_error("max_iter < 1");
        if (!(tol >= 0)) throw std::runtime_error("bad tol");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X not finite");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init not finite");
        if (N < K) throw std::runtime_error("n_samples < n_clusters");
        if ((int)Ia.shape[1] != D) throw std::runtime_error("init feature mismatch");

        std::vector<double> X = Xa.data;
        std::vector<double> centers = Ia.data;

        // tolerance
        double tol_eff = 0;
        std::vector<double> mean = colsum(X);
        for (int k = 0; k < D; k++) mean[k] = mean[k] / (double)N;
        if (tol != 0) {
            std::vector<double> sq((size_t)N * D);
            for (int i = 0; i < N; i++)
                for (int k = 0; k < D; k++) {
                    double v = X[(size_t)i * D + k] - mean[k];
                    sq[(size_t)i * D + k] = v * v;
                }
            std::vector<double> var = colsum(sq);
            for (int k = 0; k < D; k++) var[k] = var[k] / (double)N;
            double mv = npsum(var.data(), D) / (double)D;
            tol_eff = mv * tol;
        }
        // center
        for (int i = 0; i < N; i++)
            for (int k = 0; k < D; k++) X[(size_t)i * D + k] -= mean[k];
        for (int j = 0; j < K; j++)
            for (int k = 0; k < D; k++) centers[(size_t)j * D + k] -= mean[k];

        std::vector<double> cnew((size_t)K * D, 0.0), w(K, 0.0), shift(K, 0.0);
        std::vector<int32_t> labels(N, -1), labels_old(N, -1);
        bool strict = false;
        std::int64_t n_iter = 0;
        for (std::int64_t it = 0; it < max_iter; it++) {
            n_iter = it + 1;
            lloyd(X, centers, cnew, w, labels, shift, true);
            std::swap(centers, cnew);
            if (labels == labels_old) { strict = true; break; }
            std::vector<double> s2(K);
            for (int j = 0; j < K; j++) s2[j] = shift[j] * shift[j];
            double tot = npsum(s2.data(), K);
            if (tot <= tol_eff) break;
            labels_old = labels;
        }
        if (!strict) {
            std::vector<double> dummy;
            lloyd(X, centers, dummy, w, labels, shift, false);
        }
        double inertia = 0.0;
        for (int i = 0; i < N; i++) {
            double sd = euclid(&X[(size_t)i * D], &centers[(size_t)labels[i] * D], D, true);
            inertia += sd * 1.0;
        }
        for (int j = 0; j < K; j++)
            for (int k = 0; k < D; k++) centers[(size_t)j * D + k] += mean[k];

        npy::Array<std::int32_t> o0; o0.shape = {(size_t)N}; o0.data = labels;
        npy::Array<double> o1; o1.shape = {(size_t)K, (size_t)D}; o1.data = centers;
        npy::save(out + "/out_0.npy", o0);
        npy::save(out + "/out_1.npy", o1);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", n_iter);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```