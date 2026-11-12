```cpp
#include "npy.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <algorithm>
#include <stdexcept>

static double pw(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[i + j];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pw(a, n2) + pw(a + n2, n - n2);
    }
}

static long N, D, K;

// column sums axis=0 as numpy does
static std::vector<double> colsum(const std::vector<double>& M) {
    std::vector<double> s(D, 0.0);
    if (D == 1) {
        s[0] = 0.0 + pw(M.data(), N);
    } else {
        for (long i = 0; i < N; i++)
            for (long j = 0; j < D; j++) s[j] = s[j] + M[i * D + j];
    }
    return s;
}

static double eucl(const double* a, const double* b, long n_features, bool squared) {
    long n = n_features / 4, rem = n_features % 4;
    double result = 0;
    for (long t = 0; t < n; t++) {
        result += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                  (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (long i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static double rownorm(const double* a, long d) {
    double l0 = 0.0, l1 = 0.0;
    for (long k = 0; k < d; k += 2) {
        l0 = a[k] * a[k] + l0;
        double v = (k + 1 < d) ? a[k + 1] : 0.0;
        l1 = v * v + l1;
    }
    return 0.0 + (l0 + l1);
}

static std::vector<double> X;
static std::vector<int32_t> labels;
static std::vector<double> weight, shift;

static void lloyd(const std::vector<double>& cold, std::vector<double>& cnew, bool update) {
    std::vector<double> cn(K);
    for (long j = 0; j < K; j++) cn[j] = rownorm(&cold[j * D], D);
    std::vector<double> cc(K * D, 0.0), cw(K, 0.0);
    std::vector<double> pd(K);
    for (long i = 0; i < N; i++) {
        const double* xi = &X[i * D];
        for (long j = 0; j < K; j++) {
            const double* cj = &cold[j * D];
            double acc = 0.0;
            for (long k = 0; k < D; k++) acc = std::fma(xi[k], cj[k], acc);
            pd[j] = (-2.0 * acc) + cn[j];
        }
        double mn = pd[0]; int lab = 0;
        for (long j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = (int)j; }
        labels[i] = lab;
        if (update) {
            cw[lab] += 1.0;
            for (long k = 0; k < D; k++) cc[lab * D + k] += xi[k] * 1.0;
        }
    }
    if (!update) return;
    for (long j = 0; j < K; j++) {
        weight[j] = 0.0 + cw[j];
        for (long k = 0; k < D; k++) cnew[j * D + k] = 0.0 + cc[j * D + k];
    }
    // relocate empty clusters
    std::vector<int> empty;
    for (long j = 0; j < K; j++) if (weight[j] == 0) empty.push_back((int)j);
    if (!empty.empty()) {
        long ne = (long)empty.size();
        std::vector<double> dist(N);
        std::vector<double> tmp(D);
        double mx = -INFINITY;
        for (long i = 0; i < N; i++) {
            for (long k = 0; k < D; k++) {
                double df = X[i * D + k] - cold[labels[i] * D + k];
                tmp[k] = df * df;
            }
            dist[i] = 0.0 + pw(tmp.data(), D);
            if (dist[i] > mx) mx = dist[i];
        }
        if (!(mx == 0)) {
            std::vector<long> idx(N);
            for (long i = 0; i < N; i++) idx[i] = i;
            std::stable_sort(idx.begin(), idx.end(), [&](long a, long b) { return dist[a] < dist[b]; });
            for (long t = 0; t < ne; t++) {
                int newid = empty[t];
                long far = idx[N - 1 - t];
                double w = 1.0;
                int oldid = labels[far];
                for (long k = 0; k < D; k++) {
                    cnew[oldid * D + k] -= X[far * D + k] * w;
                    cnew[newid * D + k] = X[far * D + k] * w;
                }
                weight[newid] = w;
                weight[oldid] -= w;
            }
        }
    }
    // average centers
    long am = 0;
    for (long j = 1; j < K; j++) if (weight[j] > weight[am]) am = j;
    for (long j = 0; j < K; j++) {
        if (weight[j] > 0) {
            double alpha = 1.0 / weight[j];
            for (long k = 0; k < D; k++) cnew[j * D + k] *= alpha;
        } else {
            for (long k = 0; k < D; k++) cnew[j * D + k] = cnew[am * D + k];
        }
    }
    for (long j = 0; j < K; j++) shift[j] = eucl(&cnew[j * D], &cold[j * D], D, false);
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        long max_iter = (long)Ma.data[0];
        double tol = Ta.data[0];
        if (Ia.ndim() != 2) throw std::runtime_error("init must be 2-d");
        if (Xa.ndim() != 2) throw std::runtime_error("X must be 2-d");
        K = (long)Ia.shape[0];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (!(tol >= 0) || std::isnan(tol)) throw std::runtime_error("tol must be >= 0");
        N = (long)Xa.shape[0]; D = (long)Xa.shape[1];
        if (N < 1 || D < 1) throw std::runtime_error("empty X");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X non-finite");
        if (N < K) throw std::runtime_error("n_samples should be >= n_clusters");
        X = Xa.data;
        // tolerance
        double tolv = 0.0;
        if (tol != 0) {
            std::vector<double> m = colsum(X);
            for (long j = 0; j < D; j++) m[j] = m[j] / (double)N;
            std::vector<double> sq(N * D);
            for (long i = 0; i < N; i++)
                for (long j = 0; j < D; j++) { double t = X[i * D + j] - m[j]; sq[i * D + j] = t * t; }
            std::vector<double> v = colsum(sq);
            for (long j = 0; j < D; j++) v[j] = v[j] / (double)N;
            double mv = (0.0 + pw(v.data(), D)) / (double)D;
            tolv = mv * tol;
        }
        if ((long)Ia.shape[1] < 1) throw std::runtime_error("init no features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init non-finite");
        if ((long)Ia.shape[1] != D) throw std::runtime_error("init shape mismatch");
        std::vector<double> centers = Ia.data;
        std::vector<double> Xmean = colsum(X);
        for (long j = 0; j < D; j++) Xmean[j] = Xmean[j] / (double)N;
        for (long i = 0; i < N; i++) for (long j = 0; j < D; j++) X[i * D + j] -= Xmean[j];
        for (long i = 0; i < K; i++) for (long j = 0; j < D; j++) centers[i * D + j] -= Xmean[j];

        std::vector<double> cnew(K * D, 0.0);
        labels.assign(N, -1);
        std::vector<int32_t> labels_old(N, -1);
        weight.assign(K, 0.0); shift.assign(K, 0.0);
        bool strict = false;
        long i;
        for (i = 0; i < max_iter; i++) {
            lloyd(centers, cnew, true);
            std::swap(centers, cnew);
            if (labels == labels_old) { strict = true; break; }
            std::vector<double> s2(K);
            for (long j = 0; j < K; j++) s2[j] = shift[j] * shift[j];
            double tot = 0.0 + pw(s2.data(), K);
            if (tot <= tolv) break;
            labels_old = labels;
        }
        if (i == max_iter) i = max_iter - 1;
        if (!strict) {
            std::vector<double> dummy;
            lloyd(centers, dummy, false);
        }
        double inertia = 0.0;
        for (long s = 0; s < N; s++) {
            double sq = eucl(&X[s * D], &centers[labels[s] * D], D, true);
            inertia += sq * 1.0;
        }
        for (long a = 0; a < K; a++) for (long j = 0; j < D; j++) centers[a * D + j] += Xmean[j];

        npy::Array<std::int32_t> lo; lo.shape = {(size_t)N}; lo.data = labels;
        npy::Array<double> co; co.shape = {(size_t)K, (size_t)D}; co.data = centers;
        npy::save(out + "/out_0.npy", lo);
        npy::save(out + "/out_1.npy", co);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(i + 1));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```