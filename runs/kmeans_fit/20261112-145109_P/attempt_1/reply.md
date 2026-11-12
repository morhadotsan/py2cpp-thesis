```cpp
#include "npy.hpp"
#include <cmath>
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <cstdint>
#include <numeric>

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int k = 0; k < 8; k++) r[k] += a[(i + k) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

static double euclid_sq(const double* a, const double* b, int nf) {
    int n = nf / 4, rem = nf % 4;
    double r = 0;
    for (int t = 0; t < n; t++) {
        r += (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
             (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]);
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) r += (a[i] - b[i]) * (a[i] - b[i]);
    return r;
}

// column sums (axis=0 reduction)
static std::vector<double> colsum(const std::vector<double>& X, long n, long d) {
    std::vector<double> s(d, 0.0);
    if (d == 1) {
        s[0] = pairwise_sum(X.data(), n, 1);
        return s;
    }
    for (long j = 0; j < d; j++) s[j] = X[j];
    for (long i = 1; i < n; i++)
        for (long j = 0; j < d; j++) s[j] += X[i * d + j];
    return s;
}

static void lloyd(const std::vector<double>& X, int n, int d, int K,
                  const std::vector<double>& cold, std::vector<double>* cnew,
                  std::vector<double>* weight, std::vector<int32_t>& labels,
                  std::vector<double>* shift, bool update) {
    std::vector<double> cnorm(K);
    for (int j = 0; j < K; j++) {
        double s = 0;
        for (int k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        cnorm[j] = s;
    }
    std::vector<double> chunkC, chunkW;
    if (update) { chunkC.assign((size_t)K * d, 0.0); chunkW.assign(K, 0.0); }
    for (int i = 0; i < n; i++) {
        const double* x = &X[(size_t)i * d];
        double best = 0; int label = 0;
        for (int j = 0; j < K; j++) {
            double dot = 0;
            for (int k = 0; k < d; k++) dot += x[k] * cold[j * d + k];
            double dist = cnorm[j] + (-2.0) * dot;
            if (j == 0) best = dist;
            else if (dist < best) { best = dist; label = j; }
        }
        labels[i] = label;
        if (update) {
            chunkW[label] += 1.0;
            for (int k = 0; k < d; k++) chunkC[label * d + k] += x[k] * 1.0;
        }
    }
    if (!update) return;
    std::vector<double>& cn = *cnew;
    std::vector<double>& w = *weight;
    for (int j = 0; j < K; j++) {
        w[j] = 0.0 + chunkW[j];
        for (int k = 0; k < d; k++) cn[j * d + k] = 0.0 + chunkC[j * d + k];
    }
    // relocate empty clusters
    std::vector<int> empty;
    for (int j = 0; j < K; j++) if (w[j] == 0) empty.push_back(j);
    int n_empty = (int)empty.size();
    if (n_empty > 0) {
        std::vector<double> dist(n);
        std::vector<double> row(d);
        double mx = -INFINITY;
        for (int i = 0; i < n; i++) {
            for (int k = 0; k < d; k++) {
                double t = X[(size_t)i * d + k] - cold[labels[i] * d + k];
                row[k] = t * t;
            }
            dist[i] = pairwise_sum(row.data(), d, 1);
            if (dist[i] > mx) mx = dist[i];
        }
        std::vector<int> idx(n);
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return dist[a] < dist[b]; });
        if (!(mx == 0)) {
            for (int t = 0; t < n_empty; t++) {
                int nid = empty[t];
                int far = idx[n - 1 - t];
                double wt = 1.0;
                int oid = labels[far];
                for (int k = 0; k < d; k++) {
                    cn[oid * d + k] -= X[(size_t)far * d + k] * wt;
                    cn[nid * d + k] = X[(size_t)far * d + k] * wt;
                }
                w[nid] = wt;
                w[oid] -= wt;
            }
        }
    }
    // average centers
    int am = 0;
    for (int j = 1; j < K; j++) if (w[j] > w[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (w[j] > 0) {
            double alpha = 1.0 / w[j];
            for (int k = 0; k < d; k++) cn[j * d + k] *= alpha;
        } else {
            for (int k = 0; k < d; k++) cn[j * d + k] = cn[am * d + k];
        }
    }
    for (int j = 0; j < K; j++)
        (*shift)[j] = std::sqrt(euclid_sq(&cn[j * d], &cold[j * d], d));
}

int main(int argc, char** argv) {
    if (argc < 3) { std::cerr << "usage\n"; return 1; }
    std::string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2) throw std::runtime_error("X must be 2-d");
        if (Ia.ndim() != 2) throw std::runtime_error("init must be 2-d");
        if (Ma.size() != 1 || Ta.size() != 1) throw std::runtime_error("bad scalar");
        long long max_iter = Ma.data[0];
        double tol = Ta.data[0];
        int n = (int)Xa.shape[0], d = (int)Xa.shape[1];
        int K = (int)Ia.shape[0], di = (int)Ia.shape[1];
        if (K < 1) throw std::runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw std::runtime_error("max_iter must be >= 1");
        if (std::isnan(tol) || tol < 0) throw std::runtime_error("tol must be >= 0");
        if (n < 1) throw std::runtime_error("X has 0 samples");
        if (d < 1) throw std::runtime_error("X has 0 features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw std::runtime_error("X contains NaN or inf");
        if (n < K) throw std::runtime_error("n_samples should be >= n_clusters");
        if (di < 1) throw std::runtime_error("init has 0 features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw std::runtime_error("init contains NaN or inf");
        if (di != d) throw std::runtime_error("init shape mismatch");

        std::vector<double> X = Xa.data;
        std::vector<double> C = Ia.data;

        // tolerance
        double tolv = 0.0;
        if (tol != 0) {
            std::vector<double> s = colsum(X, n, d);
            std::vector<double> mean(d);
            for (int j = 0; j < d; j++) mean[j] = s[j] / (double)n;
            std::vector<double> sq((size_t)n * d);
            for (long i = 0; i < n; i++)
                for (int j = 0; j < d; j++) {
                    double t = X[i * d + j] - mean[j];
                    sq[i * d + j] = t * t;
                }
            std::vector<double> vs = colsum(sq, n, d);
            std::vector<double> var(d);
            for (int j = 0; j < d; j++) var[j] = vs[j] / (double)n;
            double mv = pairwise_sum(var.data(), d, 1) / (double)d;
            tolv = mv * tol;
        }
        // center
        std::vector<double> s = colsum(X, n, d);
        std::vector<double> Xmean(d);
        for (int j = 0; j < d; j++) Xmean[j] = s[j] / (double)n;
        for (long i = 0; i < n; i++)
            for (int j = 0; j < d; j++) X[i * d + j] -= Xmean[j];
        for (int i = 0; i < K; i++)
            for (int j = 0; j < d; j++) C[i * d + j] -= Xmean[j];

        std::vector<double> centers = C, centers_new((size_t)K * d, 0.0);
        std::vector<int32_t> labels(n, -1), labels_old(n, -1);
        std::vector<double> weight(K, 0.0), shift(K, 0.0);
        bool strict = false;
        long long it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd(X, n, d, K, centers, &centers_new, &weight, labels, &shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            std::vector<double> sh2(K);
            for (int j = 0; j < K; j++) sh2[j] = shift[j] * shift[j];
            double tot = pairwise_sum(sh2.data(), K, 1);
            if (tot <= tolv) break;
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) lloyd(X, n, d, K, centers, nullptr, nullptr, labels, nullptr, false);
        double inertia = 0.0;
        for (int i = 0; i < n; i++)
            inertia += euclid_sq(&X[(size_t)i * d], &centers[labels[i] * d], d) * 1.0;
        for (int i = 0; i < K; i++)
            for (int j = 0; j < d; j++) centers[i * d + j] += Xmean[j];

        npy::Array<std::int32_t> L; L.shape = {(size_t)n}; L.data = labels;
        npy::Array<double> CC; CC.shape = {(size_t)K, (size_t)d}; CC.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", CC);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(it + 1));
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```