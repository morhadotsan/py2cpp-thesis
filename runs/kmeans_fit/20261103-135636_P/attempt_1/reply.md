```cpp
#include "npy.hpp"
#include <vector>
#include <string>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <algorithm>
#include <numeric>

using namespace std;

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[(i + k) * stride];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

static double reduce_1d(const double* a, long n) {
    return 0.0 + pairwise_sum(a, n, 1);
}

// sum over axis 0 of C-contiguous (n,d)
static vector<double> sum_axis0(const vector<double>& X, long n, long d) {
    vector<double> out(d, 0.0);
    if (d == 1) {
        out[0] = 0.0 + pairwise_sum(X.data(), n, 1);
    } else {
        for (long i = 0; i < n; i++)
            for (long j = 0; j < d; j++) out[j] = out[j] + X[i * d + j];
    }
    return out;
}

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

struct KM {
    long n, d, K;
    const vector<double>* X;
    vector<int32_t> labels;
    vector<double> wic, shift;

    void lloyd(const vector<double>& old, vector<double>& nw, bool update) {
        const vector<double>& x = *X;
        vector<double> norms(K);
        for (long j = 0; j < K; j++) {
            double s = 0;
            for (long k = 0; k < d; k++) s += old[j * d + k] * old[j * d + k];
            norms[j] = s;
        }
        vector<double> local_c(K * d, 0.0), local_w(K, 0.0);
        vector<double> dist(K);
        for (long i = 0; i < n; i++) {
            for (long j = 0; j < K; j++) {
                double dot = 0;
                for (long k = 0; k < d; k++) dot += x[i * d + k] * old[j * d + k];
                dist[j] = norms[j] + (-2.0 * dot);
            }
            double mn = dist[0]; int lab = 0;
            for (long j = 1; j < K; j++) if (dist[j] < mn) { mn = dist[j]; lab = (int)j; }
            labels[i] = lab;
            if (update) {
                local_w[lab] += 1.0;
                for (long k = 0; k < d; k++) local_c[lab * d + k] += x[i * d + k] * 1.0;
            }
        }
        if (!update) return;
        for (long j = 0; j < K; j++) {
            wic[j] = 0.0 + local_w[j];
            for (long k = 0; k < d; k++) nw[j * d + k] = 0.0 + local_c[j * d + k];
        }
        // relocate empty clusters
        vector<int> empty;
        for (long j = 0; j < K; j++) if (wic[j] == 0) empty.push_back((int)j);
        if (!empty.empty()) {
            long n_empty = (long)empty.size();
            vector<double> distances(n);
            vector<double> tmp(d);
            for (long i = 0; i < n; i++) {
                int l = labels[i];
                for (long k = 0; k < d; k++) {
                    double v = x[i * d + k] - old[l * d + k];
                    tmp[k] = v * v;
                }
                distances[i] = 0.0 + pairwise_sum(tmp.data(), d, 1);
            }
            vector<long> far;
            if (n_empty == 1) {
                long mi = 0; double mv = distances[0];
                for (long k = 1; k < n; k++) if (!(distances[k] < mv)) { mi = k; mv = distances[k]; }
                far.push_back(mi);
            } else {
                vector<long> idx(n);
                iota(idx.begin(), idx.end(), 0);
                stable_sort(idx.begin(), idx.end(), [&](long a, long b) {
                    if (distances[a] != distances[b]) return distances[a] > distances[b];
                    return a > b;
                });
                for (long t = 0; t < n_empty; t++) far.push_back(idx[t]);
            }
            double mx = distances[0];
            for (long i = 1; i < n; i++) if (distances[i] > mx) mx = distances[i];
            if (!(mx == 0)) {
                for (long t = 0; t < n_empty; t++) {
                    int nc = empty[t];
                    long fi = far[t];
                    double w = 1.0;
                    int oc = labels[fi];
                    for (long k = 0; k < d; k++) {
                        nw[oc * d + k] -= x[fi * d + k] * w;
                        nw[nc * d + k] = x[fi * d + k] * w;
                    }
                    wic[nc] = w;
                    wic[oc] -= w;
                }
            }
        }
        // average centers
        long am = 0;
        for (long j = 1; j < K; j++) if (wic[j] > wic[am]) am = j;
        for (long j = 0; j < K; j++) {
            if (wic[j] > 0) {
                double alpha = 1.0 / wic[j];
                for (long k = 0; k < d; k++) nw[j * d + k] *= alpha;
            } else {
                for (long k = 0; k < d; k++) nw[j * d + k] = nw[am * d + k];
            }
        }
        for (long j = 0; j < K; j++) shift[j] = euclid(&nw[j * d], &old[j * d], (int)d, false);
    }
};

int main(int argc, char** argv) {
    if (argc != 3) { cerr << "usage: prog in_dir out_dir\n"; return 1; }
    try {
        string in = argv[1], out = argv[2];
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) throw runtime_error("X and init must be 2-d");
        if (Ma.size() != 1 || Ta.size() != 1) throw runtime_error("scalars expected");
        long n = (long)Xa.shape[0], d = (long)Xa.shape[1];
        long K = (long)Ia.shape[0];
        int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (K < 1) throw runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw runtime_error("max_iter must be >= 1");
        if (!(tol >= 0)) throw runtime_error("tol must be >= 0");
        if (n < 1) throw runtime_error("X has 0 samples");
        if (d < 1) throw runtime_error("X has 0 features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw runtime_error("X contains non-finite values");
        if (n < K) throw runtime_error("n_samples should be >= n_clusters");
        if ((long)Ia.shape[1] < 1) throw runtime_error("init has 0 features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init contains non-finite values");
        if ((long)Ia.shape[1] != d) throw runtime_error("init shape mismatch with X features");

        vector<double> X = Xa.data;
        // tolerance
        double tol_eff = 0;
        if (tol != 0) {
            vector<double> s = sum_axis0(X, n, d);
            vector<double> mean(d);
            for (long j = 0; j < d; j++) mean[j] = s[j] / (double)n;
            vector<double> sq(n * d);
            for (long i = 0; i < n; i++)
                for (long j = 0; j < d; j++) {
                    double v = X[i * d + j] - mean[j];
                    sq[i * d + j] = v * v;
                }
            vector<double> vs = sum_axis0(sq, n, d);
            vector<double> var(d);
            for (long j = 0; j < d; j++) var[j] = vs[j] / (double)n;
            double mv = reduce_1d(var.data(), d) / (double)d;
            tol_eff = mv * tol;
        }
        vector<double> s = sum_axis0(X, n, d);
        vector<double> Xmean(d);
        for (long j = 0; j < d; j++) Xmean[j] = s[j] / (double)n;
        for (long i = 0; i < n; i++)
            for (long j = 0; j < d; j++) X[i * d + j] -= Xmean[j];
        vector<double> centers = Ia.data;
        for (long i = 0; i < K; i++)
            for (long j = 0; j < d; j++) centers[i * d + j] -= Xmean[j];

        KM km;
        km.n = n; km.d = d; km.K = K; km.X = &X;
        km.labels.assign(n, -1);
        km.wic.assign(K, 0.0);
        km.shift.assign(K, 0.0);
        vector<int32_t> labels_old(n, -1);
        vector<double> centers_new(K * d, 0.0);
        bool strict = false;
        int64_t n_iter = max_iter;
        for (int64_t i = 0; i < max_iter; i++) {
            km.lloyd(centers, centers_new, true);
            swap(centers, centers_new);
            if (km.labels == labels_old) { strict = true; n_iter = i + 1; break; }
            vector<double> sq(K);
            for (long j = 0; j < K; j++) sq[j] = km.shift[j] * km.shift[j];
            double tot = reduce_1d(sq.data(), K);
            if (tot <= tol_eff) { n_iter = i + 1; break; }
            labels_old = km.labels;
        }
        if (!strict) {
            vector<double> dummy;
            km.lloyd(centers, dummy, false);
        }
        double inertia = 0.0;
        for (long i = 0; i < n; i++) {
            int j = km.labels[i];
            double sd = euclid(&X[i * d], &centers[j * d], (int)d, true);
            inertia += sd * 1.0;
        }
        inertia = 0.0 + inertia;
        for (long i = 0; i < K; i++)
            for (long j = 0; j < d; j++) centers[i * d + j] += Xmean[j];

        npy::Array<int32_t> o0; o0.shape = {(size_t)n}; o0.data = km.labels;
        npy::Array<double> o1; o1.shape = {(size_t)K, (size_t)d}; o1.data = centers;
        npy::save(out + "/out_0.npy", o0);
        npy::save(out + "/out_1.npy", o1);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<int64_t>(out + "/out_3.npy", n_iter);
    } catch (const exception& e) {
        cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```