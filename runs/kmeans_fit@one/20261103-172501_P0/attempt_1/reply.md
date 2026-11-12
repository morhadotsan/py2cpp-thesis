```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <set>
#include <string>

typedef std::vector<double> vd;

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int j = 0; j < 8; j++) r[j] = a[j * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int j = 0; j < 8; j++) r[j] += a[(i + j) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2, stride) + pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

// sum over axis 0 of (n,d) C-contiguous array
static vd sum_axis0(const vd& A, long n, long d) {
    vd s(d, 0.0);
    if (d == 1) {
        s[0] = pairwise_sum(A.data(), n, 1);
        return s;
    }
    for (long j = 0; j < d; j++) s[j] = A[j];
    for (long i = 1; i < n; i++)
        for (long j = 0; j < d; j++) s[j] += A[i * d + j];
    return s;
}

static double euclid(const double* a, const double* b, int nf, bool squared) {
    int n = nf / 4, rem = nf % 4;
    double result = 0;
    for (int t = 0; t < n; t++) {
        double v = (a[0] - b[0]) * (a[0] - b[0]);
        v += (a[1] - b[1]) * (a[1] - b[1]);
        v += (a[2] - b[2]) * (a[2] - b[2]);
        v += (a[3] - b[3]) * (a[3] - b[3]);
        result += v;
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage");
    std::string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Xa.ndim() != 2 || Ia.ndim() != 2) fail("X and init must be 2-d");
        if (Ma.size() != 1 || Ta.size() != 1) fail("bad scalars");
        long n = Xa.shape[0], d = Xa.shape[1];
        long K = Ia.shape[0];
        long long max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (n < 1 || d < 1) fail("empty X");
        if (K < 1) fail("n_clusters must be >= 1");
        if (max_iter < 1) fail("max_iter must be >= 1");
        if (!(tol >= 0) || std::isinf(tol)) fail("invalid tol");
        for (double v : Xa.data) if (!std::isfinite(v)) fail("X has non-finite");
        for (double v : Ia.data) if (!std::isfinite(v)) fail("init has non-finite");
        if (n < K) fail("n_samples < n_clusters");
        if (tol == 0) fail("tol == 0 unsupported");
        if ((long)Ia.shape[1] != d) fail("init shape mismatch");

        vd X = Xa.data;
        vd init = Ia.data;

        // tolerance
        double tolv;
        {
            vd m = sum_axis0(X, n, d);
            for (long j = 0; j < d; j++) m[j] = m[j] / (double)n;
            vd x(n * d);
            for (long i = 0; i < n; i++)
                for (long j = 0; j < d; j++) {
                    double t = X[i * d + j] - m[j];
                    x[i * d + j] = t * t;
                }
            vd v = sum_axis0(x, n, d);
            for (long j = 0; j < d; j++) v[j] = v[j] / (double)n;
            double mv = pairwise_sum(v.data(), d, 1) / (double)d;
            tolv = mv * tol;
        }

        // center data
        vd Xmean = sum_axis0(X, n, d);
        for (long j = 0; j < d; j++) Xmean[j] = Xmean[j] / (double)n;
        for (long i = 0; i < n; i++)
            for (long j = 0; j < d; j++) X[i * d + j] -= Xmean[j];
        for (long i = 0; i < K; i++)
            for (long j = 0; j < d; j++) init[i * d + j] -= Xmean[j];

        vd centers = init, centers_new(K * d, 0.0);
        std::vector<int32_t> labels(n, -1), labels_old(n, -1);
        vd w(K, 0.0), shift(K, 0.0);
        bool strict = false;
        long long it;
        for (it = 0; it < max_iter; it++) {
            // centers squared norms
            vd cn(K);
            for (long j = 0; j < K; j++) {
                double s = 0;
                for (long k = 0; k < d; k++) s += centers[j * d + k] * centers[j * d + k];
                cn[j] = s;
            }
            std::fill(centers_new.begin(), centers_new.end(), 0.0);
            std::fill(w.begin(), w.end(), 0.0);
            vd cchunk(K * d, 0.0), wchunk(K, 0.0);
            for (long i = 0; i < n; i++) {
                const double* xi = &X[i * d];
                int label = 0;
                double minv = 0;
                for (long j = 0; j < K; j++) {
                    double dot = 0;
                    for (long k = 0; k < d; k++) dot += xi[k] * centers[j * d + k];
                    double pd = cn[j] + (-2.0 * dot);
                    if (j == 0) { minv = pd; label = 0; }
                    else if (pd < minv) { minv = pd; label = (int)j; }
                }
                labels[i] = label;
                wchunk[label] += 1.0;
                for (long k = 0; k < d; k++) cchunk[label * d + k] += xi[k] * 1.0;
            }
            for (long j = 0; j < K; j++) {
                w[j] += wchunk[j];
                for (long k = 0; k < d; k++) centers_new[j * d + k] += cchunk[j * d + k];
            }
            // relocate empty clusters
            {
                std::vector<int> empty;
                for (long j = 0; j < K; j++) if (w[j] == 0) empty.push_back((int)j);
                int n_empty = (int)empty.size();
                if (n_empty > 0) {
                    vd dist(n);
                    vd tmp(d);
                    double mx = -INFINITY;
                    for (long i = 0; i < n; i++) {
                        for (long k = 0; k < d; k++) {
                            double t = X[i * d + k] - centers[labels[i] * d + k];
                            tmp[k] = t * t;
                        }
                        dist[i] = pairwise_sum(tmp.data(), d, 1);
                        mx = std::max(mx, dist[i]);
                    }
                    if (!(mx == 0)) {
                        std::vector<long> idx(n);
                        for (long i = 0; i < n; i++) idx[i] = i;
                        std::stable_sort(idx.begin(), idx.end(),
                                         [&](long a, long b) { return dist[a] > dist[b]; });
                        for (int e = 0; e < n_empty; e++) {
                            int nc = empty[e];
                            long far = idx[e];
                            double weight = 1.0;
                            int oc = labels[far];
                            for (long k = 0; k < d; k++) {
                                centers_new[oc * d + k] -= X[far * d + k] * weight;
                                centers_new[nc * d + k] = X[far * d + k] * weight;
                            }
                            w[nc] = weight;
                            w[oc] -= weight;
                        }
                    }
                }
            }
            // average centers
            {
                long am = 0;
                for (long j = 1; j < K; j++) if (w[j] > w[am]) am = j;
                for (long j = 0; j < K; j++) {
                    if (w[j] > 0) {
                        double alpha = 1.0 / w[j];
                        for (long k = 0; k < d; k++) centers_new[j * d + k] *= alpha;
                    } else {
                        for (long k = 0; k < d; k++) centers_new[j * d + k] = centers_new[am * d + k];
                    }
                }
            }
            for (long j = 0; j < K; j++)
                shift[j] = euclid(&centers_new[j * d], &centers[j * d], (int)d, false);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            vd sq(K);
            for (long j = 0; j < K; j++) sq[j] = shift[j] * shift[j];
            double tot = pairwise_sum(sq.data(), K, 1);
            if (tot <= tolv) fail("center_shift_tot <= tol path unsupported");
            labels_old = labels;
        }
        if (!strict) fail("did not converge strictly (unsupported)");
        double inertia = 0.0;
        for (long i = 0; i < n; i++) {
            double sd = euclid(&X[i * d], &centers[labels[i] * d], (int)d, true);
            inertia += sd * 1.0;
        }
        for (long j = 0; j < K; j++)
            for (long k = 0; k < d; k++) centers[j * d + k] += Xmean[k];
        std::set<int32_t> distinct(labels.begin(), labels.end());
        if ((long)distinct.size() < K) fail("distinct clusters < n_clusters (unsupported)");

        npy::Array<std::int32_t> lo;
        lo.shape = {(size_t)n};
        lo.data = labels;
        npy::Array<double> co;
        co.shape = {(size_t)K, (size_t)d};
        co.data = centers;
        npy::save(out + "/out_0.npy", lo);
        npy::save(out + "/out_1.npy", co);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(it + 1));
    } catch (const std::exception& e) {
        fail(std::string("error: ") + e.what());
    }
    return 0;
}
```