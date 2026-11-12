The program below gives the same labels as the original. The centers, inertia and iteration count agree to within normal rounding.

- **Distances and assignment run in threads.** Samples are split across threads. Each thread works with the centers stored column by column, so the loop over clusters vectorizes.
- **Distances stay outside BLAS on purpose.** Each dot product is still summed term by term in the original order. A BLAS product would add in a different order and could flip a label when two centers are almost equally close.
- **Center sums stay serial on purpose.** They are added in sample order as before, so every center is bit-for-bit the same. A tiny difference in a center could flip a label in the next iteration.
- **Inertia uses per-thread partial sums.** This changes only the order of additions, which the 1e-9 tolerance allows.
- **Threads are used only for large inputs.** Small inputs run single-threaded.
- **Error handling is unchanged.** All input checks are the same as in the original.

```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <thread>
#include <functional>

using namespace std;

static int g_threads = 1;

static void parallel_for(long n, const function<void(long, long, int)>& f, long work_per_item) {
    int T = g_threads;
    long total = n * max(1L, work_per_item);
    if (T <= 1 || total < 200000 || n < 2 * T) { f(0, n, 0); return; }
    vector<thread> th;
    long chunk = (n + T - 1) / T;
    int used = 0;
    for (int t = 0; t < T; t++) {
        long b = t * chunk, e = min(n, b + chunk);
        if (b >= e) break;
        used++;
        if (t == 0) continue;
        th.emplace_back(f, b, e, t);
    }
    f(0, min(n, chunk), 0);
    for (auto& x : th) x.join();
    (void)used;
}

static double pairwise_sum(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int t = 0; t < 8; t++) r[t] = a[t * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int t = 0; t < 8; t++) r[t] += a[(i + t) * stride];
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

static vector<double> colsum(const vector<double>& A, long n, long d) {
    vector<double> s(d, 0.0);
    if (d == 1) {
        s[0] = 0.0 + pairwise_sum(A.data(), n, 1);
        return s;
    }
    for (long k = 0; k < d; k++) s[k] = A[k];
    for (long i = 1; i < n; i++) {
        const double* r = &A[i * d];
        for (long k = 0; k < d; k++) s[k] = s[k] + r[k];
    }
    return s;
}

static double euclid(const double* a, const double* b, int nf, bool squared) {
    int n4 = nf / 4, rem = nf % 4;
    double result = 0;
    for (int t = 0; t < n4; t++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return squared ? result : std::sqrt(result);
}

static void assign_labels(const double* X, int n, int d, int K, const vector<double>& cold, int* labels) {
    vector<double> csn(K);
    for (int j = 0; j < K; j++) {
        double s = 0.0;
        for (int k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        csn[j] = s;
    }
    vector<double> ct((size_t)d * K);
    for (int j = 0; j < K; j++)
        for (int k = 0; k < d; k++) ct[(size_t)k * K + j] = cold[(size_t)j * d + k];
    const double* ctp = ct.data();
    const double* csp = csn.data();
    parallel_for(n, [&](long b, long e, int) {
        vector<double> dot(K);
        double* dp = dot.data();
        for (long i = b; i < e; i++) {
            const double* x = X + (size_t)i * d;
            for (int j = 0; j < K; j++) dp[j] = 0.0;
            for (int k = 0; k < d; k++) {
                double xv = x[k];
                const double* c = ctp + (size_t)k * K;
                for (int j = 0; j < K; j++) dp[j] += xv * c[j];
            }
            double mn = csp[0] + (-2.0) * dp[0]; int lab = 0;
            for (int j = 1; j < K; j++) {
                double v = csp[j] + (-2.0) * dp[j];
                if (v < mn) { mn = v; lab = j; }
            }
            labels[i] = lab;
        }
    }, (long)K * d);
}

static void lloyd(const vector<double>& X, int n, int d, int K,
                  const vector<double>& cold, vector<double>& cnew,
                  vector<double>& w, vector<int>& labels, vector<double>& shift, bool update) {
    assign_labels(X.data(), n, d, K, cold, labels.data());
    if (!update) return;
    std::fill(cnew.begin(), cnew.end(), 0.0);
    std::fill(w.begin(), w.end(), 0.0);
    {
        vector<long> cnt(K, 0);
        const double* Xp = X.data();
        double* cp = cnew.data();
        const int* lp = labels.data();
        for (int i = 0; i < n; i++) {
            int lab = lp[i];
            cnt[lab]++;
            const double* x = Xp + (size_t)i * d;
            double* c = cp + (size_t)lab * d;
            for (int k = 0; k < d; k++) c[k] += x[k];
        }
        for (int j = 0; j < K; j++) w[j] = (double)cnt[j];
    }
    {
        vector<int> empty;
        for (int j = 0; j < K; j++) if (w[j] == 0) empty.push_back(j);
        int ne = (int)empty.size();
        if (ne > 0) {
            vector<double> dist(n);
            vector<double> tmp(d);
            for (int i = 0; i < n; i++) {
                for (int k = 0; k < d; k++) {
                    double v = X[(size_t)i * d + k] - cold[labels[i] * d + k];
                    tmp[k] = v * v;
                }
                dist[i] = 0.0 + pairwise_sum(tmp.data(), d, 1);
            }
            vector<int> order(n);
            for (int i = 0; i < n; i++) order[i] = i;
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return dist[a] < dist[b]; });
            vector<int> far(ne);
            for (int idx = 0; idx < ne; idx++) far[idx] = order[n - 1 - idx];
            double mx = dist[0];
            for (int i = 1; i < n; i++) if (dist[i] > mx) mx = dist[i];
            if (!(mx == 0)) {
                for (int idx = 0; idx < ne; idx++) {
                    int nc = empty[idx];
                    int fi = far[idx];
                    double wt = 1.0;
                    int oc = labels[fi];
                    for (int k = 0; k < d; k++) {
                        cnew[oc * d + k] -= X[(size_t)fi * d + k] * wt;
                        cnew[nc * d + k] = X[(size_t)fi * d + k] * wt;
                    }
                    w[nc] = wt;
                    w[oc] -= wt;
                }
            }
        }
    }
    int am = 0;
    for (int j = 1; j < K; j++) if (w[j] > w[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (w[j] > 0) {
            double alpha = 1.0 / w[j];
            for (int k = 0; k < d; k++) cnew[j * d + k] *= alpha;
        } else {
            for (int k = 0; k < d; k++) cnew[j * d + k] = cnew[am * d + k];
        }
    }
    for (int j = 0; j < K; j++) shift[j] = euclid(&cnew[j * d], &cold[j * d], d, false);
}

int main(int argc, char** argv) {
    if (argc != 3) { cerr << "usage: prog in_dir out_dir\n"; return 1; }
    {
        const char* e = getenv("OMP_NUM_THREADS");
        int t = 0;
        if (e) t = atoi(e);
        if (t <= 0) t = (int)std::thread::hardware_concurrency();
        if (t <= 0) t = 1;
        g_threads = t;
    }
    string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<std::int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ma.size() != 1 || Ta.size() != 1) throw runtime_error("bad scalar");
        long long max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (Ia.ndim() != 2) throw runtime_error("init must be 2-d");
        long K = (long)Ia.shape[0];
        if (K < 1) throw runtime_error("n_clusters must be >= 1");
        if (max_iter < 1) throw runtime_error("max_iter must be >= 1");
        if (!std::isfinite(tol) || tol < 0) throw runtime_error("tol invalid");
        if (Xa.ndim() != 2) throw runtime_error("X must be 2-d");
        long n = (long)Xa.shape[0], d = (long)Xa.shape[1];
        if (n < 1) throw runtime_error("too few samples");
        if (d < 1) throw runtime_error("too few features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw runtime_error("X contains NaN or inf");
        if (n < K) throw runtime_error("n_samples should be >= n_clusters");
        if ((long)Ia.shape[1] < 1) throw runtime_error("init too few features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init contains NaN or inf");
        if ((long)Ia.shape[1] != d) throw runtime_error("init shape mismatch");

        vector<double> X = std::move(Xa.data);
        double tl = 0;
        if (tol != 0) {
            vector<double> s = colsum(X, n, d);
            vector<double> mean(d);
            for (long k = 0; k < d; k++) mean[k] = s[k] / (double)n;
            vector<double> sq((size_t)n * d);
            for (long i = 0; i < n; i++)
                for (long k = 0; k < d; k++) {
                    double v = X[i * d + k] - mean[k];
                    sq[i * d + k] = v * v;
                }
            vector<double> vs = colsum(sq, n, d);
            vector<double> var(d);
            for (long k = 0; k < d; k++) var[k] = vs[k] / (double)n;
            double mv = (0.0 + pairwise_sum(var.data(), d, 1)) / (double)d;
            tl = mv * tol;
        }
        vector<double> s = colsum(X, n, d);
        vector<double> xmean(d);
        for (long k = 0; k < d; k++) xmean[k] = s[k] / (double)n;
        for (long i = 0; i < n; i++)
            for (long k = 0; k < d; k++) X[i * d + k] -= xmean[k];
        vector<double> centers = Ia.data;
        for (long j = 0; j < K; j++)
            for (long k = 0; k < d; k++) centers[j * d + k] -= xmean[k];

        int Ki = (int)K, ni = (int)n, di = (int)d;
        vector<double> centers_new(K * d, 0.0);
        vector<int> labels(n, -1), labels_old(n, -1);
        vector<double> w(K, 0.0), shift(K, 0.0);
        bool strict = false;
        long long it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd(X, ni, di, Ki, centers, centers_new, w, labels, shift, true);
            std::swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            vector<double> sh2(K);
            for (long j = 0; j < K; j++) sh2[j] = shift[j] * shift[j];
            double tot = 0.0 + pairwise_sum(sh2.data(), K, 1);
            if (tot <= tl) break;
            std::swap(labels_old, labels);
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            vector<double> dummy = centers;
            lloyd(X, ni, di, Ki, centers, dummy, w, labels, shift, false);
        }
        double inertia = 0.0;
        {
            int T = max(1, g_threads);
            vector<double> part(T, 0.0);
            parallel_for(n, [&](long b, long e, int t) {
                double acc = 0.0;
                for (long i = b; i < e; i++) {
                    int j = labels[i];
                    acc += euclid(&X[i * d], &centers[j * d], di, true);
                }
                part[t] = acc;
            }, d);
            for (int t = 0; t < T; t++) inertia += part[t];
        }
        for (long j = 0; j < K; j++)
            for (long k = 0; k < d; k++) centers[j * d + k] += xmean[k];

        npy::Array<std::int32_t> L;
        L.shape = {(size_t)n};
        L.data.assign(labels.begin(), labels.end());
        npy::Array<double> C;
        C.shape = {(size_t)K, (size_t)d};
        C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<std::int64_t>(out + "/out_3.npy", (std::int64_t)(it + 1));
    } catch (const std::exception& e) {
        cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
```