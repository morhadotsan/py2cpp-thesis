```cpp
#include "npy.hpp"
#include <cblas.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <thread>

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
        const double* r = &A[(size_t)i * d];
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

static int g_threads = 1;

template <class F>
static void run_par(long n, double work, F f) {
    int T = g_threads;
    long maxT = (long)(work / 100000.0);
    if (maxT < 1) maxT = 1;
    if (T > maxT) T = (int)maxT;
    if (T > n) T = (int)n;
    if (T < 1) T = 1;
    if (T == 1) { f(0, 0L, n, 1); return; }
    vector<thread> th;
    for (int t = 0; t < T; t++) {
        long lo = n * t / T, hi = n * (t + 1) / T;
        th.emplace_back([=, &f]() { f(t, lo, hi, T); });
    }
    for (auto& x : th) x.join();
}

constexpr int B = 128;

// assigns labels on [lo,hi); returns whether any label changed
static bool assign_range(const double* X, int d, int K, const double* c, const double* csn,
                         int* labels, long lo, long hi, bool update, double* cn, double* wl) {
    vector<double> xt((size_t)d * B, 0.0);
    alignas(64) double dot[B];
    alignas(64) double best[B];
    alignas(64) int lab[B];
    bool changed = false;
    for (long i0 = lo; i0 < hi; i0 += B) {
        int nb = (int)min<long>(B, hi - i0);
        if (nb < B) std::fill(xt.begin(), xt.end(), 0.0);
        for (int b = 0; b < nb; b++) {
            const double* xr = X + (size_t)(i0 + b) * d;
            for (int k = 0; k < d; k++) xt[(size_t)k * B + b] = xr[k];
        }
        for (int j = 0; j < K; j++) {
            const double* cj = c + (size_t)j * d;
            for (int b = 0; b < B; b++) dot[b] = 0.0;
            for (int k = 0; k < d; k++) {
                const double ck = cj[k];
                const double* xk = &xt[(size_t)k * B];
                for (int b = 0; b < B; b++) dot[b] += xk[b] * ck;
            }
            const double cs = csn[j];
            if (j == 0) {
                for (int b = 0; b < B; b++) { best[b] = cs + (-2.0) * dot[b]; lab[b] = 0; }
            } else {
                for (int b = 0; b < B; b++) {
                    double p = cs + (-2.0) * dot[b];
                    bool lt = p < best[b];
                    best[b] = lt ? p : best[b];
                    lab[b] = lt ? j : lab[b];
                }
            }
        }
        for (int b = 0; b < nb; b++) {
            long i = i0 + b;
            int l = lab[b];
            if (labels[i] != l) changed = true;
            labels[i] = l;
            if (update) {
                wl[l] += 1.0;
                const double* xr = X + (size_t)i * d;
                double* cr = cn + (size_t)l * d;
                for (int k = 0; k < d; k++) cr[k] += xr[k] * 1.0;
            }
        }
    }
    return changed;
}

// returns changed flag
static bool lloyd(const vector<double>& X, int n, int d, int K,
                  const vector<double>& cold, vector<double>& cnew,
                  vector<double>& w, vector<int>& labels, vector<double>& shift, bool update) {
    vector<double> csn(K);
    for (int j = 0; j < K; j++) {
        double s = 0.0;
        for (int k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        csn[j] = s;
    }
    int T = g_threads;
    vector<vector<double>> cnl(T), wll(T);
    vector<char> chg(T, 0);
    int usedT = 1;
    double work = (double)n * K * d + (double)n * d;
    run_par(n, work, [&](int t, long lo, long hi, int TT) {
        if (t == 0) usedT = TT;
        if (update) {
            cnl[t].assign((size_t)K * d, 0.0);
            wll[t].assign(K, 0.0);
        }
        chg[t] = assign_range(X.data(), d, K, cold.data(), csn.data(), labels.data(), lo, hi, update,
                              update ? cnl[t].data() : nullptr, update ? wll[t].data() : nullptr);
    });
    bool changed = false;
    for (int t = 0; t < usedT; t++) if (chg[t]) changed = true;
    if (!update) return changed;
    std::fill(cnew.begin(), cnew.end(), 0.0);
    std::fill(w.begin(), w.end(), 0.0);
    for (int t = 0; t < usedT; t++) {
        for (size_t q = 0; q < (size_t)K * d; q++) cnew[q] += cnl[t][q];
        for (int j = 0; j < K; j++) w[j] += wll[t][j];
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
            int m = min(ne, n);
            std::partial_sort(order.begin(), order.begin() + m, order.end(), [&](int a, int b) {
                if (dist[a] != dist[b]) return dist[a] > dist[b];
                return a > b;
            });
            vector<int> far(ne);
            for (int idx = 0; idx < ne; idx++) far[idx] = order[idx];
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
    return changed;
}

int main(int argc, char** argv) {
    if (argc != 3) { cerr << "usage: prog in_dir out_dir\n"; return 1; }
    string in = argv[1], out = argv[2];
    {
        int T = 0;
        const char* e = getenv("OMP_NUM_THREADS");
        if (e) T = atoi(e);
        if (T <= 0) T = (int)std::thread::hardware_concurrency();
        if (T <= 0) T = 1;
        g_threads = T;
    }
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
        vector<double> s = colsum(X, n, d);
        double tl = 0;
        if (tol != 0) {
            vector<double> mean(d);
            for (long k = 0; k < d; k++) mean[k] = s[k] / (double)n;
            vector<double> vs(d, 0.0);
            if (d == 1) {
                vector<double> sq(n);
                for (long i = 0; i < n; i++) { double v = X[i] - mean[0]; sq[i] = v * v; }
                vs[0] = 0.0 + pairwise_sum(sq.data(), n, 1);
            } else {
                for (long k = 0; k < d; k++) { double v = X[k] - mean[k]; vs[k] = v * v; }
                for (long i = 1; i < n; i++) {
                    const double* r = &X[(size_t)i * d];
                    for (long k = 0; k < d; k++) { double v = r[k] - mean[k]; vs[k] = vs[k] + v * v; }
                }
            }
            vector<double> var(d);
            for (long k = 0; k < d; k++) var[k] = vs[k] / (double)n;
            double mv = (0.0 + pairwise_sum(var.data(), d, 1)) / (double)d;
            tl = mv * tol;
        }
        vector<double> xmean(d);
        for (long k = 0; k < d; k++) xmean[k] = s[k] / (double)n;
        for (long i = 0; i < n; i++) {
            double* r = &X[(size_t)i * d];
            for (long k = 0; k < d; k++) r[k] -= xmean[k];
        }
        vector<double> centers = Ia.data;
        for (long j = 0; j < K; j++)
            for (long k = 0; k < d; k++) centers[j * d + k] -= xmean[k];

        int Ki = (int)K, ni = (int)n, di = (int)d;
        vector<double> centers_new(K * d, 0.0);
        vector<int> labels(n, -1);
        vector<double> w(K, 0.0), shift(K, 0.0);
        bool strict = false;
        long long it = 0;
        for (it = 0; it < max_iter; it++) {
            bool changed = lloyd(X, ni, di, Ki, centers, centers_new, w, labels, shift, true);
            std::swap(centers, centers_new);
            if (!changed) { strict = true; break; }
            vector<double> sh2(K);
            for (long j = 0; j < K; j++) sh2[j] = shift[j] * shift[j];
            double tot = 0.0 + pairwise_sum(sh2.data(), K, 1);
            if (tot <= tl) break;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            vector<double> dummy;
            lloyd(X, ni, di, Ki, centers, dummy, w, labels, shift, false);
        }
        double inertia = 0.0;
        {
            int T = g_threads;
            vector<double> part(T, 0.0);
            int usedT = 1;
            run_par(n, (double)n * d, [&](int t, long lo, long hi, int TT) {
                if (t == 0) usedT = TT;
                double acc = 0.0;
                for (long i = lo; i < hi; i++) {
                    int j = labels[i];
                    acc += euclid(&X[(size_t)i * d], &centers[(size_t)j * d], di, true) * 1.0;
                }
                part[t] = acc;
            });
            for (int t = 0; t < usedT; t++) inertia += part[t];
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