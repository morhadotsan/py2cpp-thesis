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

static int g_nt = 1;

template <class F>
static void parallel_for(long n, int nt, F f) {
    if (nt <= 1) { f(0, 0L, n); return; }
    vector<thread> th;
    for (int t = 0; t < nt; t++) {
        long lo = n * t / nt, hi = n * (t + 1) / nt;
        th.emplace_back([=, &f]() { f(t, lo, hi); });
    }
    for (auto& x : th) x.join();
}

static int threads_for(long n, long d) {
    long work = n * max(1L, d);
    long t = work / 40000;
    if (t < 1) t = 1;
    if (t > g_nt) t = g_nt;
    return (int)t;
}

static vector<double> colsum(const double* A, long n, long d) {
    vector<double> s(d, 0.0);
    if (d == 1) {
        s[0] = 0.0 + pairwise_sum(A, n, 1);
        return s;
    }
    int nt = threads_for(n, d);
    vector<vector<double>> part(nt, vector<double>(d, 0.0));
    parallel_for(n, nt, [&](int t, long lo, long hi) {
        double* p = part[t].data();
        for (long i = lo; i < hi; i++) {
            const double* r = A + i * d;
            for (long k = 0; k < d; k++) p[k] += r[k];
        }
    });
    for (int t = 0; t < nt; t++)
        for (long k = 0; k < d; k++) s[k] += part[t][k];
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

// returns number of changed labels
static long lloyd(const vector<double>& X, int n, int d, int K,
                  const vector<double>& cold, vector<double>& cnew,
                  vector<double>& w, vector<int>& labels, vector<double>& shift, bool update) {
    vector<double> csn(K);
    for (int j = 0; j < K; j++) {
        double s = 0.0;
        for (int k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        csn[j] = s;
    }
    vector<double> cT((size_t)K * d);
    for (int j = 0; j < K; j++)
        for (int k = 0; k < d; k++) cT[(size_t)k * K + j] = cold[(size_t)j * d + k];

    int nt = threads_for(n, (long)d * K);
    vector<vector<double>> pc(nt), pw(nt);
    vector<long> pch(nt, 0);
    const double* Xp = X.data();
    int* L = labels.data();
    parallel_for(n, nt, [&](int t, long lo, long hi) {
        vector<double> pd(K);
        vector<double> acc, ww;
        if (update) { acc.assign((size_t)K * d, 0.0); ww.assign(K, 0.0); }
        const double* ct = cT.data();
        const double* cs = csn.data();
        long changed = 0;
        for (long i = lo; i < hi; i++) {
            const double* x = Xp + (size_t)i * d;
            double* p = pd.data();
            for (int j = 0; j < K; j++) p[j] = 0.0;
            for (int k = 0; k < d; k++) {
                double xk = x[k];
                const double* c = ct + (size_t)k * K;
                for (int j = 0; j < K; j++) p[j] += xk * c[j];
            }
            for (int j = 0; j < K; j++) p[j] = cs[j] + (-2.0) * p[j];
            double mn = p[0]; int lab = 0;
            for (int j = 1; j < K; j++) if (p[j] < mn) { mn = p[j]; lab = j; }
            if (L[i] != lab) changed++;
            L[i] = lab;
            if (update) {
                ww[lab] += 1.0;
                double* a = acc.data() + (size_t)lab * d;
                for (int k = 0; k < d; k++) a[k] += x[k];
            }
        }
        pch[t] = changed;
        if (update) { pc[t] = std::move(acc); pw[t] = std::move(ww); }
    });
    long changed = 0;
    for (int t = 0; t < nt; t++) changed += pch[t];
    if (!update) return changed;
    std::fill(cnew.begin(), cnew.end(), 0.0);
    std::fill(w.begin(), w.end(), 0.0);
    for (int t = 0; t < nt; t++) {
        for (size_t q = 0; q < (size_t)K * d; q++) cnew[q] += pc[t][q];
        for (int j = 0; j < K; j++) w[j] += pw[t][j];
    }
    // relocate empty clusters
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
            // equivalent to stable ascending sort then taking from the end
            std::partial_sort(order.begin(), order.begin() + ne, order.end(), [&](int a, int b) {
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
        const char* e = getenv("OMP_NUM_THREADS");
        int v = 0;
        if (e) v = atoi(e);
        if (v <= 0) v = (int)std::thread::hardware_concurrency();
        if (v <= 0) v = 1;
        g_nt = v;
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
        {
            bool bad = false;
            for (double v : Xa.data) bad |= !std::isfinite(v);
            if (bad) throw runtime_error("X contains NaN or inf");
        }
        if (n < K) throw runtime_error("n_samples should be >= n_clusters");
        if ((long)Ia.shape[1] < 1) throw runtime_error("init too few features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init contains NaN or inf");
        if ((long)Ia.shape[1] != d) throw runtime_error("init shape mismatch");

        vector<double> X = std::move(Xa.data);
        vector<double> s = colsum(X.data(), n, d);
        vector<double> xmean(d);
        for (long k = 0; k < d; k++) xmean[k] = s[k] / (double)n;

        double tl = 0;
        if (tol != 0) {
            const vector<double>& mean = xmean;
            vector<double> vs(d, 0.0);
            if (d == 1) {
                vector<double> sq(n);
                for (long i = 0; i < n; i++) { double v = X[i] - mean[0]; sq[i] = v * v; }
                vs[0] = 0.0 + pairwise_sum(sq.data(), n, 1);
            } else {
                int nt = threads_for(n, d);
                vector<vector<double>> part(nt, vector<double>(d, 0.0));
                parallel_for(n, nt, [&](int t, long lo, long hi) {
                    double* p = part[t].data();
                    const double* m = mean.data();
                    for (long i = lo; i < hi; i++) {
                        const double* r = X.data() + i * d;
                        for (long k = 0; k < d; k++) { double v = r[k] - m[k]; p[k] += v * v; }
                    }
                });
                for (int t = 0; t < nt; t++)
                    for (long k = 0; k < d; k++) vs[k] += part[t][k];
            }
            vector<double> var(d);
            for (long k = 0; k < d; k++) var[k] = vs[k] / (double)n;
            double mv = (0.0 + pairwise_sum(var.data(), d, 1)) / (double)d;
            tl = mv * tol;
        }
        {
            int nt = threads_for(n, d);
            parallel_for(n, nt, [&](int, long lo, long hi) {
                const double* m = xmean.data();
                for (long i = lo; i < hi; i++) {
                    double* r = X.data() + i * d;
                    for (long k = 0; k < d; k++) r[k] -= m[k];
                }
            });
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
            long changed = lloyd(X, ni, di, Ki, centers, centers_new, w, labels, shift, true);
            std::swap(centers, centers_new);
            if (changed == 0) { strict = true; break; }
            vector<double> sh2(K);
            for (long j = 0; j < K; j++) sh2[j] = shift[j] * shift[j];
            double tot = 0.0 + pairwise_sum(sh2.data(), K, 1);
            if (tot <= tl) break;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            vector<double> dummy = centers;
            lloyd(X, ni, di, Ki, centers, dummy, w, labels, shift, false);
        }
        double inertia = 0.0;
        {
            int nt = threads_for(n, d);
            vector<double> part(nt, 0.0);
            parallel_for(n, nt, [&](int t, long lo, long hi) {
                double acc = 0.0;
                for (long i = lo; i < hi; i++) {
                    int j = labels[i];
                    acc += euclid(&X[i * d], &centers[j * d], di, true);
                }
                part[t] = acc;
            });
            for (int t = 0; t < nt; t++) inertia += part[t];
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