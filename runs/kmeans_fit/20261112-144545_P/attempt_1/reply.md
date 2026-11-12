```cpp
#include "npy.hpp"
#include <cmath>
#include <vector>
#include <string>
#include <iostream>
#include <algorithm>
#include <stdexcept>
#include <cstdint>

using namespace std;

static double pairwise(const double* a, long n, long stride) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i * stride];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int q = 0; q < 8; q++) r[q] = a[q * stride];
        long i;
        for (i = 8; i < n - (n % 8); i += 8)
            for (int q = 0; q < 8; q++) r[q] += a[(i + q) * stride];
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i * stride];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise(a, n2, stride) + pairwise(a + n2 * stride, n - n2, stride);
    }
}

// sum over axis 0 of C-contiguous (n,d)
static vector<double> colsum(const vector<double>& A, long n, long d) {
    vector<double> s(d);
    if (d == 1) { s[0] = pairwise(A.data(), n, 1); return s; }
    for (long j = 0; j < d; j++) s[j] = A[j];
    for (long i = 1; i < n; i++)
        for (long j = 0; j < d; j++) s[j] += A[i * d + j];
    return s;
}

static double euclid_sq(const double* a, const double* b, int nf) {
    int n4 = nf / 4, rem = nf % 4;
    double result = 0;
    for (int t = 0; t < n4; t++) {
        result += ((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) +
                   (a[2] - b[2]) * (a[2] - b[2]) + (a[3] - b[3]) * (a[3] - b[3]));
        a += 4; b += 4;
    }
    for (int i = 0; i < rem; i++) result += (a[i] - b[i]) * (a[i] - b[i]);
    return result;
}

// ---- numpy introselect (arg version) ----
static const double* GV;
static inline bool lessv(long a, long b) { return GV[a] < GV[b]; }

static void dumb_select(long* t, long num, long kth) {
    for (long i = 0; i <= kth; i++) {
        long minidx = i;
        double minval = GV[t[i]];
        for (long k = i + 1; k < num; k++) {
            if (GV[t[k]] < minval) { minidx = k; minval = GV[t[k]]; }
        }
        swap(t[i], t[minidx]);
    }
}
static void median3_swap(long* t, long low, long mid, long high) {
    if (lessv(t[high], t[mid])) swap(t[high], t[mid]);
    if (lessv(t[high], t[low])) swap(t[high], t[low]);
    if (lessv(t[low], t[mid])) swap(t[low], t[mid]);
    swap(t[mid], t[low + 1]);
}
static long median5(long* t) {
    if (lessv(t[1], t[0])) swap(t[1], t[0]);
    if (lessv(t[4], t[3])) swap(t[4], t[3]);
    if (lessv(t[3], t[0])) swap(t[3], t[0]);
    if (lessv(t[4], t[1])) swap(t[4], t[1]);
    if (lessv(t[2], t[1])) swap(t[2], t[1]);
    if (lessv(t[3], t[2])) {
        if (lessv(t[3], t[1])) return 1;
        else return 3;
    }
    return 2;
}
static void introselect(long* t, long num, long kth);
static long median_of_median5(long* t, long num) {
    long right = num - 1;
    long nmed = (right + 1) / 5;
    long i, subleft;
    for (i = 0, subleft = 0; i < nmed; i++, subleft += 5) {
        long m = median5(t + subleft);
        swap(t[subleft + m], t[i]);
    }
    if (nmed > 2) introselect(t, nmed, nmed / 2);
    return nmed / 2;
}
static void unguarded_partition(long* t, double pivot, long* ll, long* hh) {
    for (;;) {
        do { (*ll)++; } while (GV[t[*ll]] < pivot);
        do { (*hh)--; } while (pivot < GV[t[*hh]]);
        if (*hh < *ll) break;
        swap(t[*ll], t[*hh]);
    }
}
static int msb(unsigned long u) { int d = 0; while (u >>= 1) d++; return d; }
static void introselect(long* t, long num, long kth) {
    long low = 0, high = num - 1;
    if (kth - low < 3) { dumb_select(t + low, high - low + 1, kth - low); return; }
    else if (kth == num - 1) {
        long maxidx = low; double maxval = GV[t[low]];
        for (long k = low + 1; k < num; k++)
            if (!(GV[t[k]] <= maxval)) { maxidx = k; maxval = GV[t[k]]; }
        swap(t[kth], t[maxidx]);
        return;
    }
    int depth_limit = msb((unsigned long)num) * 2;
    for (; low + 1 < high;) {
        long ll = low + 1, hh = high;
        if (depth_limit > 0 || hh - ll < 5) {
            long mid = low + (high - low) / 2;
            median3_swap(t, low, mid, high);
        } else {
            long mid = ll + median_of_median5(t + ll, hh - ll);
            swap(t[mid], t[low]);
            ll--; hh++;
        }
        depth_limit--;
        unguarded_partition(t, GV[t[low]], &ll, &hh);
        swap(t[low], t[hh]);
        if (hh >= kth) high = hh - 1;
        if (hh <= kth) low = ll;
    }
    if (high == low + 1) {
        if (lessv(t[high], t[low])) swap(t[high], t[low]);
    }
}

// ---- lloyd ----
static int N, D, K;
static vector<double> Xc, SW;

static void lloyd_iter(const vector<double>& cold, vector<double>* cnew, vector<double>& wic,
                       vector<int>& labels, vector<double>& shift, bool update) {
    vector<double> cn(K);
    for (int j = 0; j < K; j++) {
        double s = 0;
        for (int f = 0; f < D; f++) s += cold[j * D + f] * cold[j * D + f];
        cn[j] = s;
    }
    if (update) {
        fill(cnew->begin(), cnew->end(), 0.0);
        fill(wic.begin(), wic.end(), 0.0);
    }
    vector<double> pd(K);
    for (int i = 0; i < N; i++) {
        const double* x = &Xc[(size_t)i * D];
        for (int j = 0; j < K; j++) {
            double acc = 0;
            for (int f = 0; f < D; f++) acc += x[f] * cold[j * D + f];
            pd[j] = cn[j] + (-2.0) * acc;
        }
        double mn = pd[0]; int lab = 0;
        for (int j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = j; }
        labels[i] = lab;
        if (update) {
            wic[lab] += SW[i];
            for (int f = 0; f < D; f++) (*cnew)[lab * D + f] += x[f] * SW[i];
        }
    }
    if (!update) return;
    vector<double>& cnw = *cnew;
    // relocate empty clusters
    vector<int> empty;
    for (int j = 0; j < K; j++) if (wic[j] == 0) empty.push_back(j);
    int n_empty = (int)empty.size();
    if (n_empty > 0) {
        vector<double> dist(N), tmp(D);
        for (int i = 0; i < N; i++) {
            for (int f = 0; f < D; f++) {
                double dd = Xc[(size_t)i * D + f] - cold[labels[i] * D + f];
                tmp[f] = dd * dd;
            }
            dist[i] = pairwise(tmp.data(), D, 1);
        }
        vector<long> t(N);
        for (int i = 0; i < N; i++) t[i] = i;
        GV = dist.data();
        introselect(t.data(), N, N - n_empty);
        vector<long> far(n_empty);
        for (int q = 0; q < n_empty; q++) far[q] = t[N - 1 - q];
        double mx = dist[0];
        for (int i = 1; i < N; i++) if (dist[i] > mx) mx = dist[i];
        if (!(mx == 0)) {
            for (int idx = 0; idx < n_empty; idx++) {
                int nid = empty[idx];
                long fi = far[idx];
                double w = SW[fi];
                int oid = labels[fi];
                for (int f = 0; f < D; f++) {
                    cnw[oid * D + f] -= Xc[(size_t)fi * D + f] * w;
                    cnw[nid * D + f] = Xc[(size_t)fi * D + f] * w;
                }
                wic[nid] = w;
                wic[oid] -= w;
            }
        }
    }
    // average
    int am = 0;
    for (int j = 1; j < K; j++) if (wic[j] > wic[am]) am = j;
    for (int j = 0; j < K; j++) {
        if (wic[j] > 0) {
            double alpha = 1.0 / wic[j];
            for (int f = 0; f < D; f++) cnw[j * D + f] *= alpha;
        } else {
            for (int f = 0; f < D; f++) cnw[j * D + f] = cnw[am * D + f];
        }
    }
    for (int j = 0; j < K; j++)
        shift[j] = sqrt(euclid_sq(&cnw[j * D], &cold[j * D], D));
}

int main(int argc, char** argv) {
    if (argc < 3) { cerr << "usage\n"; return 1; }
    string in = argv[1], out = argv[2];
    try {
        auto Xa = npy::load<double>(in + "/in_X.npy");
        auto Ia = npy::load<double>(in + "/in_init.npy");
        auto Ma = npy::load<int64_t>(in + "/in_max_iter.npy");
        auto Ta = npy::load<double>(in + "/in_tol.npy");
        if (Ia.ndim() == 0) throw runtime_error("init must be array");
        long kc = (long)Ia.shape[0];
        if (kc < 1) throw runtime_error("n_clusters must be >= 1");
        if (Ma.size() != 1 || Ta.size() != 1) throw runtime_error("bad scalar");
        int64_t max_iter = Ma.data[0];
        double tol = Ta.data[0];
        if (max_iter < 1) throw runtime_error("max_iter must be >= 1");
        if (std::isnan(tol) || tol < 0 || std::isinf(tol)) throw runtime_error("invalid tol");
        if (Xa.ndim() != 2) throw runtime_error("X must be 2D");
        if (Xa.shape[0] < 1) throw runtime_error("X has 0 samples");
        if (Xa.shape[1] < 1) throw runtime_error("X has 0 features");
        for (double v : Xa.data) if (!std::isfinite(v)) throw runtime_error("Input X contains NaN or infinity");
        N = (int)Xa.shape[0]; D = (int)Xa.shape[1]; K = (int)kc;
        if (N < K) throw runtime_error("n_samples should be >= n_clusters");
        Xc = Xa.data;
        // tolerance
        double ttol = 0;
        if (tol != 0) {
            vector<double> m = colsum(Xc, N, D);
            for (int f = 0; f < D; f++) m[f] /= (double)N;
            vector<double> sq((size_t)N * D);
            for (int i = 0; i < N; i++)
                for (int f = 0; f < D; f++) {
                    double dd = Xc[(size_t)i * D + f] - m[f];
                    sq[(size_t)i * D + f] = dd * dd;
                }
            vector<double> var = colsum(sq, N, D);
            for (int f = 0; f < D; f++) var[f] /= (double)N;
            double mv = pairwise(var.data(), D, 1) / (double)D;
            ttol = mv * tol;
        }
        SW.assign(N, 1.0);
        // init check
        if (Ia.ndim() != 2) throw runtime_error("init must be 2D");
        if (Ia.shape[1] < 1) throw runtime_error("init has 0 features");
        for (double v : Ia.data) if (!std::isfinite(v)) throw runtime_error("init contains NaN or infinity");
        if ((long)Ia.shape[1] != D) throw runtime_error("init shape mismatch");
        vector<double> centers = Ia.data;
        vector<double> Xmean = colsum(Xc, N, D);
        for (int f = 0; f < D; f++) Xmean[f] /= (double)N;
        for (int i = 0; i < N; i++)
            for (int f = 0; f < D; f++) Xc[(size_t)i * D + f] -= Xmean[f];
        for (int j = 0; j < K; j++)
            for (int f = 0; f < D; f++) centers[j * D + f] -= Xmean[f];

        vector<double> centers_new(centers.size(), 0.0);
        vector<int> labels(N, -1), labels_old(N, -1);
        vector<double> wic(K, 0.0), shift(K, 0.0);
        bool strict = false;
        int64_t it = 0;
        for (it = 0; it < max_iter; it++) {
            lloyd_iter(centers, &centers_new, wic, labels, shift, true);
            swap(centers, centers_new);
            if (labels == labels_old) { strict = true; break; }
            vector<double> s2(K);
            for (int j = 0; j < K; j++) s2[j] = shift[j] * shift[j];
            double tot = pairwise(s2.data(), K, 1);
            if (tot <= ttol) break;
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) lloyd_iter(centers, nullptr, wic, labels, shift, false);
        double inertia = 0.0;
        for (int i = 0; i < N; i++) {
            int j = labels[i];
            double sq = euclid_sq(&Xc[(size_t)i * D], &centers[j * D], D);
            inertia += sq * SW[i];
        }
        for (int j = 0; j < K; j++)
            for (int f = 0; f < D; f++) centers[j * D + f] += Xmean[f];

        npy::Array<int32_t> L; L.shape = {(size_t)N}; L.data.assign(labels.begin(), labels.end());
        npy::Array<double> C; C.shape = {(size_t)K, (size_t)D}; C.data = centers;
        npy::save(out + "/out_0.npy", L);
        npy::save(out + "/out_1.npy", C);
        npy::save_scalar<double>(out + "/out_2.npy", inertia);
        npy::save_scalar<int64_t>(out + "/out_3.npy", it + 1);
    } catch (const exception& e) {
        cerr << e.what() << "\n";
        return 1;
    }
    return 0;
}
```