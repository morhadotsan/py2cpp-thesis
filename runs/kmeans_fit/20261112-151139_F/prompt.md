The C++17 program below is a correct translation of the Python computation `run(X, init, max_iter, tol)`: it passes all
tests. Make it as fast as possible for large inputs (millions of values), without changing its results or its
error handling.

You may now use:
- OpenBLAS through `#include <cblas.h>` (cblas_ddot, cblas_dgemv, cblas_dgemm, ...). It is linked statically.
  Use it where the computation is a dot product or a matrix product.
- Threads (std::thread). Use as many as the environment variable OMP_NUM_THREADS says, or
  std::thread::hardware_concurrency() if it is not set; OpenBLAS reads OPENBLAS_NUM_THREADS itself.
- Vector instructions: the program is compiled with `g++ -std=c++17 -O3 -march=native`.
- Faster algorithms (for example std::nth_element instead of a full sort for a median), memory access in row
  order, and no needless copies.

Keep:
- The program interface below and the output dtypes and shapes.
- The results: integer outputs exactly; float outputs to a relative error of about 1e-9, so a different order of
  additions is fine.
- Every check that rejects an input: the program must reject exactly the same inputs, with exit code 1.

## Python code

```python
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

def run(X, init, max_iter, tol):
    with threadpool_limits(limits=1, user_api='openmp'):
        model = KMeans(n_clusters=len(init), init=init, n_init=1, max_iter=int(max_iter), tol=float(tol)).fit(X)
    return (model.labels_, model.cluster_centers_, model.inertia_, model.n_iter_)
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [50, 2], [150, 4], [80, 3], [120, 2], [60, 5]
- `init`: float64 (double), 2-d array, e.g. shapes [3, 2], [3, 4], [4, 3], [5, 2], [2, 5]
- `max_iter`: int64 (std::int64_t), scalar (0-d array)
- `tol`: float64 (double), scalar (0-d array)

## Outputs

- `out_0`: int32 (std::int32_t), 1-d array, e.g. shapes [50], [150], [80], [120], [60]
- `out_1`: float64 (double), 2-d array, e.g. shapes [3, 2], [3, 4], [4, 3], [5, 2], [2, 5]
- `out_2`: float64 (double), scalar (0-d array)
- `out_3`: int64 (std::int64_t), scalar (0-d array)

## Program to make fast

```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
#include <algorithm>
#include <stdexcept>

using namespace std;

// numpy pairwise sum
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

// column sums along axis 0 of C-contiguous (n,d)
static vector<double> colsum(const vector<double>& A, long n, long d) {
    vector<double> s(d, 0.0);
    if (d == 1) {
        s[0] = 0.0 + pairwise_sum(A.data(), n, 1);
        return s;
    }
    for (long k = 0; k < d; k++) s[k] = A[k];
    for (long i = 1; i < n; i++)
        for (long k = 0; k < d; k++) s[k] = s[k] + A[i * d + k];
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

static void lloyd(const vector<double>& X, int n, int d, int K,
                  const vector<double>& cold, vector<double>& cnew,
                  vector<double>& w, vector<int>& labels, vector<double>& shift, bool update) {
    vector<double> csn(K);
    for (int j = 0; j < K; j++) {
        double s = 0.0;
        for (int k = 0; k < d; k++) s += cold[j * d + k] * cold[j * d + k];
        csn[j] = s;
    }
    if (update) {
        std::fill(cnew.begin(), cnew.end(), 0.0);
        std::fill(w.begin(), w.end(), 0.0);
    }
    vector<double> pd(K);
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < K; j++) {
            double dot = 0.0;
            for (int k = 0; k < d; k++) dot += X[(size_t)i * d + k] * cold[j * d + k];
            pd[j] = csn[j] + (-2.0) * dot;
        }
        double mn = pd[0]; int lab = 0;
        for (int j = 1; j < K; j++) if (pd[j] < mn) { mn = pd[j]; lab = j; }
        labels[i] = lab;
        if (update) {
            w[lab] += 1.0;
            for (int k = 0; k < d; k++) cnew[lab * d + k] += X[(size_t)i * d + k] * 1.0;
        }
    }
    if (!update) return;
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
    // average centers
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

        vector<double> X = Xa.data;
        // tolerance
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
        // centering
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
            labels_old = labels;
        }
        if (it == max_iter) it = max_iter - 1;
        if (!strict) {
            vector<double> dummy = centers;
            lloyd(X, ni, di, Ki, centers, dummy, w, labels, shift, false);
        }
        double inertia = 0.0;
        for (long i = 0; i < n; i++) {
            int j = labels[i];
            double sd = euclid(&X[i * d], &centers[j * d], di, true);
            inertia += sd * 1.0;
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

## Program interface (fixed)

- Usage: `./prog <in_dir> <out_dir>`. Read argument `<name>` from `<in_dir>/in_<name>.npy`; write output i to
  `<out_dir>/out_<i>.npy`.
- Use only the C++17 standard library, `#include "npy.hpp"` and `#include <cblas.h>`. No other libraries or files.
- Print nothing on stdout. On an error or an unsupported input, print a message to stderr, write no outputs,
  and exit with code 1.

Reply with exactly one ```cpp code block that contains the whole program, and nothing else.