The C++17 program below is a correct translation of the Python computation `run(X, labels)`: it passes all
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
from sklearn.metrics import silhouette_score

def run(X, labels):
    return silhouette_score(X, labels)
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [30, 2], [150, 4], [60, 3], [100, 2], [40, 5]
- `labels`: int64 (std::int64_t), 1-d array, e.g. shapes [30], [150], [60], [100], [40]

## Outputs

- `out_0`: float64 (double), scalar (0-d array)

## Program to make fast

```cpp
#include "npy.hpp"
#include <cstdio>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <iostream>

static double pairwise_sum(const double* a, long n) {
    if (n < 8) {
        double res = -0.0;
        for (long i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        long i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        long n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage: prog in_dir out_dir");
    std::string in_dir = argv[1], out_dir = argv[2];
    npy::Array<double> X;
    npy::Array<std::int64_t> L;
    try {
        X = npy::load<double>(in_dir + "/in_X.npy");
        L = npy::load<std::int64_t>(in_dir + "/in_labels.npy");
    } catch (const std::exception& e) {
        fail(std::string("load error: ") + e.what());
    }
    // check_array X
    if (X.ndim() == 0) fail("Expected 2D array, got scalar array instead");
    if (X.ndim() == 1) fail("Expected 2D array, got 1D array instead");
    if (X.ndim() >= 3) fail("Found array with dim >= 3");
    for (size_t i = 0; i < X.data.size(); i++)
        if (!std::isfinite(X.data[i])) fail("Input X contains NaN or infinity.");
    size_t n = X.shape[0], f = X.shape[1];
    if (n < 1) fail("Found array with 0 sample(s)");
    if (f < 1) fail("Found array with 0 feature(s)");
    // labels
    size_t nl;
    if (L.ndim() == 1) nl = L.shape[0];
    else if (L.ndim() == 2 && L.shape[1] == 1) nl = L.shape[0];
    else fail("y should be a 1d array");
    if (nl != n) fail("Found input variables with inconsistent numbers of samples");
    // LabelEncoder
    std::vector<std::int64_t> uniq(L.data.begin(), L.data.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    std::vector<long> lab(n);
    for (size_t i = 0; i < n; i++)
        lab[i] = std::lower_bound(uniq.begin(), uniq.end(), L.data[i]) - uniq.begin();
    size_t K = uniq.size();
    std::vector<double> freqs(K, 0.0);
    std::vector<long> freqi(K, 0);
    for (size_t i = 0; i < n; i++) freqi[lab[i]]++;
    for (size_t k = 0; k < K; k++) freqs[k] = (double)freqi[k];
    if (!(1 < K && K < n)) fail("Number of labels is invalid. Valid values are 2 to n_samples - 1 (inclusive)");
    // row norms
    std::vector<double> XX(n);
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        for (size_t k = 0; k < f; k++) s += X.data[i * f + k] * X.data[i * f + k];
        XX[i] = s;
    }
    std::vector<double> intra(n), inter(n);
    std::vector<double> drow(n), cd(K);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < n; j++) {
            double dot = 0.0;
            for (size_t k = 0; k < f; k++) dot += X.data[i * f + k] * X.data[j * f + k];
            double d = -2.0 * dot;
            d += XX[i];
            d += XX[j];
            if (!(d >= 0.0)) d = (std::isnan(d) ? d : 0.0);
            if (i == j) d = 0.0;
            drow[j] = std::sqrt(d);
        }
        std::fill(cd.begin(), cd.end(), 0.0);
        for (size_t j = 0; j < n; j++) cd[lab[j]] += drow[j];
        intra[i] = cd[lab[i]];
        cd[lab[i]] = std::numeric_limits<double>::infinity();
        double mn = std::numeric_limits<double>::infinity();
        bool first = true;
        for (size_t k = 0; k < K; k++) {
            double v = cd[k] / freqs[k];
            if (first) { mn = v; first = false; }
            else if (std::isnan(mn) || std::isnan(v)) mn = std::nan("");
            else if (v < mn) mn = v;
        }
        inter[i] = mn;
    }
    std::vector<double> sil(n);
    for (size_t i = 0; i < n; i++) {
        double denom = (double)(freqi[lab[i]] - 1);
        double a = intra[i] / denom;
        double b = inter[i];
        double s = b - a;
        double m;
        if (std::isnan(a) || std::isnan(b)) m = std::nan("");
        else m = std::max(a, b);
        s /= m;
        if (std::isnan(s)) s = 0.0;
        else if (std::isinf(s)) s = s > 0 ? std::numeric_limits<double>::max() : -std::numeric_limits<double>::max();
        sil[i] = s;
    }
    double total = pairwise_sum(sil.data(), (long)n);
    double mean = total / (double)n;
    try {
        npy::save_scalar<double>(out_dir + "/out_0.npy", mean);
    } catch (const std::exception& e) {
        fail(std::string("save error: ") + e.what());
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