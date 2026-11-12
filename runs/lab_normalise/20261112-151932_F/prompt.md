The C++17 program below is a correct translation of the Python computation `run(X)`: it passes all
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
from labnorm import normalise

def run(X):
    return normalise(X)
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 2], [10, 5], [100, 3]

## Outputs

- `out_0`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 2], [10, 5], [100, 3]

## Program to make fast

```cpp
#include "npy.hpp"
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <cstdint>

// Pairwise summation with numpy's blocking and ordering.
static double pairwise_sum(const double* a, std::int64_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8], res;
        for (int t = 0; t < 8; t++) r[t] = a[t];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int t = 0; t < 8; t++) r[t] += a[i + t];
        }
        res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

static double mean_of(const double* a, std::int64_t n) {
    return pairwise_sum(a, n) / (double)n;
}

static double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    std::int64_t sz = (std::int64_t)v.size();
    std::int64_t idx = sz / 2;
    if (sz % 2 == 1) {
        return mean_of(&v[idx], 1);
    } else {
        return mean_of(&v[idx - 1], 2);
    }
}

static double centre(const std::vector<double>& col) {
    std::int64_t n = (std::int64_t)col.size();
    std::vector<double> s = col;
    std::sort(s.begin(), s.end());
    std::int64_t k = n / 8;
    if (n - 2 * k < 4) return median_of(s);
    return mean_of(&s[k], n - 2 * k);
}

static double spread(const std::vector<double>& col) {
    double med = median_of(col);
    std::vector<double> dev(col.size());
    for (size_t i = 0; i < col.size(); i++) dev[i] = std::fabs(col[i] - med);
    double mad = median_of(dev);
    if (mad > 0) return 1.4826 * mad;
    double md = mean_of(dev.data(), (std::int64_t)dev.size());
    if (md > 0) return 1.2533 * md;
    return 1.0;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");
        if (X.ndim() != 2 || X.shape[0] < 2) {
            std::cerr << "normalise needs a 2-d array with at least 2 rows\n";
            return 1;
        }
        for (size_t i = 0; i < X.size(); i++) {
            if (!std::isfinite(X.data[i])) {
                std::cerr << "normalise does not accept NaN or infinite values\n";
                return 1;
            }
        }
        size_t n = X.shape[0], m = X.shape[1];
        npy::Array<double> out;
        out.shape = X.shape;
        out.data.assign(n * m, 0.0);
        const double clip = 4.0;
        for (size_t j = 0; j < m; j++) {
            std::vector<double> col(n);
            for (size_t i = 0; i < n; i++) col[i] = X.data[i * m + j];
            double c = centre(col);
            double s = spread(col);
            for (size_t i = 0; i < n; i++) {
                double z = (col[i] - c) / s;
                double az = std::fabs(z);
                if (az > clip) {
                    double sg = (z > 0) ? 1.0 : ((z < 0) ? -1.0 : 0.0);
                    z = sg * (clip + std::log1p(az - clip));
                }
                out.data[i * m + j] = z;
            }
        }
        npy::save<double>(out_dir + "/out_0.npy", out);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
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