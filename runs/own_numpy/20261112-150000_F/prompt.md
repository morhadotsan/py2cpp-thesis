The C++17 program below is a correct translation of the Python computation `run(x, window)`: it passes all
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
import numpy as np

def softmax(x):
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)

def moving_average(x, window):
    kernel = np.ones(window) / window
    return np.convolve(x, kernel, mode='valid')

def run(x, window):
    return (softmax(x), moving_average(x, window))
```

## Inputs (arguments of `run`, in order)

- `x`: float64 (double), 1-d array, e.g. shapes [10], [30], [100], [64], [20]
- `window`: int64 (std::int64_t), scalar (0-d array)

## Outputs

- `out_0`: float64 (double), 1-d array, e.g. shapes [10], [30], [100], [64], [20]
- `out_1`: float64 (double), 1-d array, e.g. shapes [8], [26], [94], [61], [19]

## Program to make fast

```cpp
#include "npy.hpp"
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <stdexcept>

static double pairwise_sum(const double* a, std::int64_t n) {
    if (n < 8) {
        double res = -0.0;
        for (std::int64_t i = 0; i < n; i++) res += a[i];
        return res;
    } else if (n <= 128) {
        double r[8];
        for (int k = 0; k < 8; k++) r[k] = a[k];
        std::int64_t i;
        for (i = 8; i < n - (n % 8); i += 8) {
            for (int k = 0; k < 8; k++) r[k] += a[i + k];
        }
        double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; i++) res += a[i];
        return res;
    } else {
        std::int64_t n2 = n / 2;
        n2 -= n2 % 8;
        return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
    }
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: prog <in_dir> <out_dir>\n");
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> x = npy::load<double>(in_dir + "/in_x.npy");
        npy::Array<std::int64_t> wa = npy::load<std::int64_t>(in_dir + "/in_window.npy");
        if (x.ndim() != 1) throw std::runtime_error("x must be 1-d");
        if (wa.size() != 1) throw std::runtime_error("window must be scalar");
        std::int64_t window = wa.data[0];
        std::int64_t n = (std::int64_t)x.size();

        // softmax
        if (n == 0) throw std::runtime_error("zero-size array to reduction operation maximum which has no identity");
        double mx = x.data[0];
        for (std::int64_t i = 1; i < n; i++) {
            double v = x.data[i];
            if (std::isnan(mx)) break;
            if (std::isnan(v) || v > mx) mx = v;
        }
        std::vector<double> e(n);
        for (std::int64_t i = 0; i < n; i++) e[i] = std::exp(x.data[i] - mx);
        double s = e[0];
        if (n > 1) s += pairwise_sum(e.data() + 1, n - 1);
        npy::Array<double> out0;
        out0.shape = {(std::size_t)n};
        out0.data.resize(n);
        for (std::int64_t i = 0; i < n; i++) out0.data[i] = e[i] / s;

        // moving average
        if (window < 0) throw std::runtime_error("negative dimensions are not allowed");
        if (window == 0) throw std::runtime_error("v cannot be empty");
        double k = 1.0 / (double)window;
        npy::Array<double> out1;
        if (window <= n) {
            std::int64_t len = n - window + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            for (std::int64_t i = 0; i < len; i++) {
                double sum = 0.0;
                for (std::int64_t j = 0; j < window; j++) sum += x.data[i + j] * k;
                out1.data[i] = sum;
            }
        } else {
            // swapped: a = kernel (len window), v = x; correlate(a, x[::-1])
            std::int64_t len = window - n + 1;
            out1.shape = {(std::size_t)len};
            out1.data.resize(len);
            for (std::int64_t i = 0; i < len; i++) {
                double sum = 0.0;
                for (std::int64_t j = 0; j < n; j++) sum += k * x.data[n - 1 - j];
                out1.data[i] = sum;
            }
        }

        npy::save(out_dir + "/out_0.npy", out0);
        npy::save(out_dir + "/out_1.npy", out1);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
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