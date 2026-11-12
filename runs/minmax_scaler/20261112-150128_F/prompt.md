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
from sklearn.preprocessing import MinMaxScaler

def run(X):
    return MinMaxScaler().fit_transform(X)
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 4], [10, 8], [100, 2]

## Outputs

- `out_0`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 4], [10, 8], [100, 2]

## Program to make fast

```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: prog <in_dir> <out_dir>\n";
        return 1;
    }
    std::string in_dir = argv[1], out_dir = argv[2];
    try {
        npy::Array<double> X = npy::load<double>(in_dir + "/in_X.npy");

        // Dimension checks
        if (X.ndim() == 0) {
            std::cerr << "Expected 2D array, got scalar array instead\n";
            return 1;
        }
        if (X.ndim() == 1) {
            std::cerr << "Expected 2D array, got 1D array instead\n";
            return 1;
        }
        if (X.ndim() >= 3) {
            std::cerr << "Found array with dim " << X.ndim()
                      << ", while dim <= 2 is required by MinMaxScaler.\n";
            return 1;
        }

        // Finite check (NaN allowed, inf not)
        for (double v : X.data) {
            if (std::isinf(v)) {
                std::cerr << "Input X contains infinity or a value too large for dtype('float64').\n";
                return 1;
            }
        }

        std::size_t n = X.shape[0], m = X.shape[1];
        if (n < 1) {
            std::cerr << "Found array with 0 sample(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
        }
        if (m < 1) {
            std::cerr << "Found array with 0 feature(s) while a minimum of 1 is required by MinMaxScaler.\n";
            return 1;
        }

        // fmin/fmax reductions along axis 0
        std::vector<double> dmin(m), dmax(m);
        for (std::size_t j = 0; j < m; ++j) {
            double mn = X.data[j], mx = X.data[j];
            for (std::size_t i = 1; i < n; ++i) {
                double v = X.data[i * m + j];
                mn = std::fmin(mn, v);
                mx = std::fmax(mx, v);
            }
            dmin[j] = mn;
            dmax[j] = mx;
        }

        const double eps = std::numeric_limits<double>::epsilon();
        std::vector<double> scale(m), mins(m);
        for (std::size_t j = 0; j < m; ++j) {
            double range = dmax[j] - dmin[j];
            if (range < 10.0 * eps) range = 1.0;
            double s = 1.0 / range;
            scale[j] = s;
            double prod = dmin[j] * s;
            mins[j] = 0.0 - prod;
        }

        npy::Array<double> out;
        out.shape = X.shape;
        out.data.resize(n * m);
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = 0; j < m; ++j) {
                volatile double t = X.data[i * m + j] * scale[j];
                double r = t;
                r += mins[j];
                out.data[i * m + j] = r;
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