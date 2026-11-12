The C++17 program below is a correct translation of the Python computation `run(X, Y)`: it passes all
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
from sklearn.metrics.pairwise import euclidean_distances

def run(X, Y):
    return euclidean_distances(X, Y)
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [10, 3], [30, 4], [50, 2], [5, 6], [25, 10]
- `Y`: float64 (double), 2-d array, e.g. shapes [8, 3], [20, 4], [50, 2], [40, 6], [15, 10]

## Outputs

- `out_0`: float64 (double), 2-d array, e.g. shapes [10, 8], [30, 20], [50, 50], [5, 40], [25, 15]

## Program to make fast

```cpp
#include "npy.hpp"
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

static void fail(const std::string& m) {
    std::cerr << m << std::endl;
    std::exit(1);
}

static void check(const npy::Array<double>& a, const char* name) {
    if (a.ndim() == 0) fail(std::string("Expected 2D array, got scalar array instead: ") + name);
    if (a.ndim() == 1) fail(std::string("Expected 2D array, got 1D array instead: ") + name);
    if (a.ndim() >= 3) fail(std::string("Found array with dim >= 3: ") + name);
    for (double v : a.data) {
        if (std::isnan(v)) fail("Input contains NaN.");
        if (std::isinf(v)) fail("Input contains infinity or a value too large for dtype('float64').");
    }
    if (a.shape[0] < 1) fail("Found array with 0 sample(s) while a minimum of 1 is required by check_pairwise_arrays.");
    if (a.shape[1] < 1) fail("Found array with 0 feature(s) while a minimum of 1 is required by check_pairwise_arrays.");
}

int main(int argc, char** argv) {
    if (argc < 3) fail("usage: prog <in_dir> <out_dir>");
    std::string in = argv[1], out = argv[2];
    npy::Array<double> X, Y;
    try {
        X = npy::load<double>(in + "/in_X.npy");
        Y = npy::load<double>(in + "/in_Y.npy");
    } catch (const std::exception& e) {
        fail(e.what());
    }
    check(X, "X");
    check(Y, "Y");
    if (X.shape[1] != Y.shape[1]) fail("Incompatible dimension for X and Y matrices");
    size_t n = X.shape[0], m = Y.shape[0], d = X.shape[1];
    std::vector<double> XX(n), YY(m);
    for (size_t i = 0; i < n; i++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * X.data[i * d + k];
        XX[i] = s;
    }
    for (size_t j = 0; j < m; j++) {
        double s = 0.0;
        for (size_t k = 0; k < d; k++) s += Y.data[j * d + k] * Y.data[j * d + k];
        YY[j] = s;
    }
    npy::Array<double> R;
    R.shape = {n, m};
    R.data.resize(n * m);
    for (size_t i = 0; i < n; i++) {
        for (size_t j = 0; j < m; j++) {
            double s = 0.0;
            for (size_t k = 0; k < d; k++) s += X.data[i * d + k] * Y.data[j * d + k];
            double v = -2.0 * s;
            v += XX[i];
            v += YY[j];
            if (!(v >= 0.0)) v = (std::isnan(v) ? v : 0.0);
            R.data[i * m + j] = std::sqrt(v);
        }
    }
    try {
        npy::save<double>(out + "/out_0.npy", R);
    } catch (const std::exception& e) {
        fail(e.what());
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