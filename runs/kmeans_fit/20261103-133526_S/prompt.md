Translate the computation `run(X, init, max_iter, tol)` from the module `target` into one C++17 program.

The code calls library functions (NumPy, scikit-learn, ...) whose source is not shown. Implement exactly what they compute, including their handling of special cases.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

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

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: int32 (std::int32_t), 1-d array, e.g. shapes [50], [150], [80], [120], [60]
- `out_1`: float64 (double), 2-d array, e.g. shapes [3, 2], [3, 4], [4, 3], [5, 2], [2, 5]
- `out_2`: float64 (double), scalar (0-d array)
- `out_3`: int64 (std::int64_t), scalar (0-d array)

## Program interface (fixed)

- Usage: `./prog <in_dir> <out_dir>`.
- Read argument `<name>` from `<in_dir>/in_<name>.npy`. Write output i to `<out_dir>/out_<i>.npy` with the dtype and number of dimensions listed above.
- Use only the C++17 standard library and `#include "npy.hpp"` (API below). No other libraries, threads, or files.
- Print nothing on stdout. On an error or an unsupported input, print a message to stderr, write no
  outputs, and exit with code 1.
- Integer outputs must match exactly. Float outputs must match to a relative error of about 1e-9, so follow the
  Python computation closely (same formulas and order of operations where it matters).

## npy.hpp API

```cpp
namespace npy {
  template <typename T> struct Array {      // T is double, std::int64_t or std::int32_t
    std::vector<std::size_t> shape;         // empty for a 0-d array (scalar)
    std::vector<T> data;                    // row-major (C order)
    std::size_t ndim() const; std::size_t size() const;
    T& operator[](std::size_t i);           // flat index
    T& at(std::size_t i, std::size_t j);    // 2-d element
  };
  template <typename T> Array<T> load(const std::string& path);   // throws std::runtime_error if dtype differs
  template <typename T> void save(const std::string& path, const Array<T>& a);
  template <typename T> void save_scalar(const std::string& path, T value);  // 0-d array
}
```

Reply with exactly one ```cpp code block that contains the whole program, and nothing else.