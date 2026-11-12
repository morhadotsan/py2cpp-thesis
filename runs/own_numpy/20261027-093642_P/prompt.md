Translate the computation `run(x, window)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed')` never ran; you do not need to implement it. Functions listed as left out are configuration or input-validation helpers; the inputs are already valid.
Compiled functions listed at the end have no Python source; implement what they do (Cython source is given when available).

## Python code

```python
# ===== module target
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

# ===== module numpy._core.fromnumeric
import types
import numpy as np
from . import multiarray as mu
_gentype = types.GeneratorType

def _wrapreduction(obj, ufunc, method, axis, dtype, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed')
    return ufunc.reduce(obj, axis, dtype, out, **passkwargs)

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        raise NotImplementedError('pruned: not executed')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

def max(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    return _wrapreduction(a, np.maximum, 'max', axis, None, out, keepdims=keepdims, initial=initial, where=where)

# ===== module numpy._core.numeric
from . import multiarray
from .multiarray import array, dtype, empty

def ones(shape, dtype=None, order='C', *, device=None, like=None):
    if like is not None:
        raise NotImplementedError('pruned: not executed')
    a = empty(shape, dtype, order, device=device)
    multiarray.copyto(a, 1, casting='unsafe')
    return a

def convolve(a, v, mode='full'):
    a, v = (array(a, copy=None, ndmin=1), array(v, copy=None, ndmin=1))
    if len(a) == 0:
        raise NotImplementedError('pruned: not executed')
    if len(v) == 0:
        raise NotImplementedError('pruned: not executed')
    if len(v) > len(a):
        raise NotImplementedError('pruned: not executed')
    return multiarray.correlate(a, v[::-1], mode)

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core.fromnumeric._max_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.copyto, numpy._core.numeric._convolve_dispatcher

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath.correlate
#   cross_correlate(a,v, mode=0)

# --- numpy.add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Add arguments element-wise.

# --- numpy.add.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.array(object, dtype=None, *, copy=True, order='K', subok=False, ndmin=0, ndmax=0, like=None)
#   array(object, dtype=None, *, copy=True, order='K', subok=False, ndmin=0,
#         ndmax=0, like=None)

# --- numpy.copyto(dst, src, casting='same_kind', where=True)
#   copyto(dst, src, casting='same_kind', where=True)
#   
#   Copies values from one array to another, broadcasting as necessary.

# --- numpy.empty(shape, dtype=None, order='C', *, device=None, like=None)
#   empty(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, without initializing entries.

# --- numpy.exp(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   exp(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Calculate the exponential of all elements in the input array.

# --- numpy.maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise maximum of array elements.

# --- numpy.maximum.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.
```

## Inputs (arguments of `run`, in order)

- `x`: float64 (double), 1-d array, e.g. shapes [10], [30], [100], [64], [20]
- `window`: int64 (std::int64_t), scalar (0-d array)

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), 1-d array, e.g. shapes [10], [30], [100], [64], [20]
- `out_1`: float64 (double), 1-d array, e.g. shapes [8], [26], [94], [61], [19]

## Program interface (fixed)

- Usage: `./prog <in_dir> <out_dir>`.
- Read argument `<name>` from `<in_dir>/in_<name>.npy`. Write output i to `<out_dir>/out_<i>.npy` with the dtype and number of dimensions listed above.
- Use only the C++17 standard library and `#include "npy.hpp"` (API below). No other libraries, threads, or files.
- Print nothing on stdout. On an error, print a message to stderr and exit with code 1.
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