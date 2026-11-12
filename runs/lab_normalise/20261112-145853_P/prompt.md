Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. A block that starts with 'kept: error check, ...' raises an error: implement every such check that the inputs can trigger, so that the program rejects the same inputs as Python. Functions listed as left out are configuration or dispatch helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from labnorm import normalise

def run(X):
    return normalise(X)

# ===== module labnorm
import numpy as np
CLIP = 4.0

def _centre(col):
    n = col.size
    s = np.sort(col)
    k = n // 8
    if n - 2 * k < 4:
        return float(np.median(s))
    return float(np.mean(s[k:n - k]))

def _spread(col):
    dev = np.abs(col - np.median(col))
    mad = np.median(dev)
    if mad > 0:
        return 1.4826 * mad
    mean_dev = np.mean(dev)
    if mean_dev > 0:
        return 1.2533 * mean_dev
    return 1.0

def _soft_clip(z, clip):
    big = np.abs(z) > clip
    out = z.copy()
    out[big] = np.sign(z[big]) * (clip + np.log1p(np.abs(z[big]) - clip))
    return out

def normalise(X, clip=CLIP):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        'kept: error check, not executed in discovery (X.ndim != 2 or X.shape[0] < 2)'
        raise ValueError('normalise needs a 2-d array with at least 2 rows')
    if not np.all(np.isfinite(X)):
        'kept: error check, not executed in discovery (not np.all(np.isfinite(X)))'
        raise ValueError('normalise does not accept NaN or infinite values')
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        out[:, j] = _soft_clip((col - _centre(col)) / _spread(col), clip)
    return out

# ===== module numpy._core.fromnumeric
import numpy as np
from . import _methods, multiarray as mu
from .multiarray import asanyarray

def _wrapreduction_any_all(obj, ufunc, method, axis, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(obj) is not mu.ndarray)')
    return ufunc.reduce(obj, axis, bool, out, **passkwargs)

def partition(a, kth, axis=-1, kind='introselect', order=None):
    if axis is None:
        a = asanyarray(a).flatten()
        axis = -1
    else:
        raise NotImplementedError('pruned: not executed (not (axis is None))')
    a.partition(kth, axis=axis, kind=kind, order=order)
    return a

def sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=np._NoValue):
    if axis is None:
        raise NotImplementedError('pruned: not executed (axis is None)')
    else:
        a = asanyarray(a).copy(order='K')
    if descending is not np._NoValue:
        raise NotImplementedError('pruned: not executed (descending is not np._NoValue)')
    else:
        a.sort(axis=axis, kind=kind, order=order, stable=stable)
    return a

def all(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    return _wrapreduction_any_all(a, np.logical_and, 'all', axis, out, keepdims=keepdims, where=where)

def mean(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is not np._NoValue)')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed (where is not np._NoValue)')
    if type(a) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(a) is not mu.ndarray)')
    return _methods._mean(a, axis=axis, dtype=dtype, out=out, **kwargs)

# ===== module numpy.lib._function_base_impl
import numpy as np
from numpy._core.fromnumeric import mean, partition

def _ureduce(a, func, keepdims=False, **kwargs):
    a = np.asanyarray(a)
    axis = kwargs.get('axis')
    out = kwargs.get('out')
    if keepdims is np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is np._NoValue)')
    nd = a.ndim
    if axis is not None:
        raise NotImplementedError('pruned: not executed (axis is not None)')
    elif keepdims and out is not None:
        raise NotImplementedError('pruned: not executed (keepdims and out is not None)')
    r = func(a, **kwargs)
    if out is not None:
        raise NotImplementedError('pruned: not executed (out is not None)')
    if keepdims:
        raise NotImplementedError('pruned: not executed (keepdims)')
    return r

def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    return _ureduce(a, func=_median, keepdims=keepdims, axis=axis, out=out, overwrite_input=overwrite_input)

def _median(a, axis=None, out=None, overwrite_input=False):
    a = np.asanyarray(a)
    if axis is None:
        sz = a.size
    else:
        raise NotImplementedError('pruned: not executed (not (axis is None))')
    if sz % 2 == 0:
        szh = sz // 2
        kth = [szh - 1, szh]
    else:
        kth = [(sz - 1) // 2]
    supports_nans = np.issubdtype(a.dtype, np.inexact) or a.dtype.kind in 'Mm'
    if supports_nans:
        kth.append(-1)
    if overwrite_input:
        raise NotImplementedError('pruned: not executed (overwrite_input)')
    else:
        part = partition(a, kth, axis=axis)
    if part.shape == ():
        'kept: not executed in discovery, condition depends on data (part.shape == ())'
        return part.item()
    if axis is None:
        axis = 0
    indexer = [slice(None)] * part.ndim
    index = part.shape[axis] // 2
    if part.shape[axis] % 2 == 1:
        indexer[axis] = slice(index, index + 1)
    else:
        indexer[axis] = slice(index - 1, index + 1)
    indexer = tuple(indexer)
    rout = mean(part[indexer], axis=axis, out=out)
    if supports_nans and sz > 0:
        rout = np.lib._utils_impl._median_nancheck(part, rout, axis)
    return rout

# ===== module numpy._core.numerictypes
from .multiarray import dtype
from ._type_aliases import allTypes
generic = allTypes['generic']

def issubclass_(arg1, arg2):
    try:
        return issubclass(arg1, arg2)
    except TypeError:
        return False

def issubdtype(arg1, arg2):
    if not issubclass_(arg1, generic):
        arg1 = dtype(arg1).type
    if not issubclass_(arg2, generic):
        raise NotImplementedError('pruned: not executed (not issubclass_(arg2, generic))')
    return issubclass(arg1, arg2)

# ===== module numpy._core._methods
from numpy._core import multiarray as mu, numerictypes as nt, umath as um
from numpy._core.multiarray import asanyarray
bool_dt = mu.dtype('bool')
umr_sum = um.add.reduce
umr_any = um.logical_or.reduce

def _any(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    if dtype is None:
        dtype = bool_dt
    if where is True:
        return umr_any(a, axis, dtype, out, keepdims)
    raise NotImplementedError('pruned: not executed (not (where is True))')

def _count_reduce_items(arr, axis, keepdims=False, where=True):
    if where is True:
        if axis is None:
            axis = tuple(range(arr.ndim))
        elif not isinstance(axis, tuple):
            axis = (axis,)
        items = 1
        for ax in axis:
            items *= arr.shape[mu.normalize_axis_index(ax, arr.ndim)]
        items = nt.intp(items)
    else:
        raise NotImplementedError('pruned: not executed (not (where is True))')
    return items

def _mean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    arr = asanyarray(a)
    is_float16_result = False
    rcount = _count_reduce_items(arr, axis, keepdims=keepdims, where=where)
    if rcount == 0 if where is True else umr_any(rcount == 0, axis=None):
        raise NotImplementedError('pruned: not executed (rcount == 0 if where is True else umr_any(rcount == 0, axis=None))')
    if dtype is None:
        if issubclass(arr.dtype.type, (nt.integer, nt.bool)):
            raise NotImplementedError('pruned: not executed (issubclass(arr.dtype.type, (nt.integer, nt.bool)))')
        elif issubclass(arr.dtype.type, nt.float16):
            raise NotImplementedError('pruned: not executed (issubclass(arr.dtype.type, nt.float16))')
    ret = umr_sum(arr, axis, dtype, out, keepdims, where=where)
    if isinstance(ret, mu.ndarray):
        raise NotImplementedError('pruned: not executed (isinstance(ret, mu.ndarray))')
    elif hasattr(ret, 'dtype'):
        if is_float16_result:
            raise NotImplementedError('pruned: not executed (is_float16_result)')
        else:
            ret = ret.dtype.type(ret / rcount)
    else:
        raise NotImplementedError("pruned: not executed (not (hasattr(ret, 'dtype')))")
    return ret

# ===== module numpy.lib._utils_impl
import numpy as np

def _median_nancheck(data, result, axis):
    if data.size == 0:
        'kept: not executed in discovery, condition depends on data (data.size == 0)'
        return result
    potential_nans = data.take(-1, axis=axis)
    n = np.isnan(potential_nans)
    if np.ma.isMaskedArray(n):
        'kept: not executed in discovery, condition depends on data (np.ma.isMaskedArray(n))'
        n = n.filled(False)
    if not n.any():
        return result
    'kept: not executed in discovery, condition depends on data (not (not n.any()))'
    if isinstance(result, np.generic):
        return potential_nans
    np.copyto(result, potential_nans, where=n)
    return result

# ===== module numpy.ma.core
def isMaskedArray(x):
    return isinstance(x, MaskedArray)

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core.fromnumeric._all_dispatcher, numpy._core.fromnumeric._mean_dispatcher, numpy._core.fromnumeric._partition_dispatcher, numpy._core.fromnumeric._sort_dispatcher, numpy._core.multiarray.empty_like, numpy.lib._function_base_impl._median_dispatcher

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy.absolute(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   absolute(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Calculate the absolute value element-wise.

# --- numpy.add.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.
# Source (only the parts needed):
# from https://raw.githubusercontent.com/numpy/numpy/v2.5.4/numpy/_core/src/umath/loops_utils.h.src
#define PW_BLOCKSIZE    128

# from https://raw.githubusercontent.com/numpy/numpy/v2.5.4/numpy/_core/src/umath/loops_utils.h.src
static inline @type@
@TYPE@_pairwise_sum(char *a, npy_intp n, npy_intp stride)
{
    if (n < 8) {
        npy_intp i;
        /*
         * Start with -0 to preserve -0 values.  The reason is that summing
         * only -0 should return -0, but `0 + -0 == 0` while `-0 + -0 == -0`.
         */
        @type@ res = -0.0;

        for (i = 0; i < n; i++) {
            res += @trf@(*((@dtype@*)(a + i * stride)));
        }
        return res;
    }
    else if (n <= PW_BLOCKSIZE) {
        npy_intp i;
        @type@ r[8], res;

        /*
         * sum a block with 8 accumulators
         * 8 times unroll reduces blocksize to 16 and allows vectorization with
         * avx without changing summation ordering
         */
        r[0] = @trf@(*((@dtype@ *)(a + 0 * stride)));
        r[1] = @trf@(*((@dtype@ *)(a + 1 * stride)));
        r[2] = @trf@(*((@dtype@ *)(a + 2 * stride)));
        r[3] = @trf@(*((@dtype@ *)(a + 3 * stride)));
        r[4] = @trf@(*((@dtype@ *)(a + 4 * stride)));
        r[5] = @trf@(*((@dtype@ *)(a + 5 * stride)));
        r[6] = @trf@(*((@dtype@ *)(a + 6 * stride)));
        r[7] = @trf@(*((@dtype@ *)(a + 7 * stride)));

        for (i = 8; i < n - (n % 8); i += 8) {
            /* small blocksizes seems to mess with hardware prefetch */
            NPY_PREFETCH(a + (i + 512/(npy_intp)sizeof(@dtype@))*stride, 0, 3);
            r[0] += @trf@(*((@dtype@ *)(a + (i + 0) * stride)));
            r[1] += @trf@(*((@dtype@ *)(a + (i + 1) * stride)));
            r[2] += @trf@(*((@dtype@ *)(a + (i + 2) * stride)));
            r[3] += @trf@(*((@dtype@ *)(a + (i + 3) * stride)));
            r[4] += @trf@(*((@dtype@ *)(a + (i + 4) * stride)));
            r[5] += @trf@(*((@dtype@ *)(a + (i + 5) * stride)));
            r[6] += @trf@(*((@dtype@ *)(a + (i + 6) * stride)));
            r[7] += @trf@(*((@dtype@ *)(a + (i + 7) * stride)));
        }

        /* accumulate now to avoid stack spills for single peel loop */
        res = ((r[0] + r[1]) + (r[2] + r[3])) +
              ((r[4] + r[5]) + (r[6] + r[7]));

        /* do non multiple of 8 rest */
        for (; i < n; i++) {
            res += @trf@(*((@dtype@ *)(a + i * stride)));
        }
        return res;
    }
    else {
        /* divide by two but avoid non-multiples of unroll factor */
        npy_intp n2 = n / 2;

        n2 -= n2 % 8;
        return @TYPE@_pairwise_sum(a, n2, stride) +
               @TYPE@_pairwise_sum(a + n2 * stride, n - n2, stride);
    }
}

# --- numpy.asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an ndarray, but pass ndarray subclasses through.

# --- numpy.asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an array.

# --- numpy.bool.any(self, /, axis=None, out=None, keepdims=False, *, where=True)
#   Scalar method identical to `ndarray.any`.

# --- numpy.copyto(dst, src, casting='same_kind', where=True)
#   copyto(dst, src, casting='same_kind', where=True)
#   
#   Copies values from one array to another, broadcasting as necessary.

# --- numpy.empty_like(prototype, /, dtype=None, order='K', subok=True, shape=None, *, device=None)
#   Return a new array with the same shape and type as a given array.
#   
#   Parameters

# --- numpy.isfinite(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isfinite(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for finiteness (not infinity and not Not a Number).

# --- numpy.isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for NaN and return result as a boolean array.

# --- numpy.lib.array_utils.normalize_axis_index
#   normalize_axis_index(axis, ndim, msg_prefix=None)
#   
#   Normalizes an axis index, `axis`, such that is a valid positive index into

# --- numpy.log1p(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   log1p(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Return the natural logarithm of one plus the input array, element-wise.

# --- numpy.logical_and(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   logical_and(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Compute the truth value of x1 AND x2 element-wise.

# --- numpy.logical_and.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.logical_or.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.ndarray.copy(self, /, order='C')
#   a.copy(order='C')
#   
#   Return a copy of the array.

# --- numpy.ndarray.flatten(self, /, order='C')
#   a.flatten(order='C')
#   
#   Return a copy of the array collapsed into one dimension.

# --- numpy.ndarray.partition(self, kth, /, axis=-1, kind='introselect', order=None)
#   a.partition(kth, axis=-1, kind='introselect', order=None)
#   
#   Partially sorts the elements in the array in such a way that the value of

# --- numpy.ndarray.sort(self, /, axis=-1, kind=None, order=None, *, stable=None, descending=None)
#   a.sort(axis=-1, kind=None, order=None, *, stable=None, descending=None)
#   
#   Sort an array in-place. Refer to `numpy.sort` for full documentation.

# --- numpy.ndarray.take(self, indices, /, axis=None, out=None, mode='raise')
#   a.take(indices, axis=None, out=None, mode='raise')
#   
#   Return an array formed from the elements of `a` at the given indices.

# --- numpy.sign(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   sign(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Returns an element-wise indication of the sign of a number.
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 2], [10, 5], [100, 3]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 2], [10, 5], [100, 3]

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