Translate the computation `run(X, Y)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed')` never ran; you do not need to implement it. Functions listed as left out are configuration or input-validation helpers; the inputs are already valid.
Compiled functions listed at the end have no Python source; implement what they do (Cython source is given when available).

## Python code

```python
# ===== module target
from sklearn.metrics.pairwise import euclidean_distances

def run(X, Y):
    return euclidean_distances(X, Y)

# ===== module scipy._lib._sparse
def issparse(x):
    return isinstance(x, SparseABC)

# ===== module numpy._core.numeric
import numbers

def isscalar(element):
    return isinstance(element, generic) or type(element) in ScalarType or isinstance(element, numbers.Number)

# ===== module sklearn.metrics.pairwise
import numpy as np
from scipy.sparse import issparse
from sklearn.utils import check_array
from sklearn.utils._array_api import _is_numpy_namespace, _modify_in_place_if_numpy, get_namespace, get_namespace_and_device
from sklearn.utils.extmath import row_norms, safe_sparse_dot

def _return_float_dtype(X, Y):
    xp, _ = get_namespace(X, Y)
    if not issparse(X) and (not isinstance(X, np.ndarray)):
        raise NotImplementedError('pruned: not executed')
    if Y is None:
        raise NotImplementedError('pruned: not executed')
    elif not issparse(Y) and (not isinstance(Y, np.ndarray)):
        raise NotImplementedError('pruned: not executed')
    else:
        Y_dtype = Y.dtype
    if X.dtype == Y_dtype == np.float32:
        raise NotImplementedError('pruned: not executed')
    else:
        dtype = float
    return (X, Y, dtype)

def _find_floating_dtype_allow_sparse(X, Y, xp=None):
    if any([issparse(X), issparse(Y)]) or _is_numpy_namespace(xp):
        X, Y, dtype_float = _return_float_dtype(X, Y)
    else:
        raise NotImplementedError('pruned: not executed')
    return (X, Y, dtype_float)

def check_pairwise_arrays(X, Y, *, precomputed=False, dtype='infer_float', accept_sparse='csr', ensure_all_finite=True, ensure_2d=True, copy=False):
    xp, _ = get_namespace(X, Y)
    X, Y, dtype_float = _find_floating_dtype_allow_sparse(X, Y, xp=xp)
    estimator = 'check_pairwise_arrays'
    if dtype == 'infer_float':
        dtype = dtype_float
    if Y is X or Y is None:
        raise NotImplementedError('pruned: not executed')
    else:
        X = check_array(X, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
        Y = check_array(Y, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
    if precomputed:
        raise NotImplementedError('pruned: not executed')
    elif ensure_2d and X.shape[1] != Y.shape[1]:
        raise NotImplementedError('pruned: not executed')
    return (X, Y)

def euclidean_distances(X, Y=None, *, Y_norm_squared=None, squared=False, X_norm_squared=None):
    xp, _ = get_namespace(X, Y)
    X, Y = check_pairwise_arrays(X, Y)
    if X_norm_squared is not None:
        raise NotImplementedError('pruned: not executed')
    if Y_norm_squared is not None:
        raise NotImplementedError('pruned: not executed')
    return _euclidean_distances(X, Y, X_norm_squared, Y_norm_squared, squared)

def _euclidean_distances(X, Y, X_norm_squared=None, Y_norm_squared=None, squared=False):
    xp, _, device_ = get_namespace_and_device(X, Y)
    if X_norm_squared is not None and X_norm_squared.dtype != xp.float32:
        raise NotImplementedError('pruned: not executed')
    elif X.dtype != xp.float32:
        XX = row_norms(X, squared=True)[:, None]
    else:
        raise NotImplementedError('pruned: not executed')
    if Y is X:
        raise NotImplementedError('pruned: not executed')
    elif Y_norm_squared is not None and Y_norm_squared.dtype != xp.float32:
        raise NotImplementedError('pruned: not executed')
    elif Y.dtype != xp.float32:
        YY = row_norms(Y, squared=True)[None, :]
    else:
        raise NotImplementedError('pruned: not executed')
    if X.dtype == xp.float32 or Y.dtype == xp.float32:
        raise NotImplementedError('pruned: not executed')
    else:
        distances = -2 * safe_sparse_dot(X, Y.T, dense_output=True)
        distances += XX
        distances += YY
    xp_zero = xp.asarray(0, device=device_, dtype=distances.dtype)
    distances = _modify_in_place_if_numpy(xp, xp.maximum, distances, xp_zero, out=distances)
    if X is Y:
        raise NotImplementedError('pruned: not executed')
    if squared:
        raise NotImplementedError('pruned: not executed')
    distances = _modify_in_place_if_numpy(xp, xp.sqrt, distances, out=distances)
    return distances

# ===== module numpy._core.numerictypes
from . import multiarray as ma
from .multiarray import dtype, ndarray
from ._type_aliases import allTypes, sctypes

def _preprocess_dtype(dtype):
    orig_dtype = dtype
    if isinstance(dtype, ma.dtype):
        dtype = dtype.type
    if isinstance(dtype, ndarray) or dtype not in allTypes.values():
        raise NotImplementedError('pruned: not executed')
    return dtype

def isdtype(dtype, kind):
    try:
        dtype = _preprocess_dtype(dtype)
    except _PreprocessDTypeError:
        raise NotImplementedError('pruned: not executed')
    input_kinds = kind if isinstance(kind, tuple) else (kind,)
    processed_kinds = set()
    for kind in input_kinds:
        if kind == 'bool':
            raise NotImplementedError('pruned: not executed')
        elif kind == 'signed integer':
            raise NotImplementedError('pruned: not executed')
        elif kind == 'unsigned integer':
            raise NotImplementedError('pruned: not executed')
        elif kind == 'integral':
            processed_kinds.update(sctypes['int'] + sctypes['uint'])
        elif kind == 'real floating':
            processed_kinds.update(sctypes['float'])
        elif kind == 'complex floating':
            processed_kinds.update(sctypes['complex'])
        else:
            raise NotImplementedError('pruned: not executed')
    return dtype in processed_kinds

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

# ===== module sklearn.utils.extmath
import numpy as np
from scipy import sparse
from sklearn.utils._array_api import _is_numpy_namespace, get_namespace

def row_norms(X, squared=False):
    if sparse.issparse(X):
        raise NotImplementedError('pruned: not executed')
    else:
        xp, _ = get_namespace(X)
        if _is_numpy_namespace(xp):
            X = np.asarray(X)
            norms = np.einsum('ij,ij->i', X, X)
            norms = xp.asarray(norms)
        else:
            raise NotImplementedError('pruned: not executed')
        if not squared:
            raise NotImplementedError('pruned: not executed')
    return norms

def safe_sparse_dot(a, b, *, dense_output=False):
    xp, _ = get_namespace(a, b)
    if a.ndim > 2 or b.ndim > 2:
        raise NotImplementedError('pruned: not executed')
    elif dense_output and a.ndim == 2 and (b.ndim == 2) and (sparse.issparse(a) and a.format in ('csc', 'csr')) and (sparse.issparse(b) and b.format in ('csc', 'csr')) and (a.dtype in (np.float32, np.float64)) and (b.dtype in (np.float32, np.float64)):
        raise NotImplementedError('pruned: not executed')
    else:
        ret = a @ b
    if sparse.issparse(a) and sparse.issparse(b) and dense_output and hasattr(ret, 'toarray'):
        raise NotImplementedError('pruned: not executed')
    return ret

# ===== module numpy._core.einsumfunc
from numpy._core.multiarray import c_einsum

def einsum(*operands, out=None, optimize=False, **kwargs):
    specified_out = out is not None
    if optimize is False:
        if specified_out:
            raise NotImplementedError('pruned: not executed')
        return c_einsum(*operands, **kwargs)

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.einsumfunc._einsum_dispatcher, numpy._core.fromnumeric._sum_dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._modify_in_place_if_numpy, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._param_validation._ArrayLikes.is_satisfied_by, sklearn.utils._param_validation._Booleans.__init__, sklearn.utils._param_validation._Booleans.is_satisfied_by, sklearn.utils._param_validation._Constraint.__init__, sklearn.utils._param_validation._InstancesOf.__init__, sklearn.utils._param_validation._InstancesOf.is_satisfied_by, sklearn.utils._param_validation._NoneConstraint.is_satisfied_by, sklearn.utils._param_validation.make_constraint, sklearn.utils._param_validation.validate_parameter_constraints, sklearn.utils._param_validation.validate_params, sklearn.utils.validation._assert_all_finite, sklearn.utils.validation._check_estimator_name, sklearn.utils.validation._ensure_no_complex_data, sklearn.utils.validation._is_arraylike, sklearn.utils.validation._is_arraylike_not_scalar, sklearn.utils.validation._is_extension_array_dtype, sklearn.utils.validation._num_samples, sklearn.utils.validation._nw_into_df_or_series, sklearn.utils.validation.check_array

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath.c_einsum
#   c_einsum(subscripts, *operands, out=None, dtype=None, order='K',
#          casting='safe')

# --- numpy.add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Add arguments element-wise.

# --- numpy.add.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an array.
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [10, 3], [30, 4], [50, 2], [5, 6], [25, 10]
- `Y`: float64 (double), 2-d array, e.g. shapes [8, 3], [20, 4], [50, 2], [40, 6], [15, 10]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), 2-d array, e.g. shapes [10, 8], [30, 20], [50, 50], [5, 40], [25, 15]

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