Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. Functions listed as left out are configuration or input-validation helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from sklearn.preprocessing import StandardScaler

def run(X):
    return StandardScaler().fit_transform(X)

# ===== module sklearn.preprocessing._data
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.callback import CallbackSupportMixin
from sklearn.utils._array_api import _max_precision_float_dtype, get_namespace, get_namespace_and_device, supported_float_dtypes
from sklearn.utils.extmath import _incremental_mean_and_var
from sklearn.utils.validation import check_is_fitted, validate_data

def _is_constant_feature(var, mean, n_samples):
    xp, _, device_ = get_namespace_and_device(var, mean)
    max_float_dtype = _max_precision_float_dtype(xp=xp, device=device_)
    eps = xp.finfo(max_float_dtype).eps
    upper_bound = n_samples * eps * var + (n_samples * mean * eps) ** 2
    return var <= upper_bound

def _handle_zeros_in_scale(scale, copy=True, constant_mask=None):
    if np.isscalar(scale):
        raise NotImplementedError('pruned: not executed (np.isscalar(scale))')
    else:
        xp, _ = get_namespace(scale)
        if constant_mask is None:
            raise NotImplementedError('pruned: not executed (constant_mask is None)')
        if copy:
            raise NotImplementedError('pruned: not executed (copy)')
        scale[constant_mask] = 1.0
        return scale

class StandardScaler(CallbackSupportMixin, OneToOneFeatureMixin, TransformerMixin, BaseEstimator):

    def __init__(self, *, copy=True, with_mean=True, with_std=True):
        self.with_mean = with_mean
        self.with_std = with_std
        self.copy = copy

    def _reset(self):
        if hasattr(self, 'scale_'):
            raise NotImplementedError("pruned: not executed (hasattr(self, 'scale_'))")

    def fit(self, X, y=None, sample_weight=None):
        self._reset()
        return self.partial_fit(X, y, sample_weight)

    def partial_fit(self, X, y=None, sample_weight=None):
        xp, _, X_device = get_namespace_and_device(X)
        first_call = not hasattr(self, 'n_samples_seen_')
        X = validate_data(self, X, accept_sparse=('csr', 'csc'), dtype=supported_float_dtypes(xp, X_device), ensure_all_finite='allow-nan', reset=first_call)
        n_features = X.shape[1]
        callback_ctx = self._init_callback_context()
        callback_ctx.call_on_fit_task_begin(estimator=self, X=X, y=y, metadata={'sample_weight': sample_weight})
        if sample_weight is not None:
            raise NotImplementedError('pruned: not executed (sample_weight is not None)')
        dtype = xp.int64 if sample_weight is None else X.dtype
        if first_call:
            self.n_samples_seen_ = xp.zeros(n_features, dtype=dtype, device=X_device)
        else:
            raise NotImplementedError('pruned: not executed (not (first_call))')
        if sparse.issparse(X):
            raise NotImplementedError('pruned: not executed (sparse.issparse(X))')
        else:
            if not hasattr(self, 'scale_'):
                self.mean_ = 0.0
                if self.with_std:
                    self.var_ = 0.0
                else:
                    raise NotImplementedError('pruned: not executed (not (self.with_std))')
            if not self.with_mean and (not self.with_std):
                raise NotImplementedError('pruned: not executed (not self.with_mean and (not self.with_std))')
            else:
                self.mean_, self.var_, self.n_samples_seen_ = _incremental_mean_and_var(X, self.mean_, self.var_, self.n_samples_seen_, sample_weight=sample_weight)
        if xp.max(self.n_samples_seen_) == xp.min(self.n_samples_seen_):
            self.n_samples_seen_ = self.n_samples_seen_[0]
        if self.with_std:
            constant_mask = _is_constant_feature(self.var_, self.mean_, self.n_samples_seen_)
            self.scale_ = _handle_zeros_in_scale(xp.sqrt(self.var_), copy=False, constant_mask=constant_mask)
        else:
            raise NotImplementedError('pruned: not executed (not (self.with_std))')
        callback_ctx.call_on_fit_task_end(estimator=self, X=X, y=y, metadata={'sample_weight': sample_weight}, reconstruction_attributes={})
        return self

    def transform(self, X, copy=None):
        xp, _, X_device = get_namespace_and_device(X)
        check_is_fitted(self)
        copy = copy if copy is not None else self.copy
        X = validate_data(self, X, reset=False, accept_sparse='csr', copy=copy, dtype=supported_float_dtypes(xp, X_device), force_writeable=True, ensure_all_finite='allow-nan')
        if sparse.issparse(X):
            raise NotImplementedError('pruned: not executed (sparse.issparse(X))')
        else:
            if self.with_mean:
                X -= xp.astype(self.mean_, X.dtype)
            if self.with_std:
                X /= xp.astype(self.scale_, X.dtype)
        return X

# ===== module sklearn.base
from sklearn.utils._metadata_requests import _routing_enabled
from sklearn.utils._set_output import _SetOutputMixin

class TransformerMixin(_SetOutputMixin):

    def fit_transform(self, X, y=None, **fit_params):
        if _routing_enabled():
            raise NotImplementedError('pruned: not executed (_routing_enabled())')
        if y is None:
            return self.fit(X, **fit_params).transform(X)
        else:
            raise NotImplementedError('pruned: not executed (not (y is None))')

# ===== module scipy._lib._sparse
def issparse(x):
    return isinstance(x, SparseABC)

# ===== module numpy._core.numerictypes
from . import multiarray as ma
from .multiarray import dtype, ndarray
from ._type_aliases import allTypes, sctypes

def _preprocess_dtype(dtype):
    orig_dtype = dtype
    if isinstance(dtype, ma.dtype):
        dtype = dtype.type
    if isinstance(dtype, ndarray) or dtype not in allTypes.values():
        raise NotImplementedError('pruned: not executed (isinstance(dtype, ndarray) or dtype not in allTypes.values())')
    return dtype

def isdtype(dtype, kind):
    try:
        dtype = _preprocess_dtype(dtype)
    except _PreprocessDTypeError:
        raise NotImplementedError('pruned: not executed (_PreprocessDTypeError never raised)')
    input_kinds = kind if isinstance(kind, tuple) else (kind,)
    processed_kinds = set()
    for kind in input_kinds:
        if kind == 'bool':
            raise NotImplementedError("pruned: not executed (kind == 'bool')")
        elif kind == 'signed integer':
            raise NotImplementedError("pruned: not executed (kind == 'signed integer')")
        elif kind == 'unsigned integer':
            raise NotImplementedError("pruned: not executed (kind == 'unsigned integer')")
        elif kind == 'integral':
            raise NotImplementedError("pruned: not executed (kind == 'integral')")
        elif kind == 'real floating':
            processed_kinds.update(sctypes['float'])
        elif kind == 'complex floating':
            processed_kinds.update(sctypes['complex'])
        else:
            raise NotImplementedError("pruned: not executed (not (kind == 'complex floating'))")
    return dtype in processed_kinds

# ===== module numpy._core.fromnumeric
import types
import numpy as np
from . import multiarray as mu
_gentype = types.GeneratorType

def _wrapreduction(obj, ufunc, method, axis, dtype, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(obj) is not mu.ndarray)')
    return ufunc.reduce(obj, axis, dtype, out, **passkwargs)

def _wrapreduction_any_all(obj, ufunc, method, axis, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(obj) is not mu.ndarray)')
    return ufunc.reduce(obj, axis, bool, out, **passkwargs)

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        raise NotImplementedError('pruned: not executed (isinstance(a, _gentype))')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

def any(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    return _wrapreduction_any_all(a, np.logical_or, 'any', axis, out, keepdims=keepdims, where=where)

def max(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    return _wrapreduction(a, np.maximum, 'max', axis, None, out, keepdims=keepdims, initial=initial, where=where)

def min(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    return _wrapreduction(a, np.minimum, 'min', axis, None, out, keepdims=keepdims, initial=initial, where=where)

# ===== module sklearn.utils.extmath
from contextlib import nullcontext
import numpy as np
from sklearn.utils._array_api import _is_numpy_namespace, _max_precision_float_dtype, _nansum, get_namespace_and_device

def _safe_accumulator_op(op, x, *args, **kwargs):
    xp, _, x_device = get_namespace_and_device(x)
    max_float_dtype = _max_precision_float_dtype(xp, device=x_device)
    if xp.isdtype(x.dtype, 'real floating') and xp.finfo(x.dtype).bits < xp.finfo(max_float_dtype).bits:
        raise NotImplementedError("pruned: not executed (xp.isdtype(x.dtype, 'real floating') and xp.finfo(x.dtype).bits < xp.finfo(max_float_dtype).bits)")
    return op(x, *args, **kwargs)

def _incremental_mean_and_var(X, last_mean, last_variance, last_sample_count, sample_weight=None):
    xp, _, X_device = get_namespace_and_device(X)
    max_float_dtype = _max_precision_float_dtype(xp, device=X_device)
    last_sample_count = xp.asarray(last_sample_count, dtype=max_float_dtype, device=X_device)
    last_sum = last_mean * last_sample_count
    X_nan_mask = xp.isnan(X)
    if xp.any(X_nan_mask):
        'kept: not executed in discovery, condition depends on data (xp.any(X_nan_mask))'
        sum_op = _nansum
    else:
        sum_op = xp.sum
    if sample_weight is not None:
        raise NotImplementedError('pruned: not executed (sample_weight is not None)')
    else:
        new_sum = _safe_accumulator_op(sum_op, X, axis=0)
        n_samples = X.shape[0]
        new_sample_count = n_samples - _safe_accumulator_op(sum_op, xp.astype(X_nan_mask, X.dtype), axis=0)
    updated_sample_count = last_sample_count + new_sample_count
    updated_mean = (last_sum + new_sum) / updated_sample_count
    if last_variance is None:
        raise NotImplementedError('pruned: not executed (last_variance is None)')
    else:
        T = new_sum / new_sample_count
        temp = X - T
        if sample_weight is not None:
            raise NotImplementedError('pruned: not executed (sample_weight is not None)')
        else:
            correction = _safe_accumulator_op(sum_op, temp, axis=0)
            temp **= 2
            new_unnormalized_variance = _safe_accumulator_op(sum_op, temp, axis=0)
        new_unnormalized_variance -= correction ** 2 / new_sample_count
        last_unnormalized_variance = last_variance * last_sample_count
        context_manager = np.errstate(divide='ignore', invalid='ignore') if _is_numpy_namespace(xp) else nullcontext()
        with context_manager:
            last_over_new_count = last_sample_count / new_sample_count
            updated_unnormalized_variance = last_unnormalized_variance + new_unnormalized_variance + last_over_new_count / updated_sample_count * (last_sum / last_over_new_count - new_sum) ** 2
        zeros = last_sample_count == 0
        updated_unnormalized_variance[zeros] = new_unnormalized_variance[zeros]
        updated_variance = updated_unnormalized_variance / updated_sample_count
    return (updated_mean, updated_variance, updated_sample_count)

# ===== module numpy._core.getlimits
from . import numeric

class finfo:

    def __new__(cls, dtype):
        if dtype is None:
            raise NotImplementedError('pruned: not executed (dtype is None)')
        try:
            obj = cls._finfo_cache.get(dtype)
            if obj is not None:
                return obj
        except TypeError:
            raise NotImplementedError('pruned: not executed (TypeError never raised)')
        try:
            dtype = numeric.dtype(dtype)
        except TypeError:
            raise NotImplementedError('pruned: not executed (TypeError never raised)')
        obj = cls._finfo_cache.get(dtype)
        if obj is not None:
            return obj
        raise NotImplementedError('pruned: not executed (not (obj is not None))')

# ===== module numpy._core.numeric
import numbers

def isscalar(element):
    return isinstance(element, generic) or type(element) in ScalarType or isinstance(element, numbers.Number)

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.fromnumeric._any_dispatcher, numpy._core.fromnumeric._max_dispatcher, numpy._core.fromnumeric._min_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.may_share_memory, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.base.BaseEstimator.__sklearn_tags__, sklearn.base.BaseEstimator._get_param_names, sklearn.base.BaseEstimator._validate_params, sklearn.base.BaseEstimator.get_params, sklearn.base.TransformerMixin.__sklearn_tags__, sklearn.base._fit_context, sklearn.callback._callback_context.CallbackContext._call_hooks, sklearn.callback._callback_context.CallbackContext._from_estimator, sklearn.callback._callback_context.CallbackContext.call_on_fit_task_begin, sklearn.callback._callback_context.CallbackContext.call_on_fit_task_end, sklearn.callback._callback_support.CallbackSupportMixin._init_callback_context, sklearn.callback._callback_support.callback_management_context, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases.finfo, sklearn.externals.array_api_compat.common._aliases.zeros, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.externals.array_api_compat.numpy._aliases.astype, sklearn.externals.array_api_compat.numpy._info.__array_namespace_info__.dtypes, sklearn.preprocessing._data.StandardScaler.__sklearn_tags__, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._max_precision_float_dtype, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._array_api.supported_float_dtypes, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._metadata_requests._routing_enabled, sklearn.utils._param_validation._Booleans.__init__, sklearn.utils._param_validation._Booleans.is_satisfied_by, sklearn.utils._param_validation._Constraint.__init__, sklearn.utils._param_validation._InstancesOf.__init__, sklearn.utils._param_validation._InstancesOf.is_satisfied_by, sklearn.utils._param_validation.make_constraint, sklearn.utils._param_validation.validate_parameter_constraints, sklearn.utils._set_output.ContainerAdaptersManager.supported_outputs, sklearn.utils._set_output._get_output_config, sklearn.utils._set_output._wrap_data_with_container, sklearn.utils._set_output._wrap_method_output, sklearn.utils._tags.get_tags, sklearn.utils.validation._assert_all_finite, sklearn.utils.validation._check_estimator_name, sklearn.utils.validation._check_feature_names, sklearn.utils.validation._check_n_features, sklearn.utils.validation._ensure_no_complex_data, sklearn.utils.validation._get_feature_names, sklearn.utils.validation._is_extension_array_dtype, sklearn.utils.validation._is_fitted, sklearn.utils.validation._num_features, sklearn.utils.validation._num_samples, sklearn.utils.validation._nw_into_df_or_series, sklearn.utils.validation.check_array, sklearn.utils.validation.check_is_fitted, sklearn.utils.validation.validate_data

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy.add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Add arguments element-wise.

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

# --- numpy.logical_or(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   logical_or(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Compute the truth value of x1 OR x2 element-wise.

# --- numpy.logical_or.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise maximum of array elements.

# --- numpy.maximum.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.minimum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   minimum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise minimum of array elements.

# --- numpy.minimum.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 4], [10, 8], [100, 2]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 4], [10, 8], [100, 2]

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