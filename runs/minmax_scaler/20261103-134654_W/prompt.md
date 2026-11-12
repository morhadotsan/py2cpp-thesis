Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included in full below the example's own code. Functions listed as left out are configuration or input-validation helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from sklearn.preprocessing import MinMaxScaler

def run(X):
    return MinMaxScaler().fit_transform(X)

# ===== module sklearn.preprocessing._data
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils import _array_api
from sklearn.utils._array_api import _modify_in_place_if_numpy, device, get_namespace
from sklearn.utils.validation import check_is_fitted, validate_data

def _handle_zeros_in_scale(scale, copy=True, constant_mask=None):
    if np.isscalar(scale):
        if scale == 0.0:
            scale = 1.0
        return scale
    else:
        xp, _ = get_namespace(scale)
        if constant_mask is None:
            constant_mask = scale < 10 * xp.finfo(scale.dtype).eps
        if copy:
            scale = xp.asarray(scale, copy=True)
        scale[constant_mask] = 1.0
        return scale

class MinMaxScaler(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):

    def __init__(self, feature_range=(0, 1), *, copy=True, clip=False):
        self.feature_range = feature_range
        self.copy = copy
        self.clip = clip

    def _reset(self):
        if hasattr(self, 'scale_'):
            del self.scale_
            del self.min_
            del self.n_samples_seen_
            del self.data_min_
            del self.data_max_
            del self.data_range_

    def fit(self, X, y=None):
        self._reset()
        return self.partial_fit(X, y)

    def partial_fit(self, X, y=None):
        feature_range = self.feature_range
        if feature_range[0] >= feature_range[1]:
            raise ValueError('Minimum of desired feature range must be smaller than maximum. Got %s.' % str(feature_range))
        if sparse.issparse(X):
            raise TypeError('MinMaxScaler does not support sparse input. Consider using MaxAbsScaler instead.')
        xp, _ = get_namespace(X)
        first_pass = not hasattr(self, 'n_samples_seen_')
        X = validate_data(self, X, reset=first_pass, dtype=_array_api.supported_float_dtypes(xp, device=device(X)), ensure_all_finite='allow-nan')
        device_ = device(X)
        feature_range = (xp.asarray(feature_range[0], dtype=X.dtype, device=device_), xp.asarray(feature_range[1], dtype=X.dtype, device=device_))
        data_min = _array_api._nanmin(X, axis=0, xp=xp)
        data_max = _array_api._nanmax(X, axis=0, xp=xp)
        if first_pass:
            self.n_samples_seen_ = X.shape[0]
        else:
            data_min = xp.minimum(self.data_min_, data_min)
            data_max = xp.maximum(self.data_max_, data_max)
            self.n_samples_seen_ += X.shape[0]
        data_range = data_max - data_min
        self.scale_ = (feature_range[1] - feature_range[0]) / _handle_zeros_in_scale(data_range, copy=True)
        self.min_ = feature_range[0] - data_min * self.scale_
        self.data_min_ = data_min
        self.data_max_ = data_max
        self.data_range_ = data_range
        return self

    def transform(self, X):
        check_is_fitted(self)
        xp, _ = get_namespace(X)
        X = validate_data(self, X, copy=self.copy, dtype=_array_api.supported_float_dtypes(xp, device=device(X)), force_writeable=True, ensure_all_finite='allow-nan', reset=False)
        X *= self.scale_
        X += self.min_
        if self.clip:
            device_ = device(X)
            X = _modify_in_place_if_numpy(xp, xp.clip, X, xp.asarray(self.feature_range[0], dtype=X.dtype, device=device_), xp.asarray(self.feature_range[1], dtype=X.dtype, device=device_), out=X)
        return X

# ===== module sklearn.base
import warnings
from sklearn.utils._metadata_requests import _routing_enabled
from sklearn.utils._set_output import _SetOutputMixin

class TransformerMixin(_SetOutputMixin):

    def fit_transform(self, X, y=None, **fit_params):
        if _routing_enabled():
            transform_params = self.get_metadata_routing().consumes(method='transform', params=fit_params.keys())
            if transform_params:
                warnings.warn(f"This object ({self.__class__.__name__}) has a `transform` method which consumes metadata, but `fit_transform` does not forward metadata to `transform`. Please implement a custom `fit_transform` method to forward metadata to `transform` as well. Alternatively, you can explicitly do `set_transform_request`and set all values to `False` to disable metadata routed to `transform`, if that's an option.", UserWarning)
        if y is None:
            return self.fit(X, **fit_params).transform(X)
        else:
            return self.fit(X, y, **fit_params).transform(X)

# ===== module scipy._lib._sparse
def issparse(x):
    return isinstance(x, SparseABC)

# ===== module numpy._core.numerictypes
from . import multiarray as ma
from ._multiarray_umath import StringDType
from .multiarray import dtype, ndarray
from builtins import str
from ._type_aliases import allTypes, sctypes

def _preprocess_dtype(dtype):
    orig_dtype = dtype
    if isinstance(dtype, ma.dtype):
        dtype = dtype.type
    if isinstance(dtype, ndarray) or dtype not in allTypes.values():
        if isinstance(orig_dtype, StringDType) or orig_dtype is StringDType:
            return StringDType
        raise _PreprocessDTypeError
    return dtype

def isdtype(dtype, kind):
    try:
        dtype = _preprocess_dtype(dtype)
    except _PreprocessDTypeError:
        raise TypeError(f'dtype argument must be a NumPy dtype, but it is a {type(dtype)}.') from None
    input_kinds = kind if isinstance(kind, tuple) else (kind,)
    processed_kinds = set()
    for kind in input_kinds:
        if kind == 'bool':
            processed_kinds.add(allTypes['bool'])
        elif kind == 'signed integer':
            processed_kinds.update(sctypes['int'])
        elif kind == 'unsigned integer':
            processed_kinds.update(sctypes['uint'])
        elif kind == 'integral':
            processed_kinds.update(sctypes['int'] + sctypes['uint'])
        elif kind == 'real floating':
            processed_kinds.update(sctypes['float'])
        elif kind == 'complex floating':
            processed_kinds.update(sctypes['complex'])
        elif kind == 'numeric':
            processed_kinds.update(sctypes['int'] + sctypes['uint'] + sctypes['float'] + sctypes['complex'])
        elif isinstance(kind, str):
            raise ValueError(f'kind argument is a string, but {kind!r} is not a known kind name.')
        else:
            try:
                kind = _preprocess_dtype(kind)
            except _PreprocessDTypeError:
                raise TypeError(f'kind argument must be comprised of NumPy dtypes or strings only, but is a {type(kind)}.') from None
            processed_kinds.add(kind)
    return dtype in processed_kinds

# ===== module numpy._core.fromnumeric
import types
import numpy as np
from . import multiarray as mu
_gentype = types.GeneratorType

def _wrapreduction(obj, ufunc, method, axis, dtype, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        try:
            reduction = getattr(obj, method)
        except AttributeError:
            pass
        else:
            if dtype is not None:
                return reduction(axis=axis, dtype=dtype, out=out, **passkwargs)
            else:
                return reduction(axis=axis, out=out, **passkwargs)
    return ufunc.reduce(obj, axis, dtype, out, **passkwargs)

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        raise TypeError('Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

# ===== module numpy.lib._nanfunctions_impl
import warnings
import numpy as np

def nanmin(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        kwargs['keepdims'] = keepdims
    if initial is not np._NoValue:
        kwargs['initial'] = initial
    if where is not np._NoValue:
        kwargs['where'] = where
    if (type(a) is np.ndarray or type(a) is np.memmap) and a.dtype != np.object_:
        res = np.fmin.reduce(a, axis=axis, out=out, **kwargs)
        if np.isnan(res).any():
            warnings.warn('All-NaN slice encountered', RuntimeWarning, stacklevel=2)
    else:
        a, mask = _replace_nan(a, +np.inf)
        res = np.amin(a, axis=axis, out=out, **kwargs)
        if mask is None:
            return res
        kwargs.pop('initial', None)
        mask = np.all(mask, axis=axis, **kwargs)
        if np.any(mask):
            res = _copyto(res, np.nan, mask)
            warnings.warn('All-NaN axis encountered', RuntimeWarning, stacklevel=2)
    return res

def nanmax(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        kwargs['keepdims'] = keepdims
    if initial is not np._NoValue:
        kwargs['initial'] = initial
    if where is not np._NoValue:
        kwargs['where'] = where
    if (type(a) is np.ndarray or type(a) is np.memmap) and a.dtype != np.object_:
        res = np.fmax.reduce(a, axis=axis, out=out, **kwargs)
        if np.isnan(res).any():
            warnings.warn('All-NaN slice encountered', RuntimeWarning, stacklevel=2)
    else:
        a, mask = _replace_nan(a, -np.inf)
        res = np.amax(a, axis=axis, out=out, **kwargs)
        if mask is None:
            return res
        kwargs.pop('initial', None)
        mask = np.all(mask, axis=axis, **kwargs)
        if np.any(mask):
            res = _copyto(res, np.nan, mask)
            warnings.warn('All-NaN axis encountered', RuntimeWarning, stacklevel=2)
    return res

# ===== module numpy._core._methods
from numpy._core import multiarray as mu, umath as um
bool_dt = mu.dtype('bool')
umr_any = um.logical_or.reduce

def _any(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    if dtype is None:
        dtype = bool_dt
    if where is True:
        return umr_any(a, axis, dtype, out, keepdims)
    return umr_any(a, axis, dtype, out, keepdims, where=where)

# ===== module numpy._core.numeric
import numbers

def isscalar(element):
    return isinstance(element, generic) or type(element) in ScalarType or isinstance(element, numbers.Number)

# ===== module numpy._core.getlimits
from . import numeric
from ._multiarray_umath import _finfo_get_realdtype

class finfo:

    def __new__(cls, dtype):
        if dtype is None:
            raise TypeError('dtype must not be None')
        try:
            obj = cls._finfo_cache.get(dtype)
            if obj is not None:
                return obj
        except TypeError:
            pass
        try:
            dtype = numeric.dtype(dtype)
        except TypeError:
            dtype = numeric.dtype(type(dtype))
        obj = cls._finfo_cache.get(dtype)
        if obj is not None:
            return obj
        dtypes = [dtype]
        newdtype = numeric.result_type(dtype)
        if newdtype is not dtype:
            dtypes.append(newdtype)
            dtype = newdtype
        obj = cls._finfo_cache.get(dtype)
        if obj is not None:
            return obj
        sctype = newdtype.type
        if sctype is not None and (not issubclass(sctype, numeric.floating)):
            newdtype = _finfo_get_realdtype(dtype)
            if newdtype is not dtype:
                dtypes.append(newdtype)
                dtype = newdtype
                obj = cls._finfo_cache.get(dtype, None)
                if obj is not None:
                    for dt in dtypes:
                        cls._finfo_cache[dt] = obj
                    return obj
        obj = object.__new__(cls)._init(dtype)
        for dt in dtypes:
            cls._finfo_cache[dt] = obj
        return obj

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.may_share_memory, numpy.lib._nanfunctions_impl._nanmax_dispatcher, numpy.lib._nanfunctions_impl._nanmin_dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.base.BaseEstimator.__sklearn_tags__, sklearn.base.BaseEstimator._get_param_names, sklearn.base.BaseEstimator._validate_params, sklearn.base.BaseEstimator.get_params, sklearn.base.TransformerMixin.__sklearn_tags__, sklearn.base._fit_context, sklearn.callback._callback_support.callback_management_context, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases.finfo, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.externals.array_api_compat.numpy._info.__array_namespace_info__.dtypes, sklearn.preprocessing._data.MinMaxScaler.__sklearn_tags__, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._nanmax, sklearn.utils._array_api._nanmin, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._array_api.supported_float_dtypes, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._metadata_requests._routing_enabled, sklearn.utils._param_validation._Booleans.__init__, sklearn.utils._param_validation._Booleans.is_satisfied_by, sklearn.utils._param_validation._Constraint.__init__, sklearn.utils._param_validation._InstancesOf.__init__, sklearn.utils._param_validation._InstancesOf.is_satisfied_by, sklearn.utils._param_validation.make_constraint, sklearn.utils._param_validation.validate_parameter_constraints, sklearn.utils._set_output.ContainerAdaptersManager.supported_outputs, sklearn.utils._set_output._get_output_config, sklearn.utils._set_output._wrap_data_with_container, sklearn.utils._set_output._wrap_method_output, sklearn.utils._tags.get_tags, sklearn.utils.validation._assert_all_finite, sklearn.utils.validation._check_estimator_name, sklearn.utils.validation._check_feature_names, sklearn.utils.validation._check_n_features, sklearn.utils.validation._ensure_no_complex_data, sklearn.utils.validation._get_feature_names, sklearn.utils.validation._is_extension_array_dtype, sklearn.utils.validation._is_fitted, sklearn.utils.validation._num_features, sklearn.utils.validation._num_samples, sklearn.utils.validation._nw_into_df_or_series, sklearn.utils.validation.check_array, sklearn.utils.validation.check_is_fitted, sklearn.utils.validation.validate_data

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath._finfo_get_realdtype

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

# --- numpy.fmax(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   fmax(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise maximum of array elements.

# --- numpy.fmax.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.fmin(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   fmin(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise minimum of array elements.

# --- numpy.fmin.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for NaN and return result as a boolean array.

# --- numpy.logical_or.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.ndarray.any(self, /, axis=None, out=None, keepdims=False, *, where=True)
#   a.any(axis=None, out=None, *, keepdims=<no value>, where=<no value>)
#   
#   Returns True if any of the elements of `a` evaluate to True.

# --- numpy.result_type(*arrays_and_dtypes)
#   result_type(*arrays_and_dtypes)
#   
#   Returns the type that results from applying the NumPy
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