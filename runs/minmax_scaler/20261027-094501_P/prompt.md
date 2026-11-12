Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed')` never ran; you do not need to implement it. Functions listed as left out are configuration or input-validation helpers; the inputs are already valid.
Compiled functions listed at the end have no Python source; implement what they do (Cython source is given when available).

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
from sklearn.utils._array_api import device, get_namespace
from sklearn.utils.validation import check_is_fitted, validate_data

def _handle_zeros_in_scale(scale, copy=True, constant_mask=None):
    if np.isscalar(scale):
        raise NotImplementedError('pruned: not executed')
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
            raise NotImplementedError('pruned: not executed')

    def fit(self, X, y=None):
        self._reset()
        return self.partial_fit(X, y)

    def partial_fit(self, X, y=None):
        feature_range = self.feature_range
        if feature_range[0] >= feature_range[1]:
            raise NotImplementedError('pruned: not executed')
        if sparse.issparse(X):
            raise NotImplementedError('pruned: not executed')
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
            raise NotImplementedError('pruned: not executed')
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
            raise NotImplementedError('pruned: not executed')
        return X

# ===== module sklearn.base
from sklearn.utils._metadata_requests import _routing_enabled
from sklearn.utils._set_output import _SetOutputMixin

class TransformerMixin(_SetOutputMixin):

    def fit_transform(self, X, y=None, **fit_params):
        if _routing_enabled():
            raise NotImplementedError('pruned: not executed')
        if y is None:
            return self.fit(X, **fit_params).transform(X)
        else:
            raise NotImplementedError('pruned: not executed')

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
            raise NotImplementedError('pruned: not executed')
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

# ===== module numpy.lib._nanfunctions_impl
import numpy as np

def nanmin(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed')
    if initial is not np._NoValue:
        raise NotImplementedError('pruned: not executed')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed')
    if (type(a) is np.ndarray or type(a) is np.memmap) and a.dtype != np.object_:
        res = np.fmin.reduce(a, axis=axis, out=out, **kwargs)
        if np.isnan(res).any():
            raise NotImplementedError('pruned: not executed')
    else:
        raise NotImplementedError('pruned: not executed')
    return res

def nanmax(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed')
    if initial is not np._NoValue:
        raise NotImplementedError('pruned: not executed')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed')
    if (type(a) is np.ndarray or type(a) is np.memmap) and a.dtype != np.object_:
        res = np.fmax.reduce(a, axis=axis, out=out, **kwargs)
        if np.isnan(res).any():
            raise NotImplementedError('pruned: not executed')
    else:
        raise NotImplementedError('pruned: not executed')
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

# ===== module numpy._core.numeric
import numbers

def isscalar(element):
    return isinstance(element, generic) or type(element) in ScalarType or isinstance(element, numbers.Number)

# ===== module numpy._core.getlimits
class finfo:

    def __new__(cls, dtype):
        if dtype is None:
            raise NotImplementedError('pruned: not executed')
        try:
            obj = cls._finfo_cache.get(dtype)
            if obj is not None:
                return obj
        except TypeError:
            raise NotImplementedError('pruned: not executed')

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.may_share_memory, numpy.lib._nanfunctions_impl._nanmax_dispatcher, numpy.lib._nanfunctions_impl._nanmin_dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.base.BaseEstimator.__sklearn_tags__, sklearn.base.BaseEstimator._get_param_names, sklearn.base.BaseEstimator._validate_params, sklearn.base.BaseEstimator.get_params, sklearn.base.TransformerMixin.__sklearn_tags__, sklearn.base._fit_context, sklearn.callback._callback_support.callback_management_context, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases.finfo, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.externals.array_api_compat.numpy._info.__array_namespace_info__.dtypes, sklearn.preprocessing._data.MinMaxScaler.__sklearn_tags__, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._nanmax, sklearn.utils._array_api._nanmin, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._array_api.supported_float_dtypes, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._metadata_requests._routing_enabled, sklearn.utils._param_validation._Booleans.__init__, sklearn.utils._param_validation._Booleans.is_satisfied_by, sklearn.utils._param_validation._Constraint.__init__, sklearn.utils._param_validation._InstancesOf.__init__, sklearn.utils._param_validation._InstancesOf.is_satisfied_by, sklearn.utils._param_validation.make_constraint, sklearn.utils._param_validation.validate_parameter_constraints, sklearn.utils._set_output.ContainerAdaptersManager.supported_outputs, sklearn.utils._set_output._get_output_config, sklearn.utils._set_output._wrap_data_with_container, sklearn.utils._set_output._wrap_method_output, sklearn.utils._tags.get_tags, sklearn.utils.validation._assert_all_finite, sklearn.utils.validation._check_estimator_name, sklearn.utils.validation._check_feature_names, sklearn.utils.validation._check_n_features, sklearn.utils.validation._ensure_no_complex_data, sklearn.utils.validation._get_feature_names, sklearn.utils.validation._is_extension_array_dtype, sklearn.utils.validation._is_fitted, sklearn.utils.validation._num_features, sklearn.utils.validation._num_samples, sklearn.utils.validation._nw_into_df_or_series, sklearn.utils.validation.check_array, sklearn.utils.validation.check_is_fitted, sklearn.utils.validation.validate_data

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy.add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   add(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Add arguments element-wise.

# --- numpy.add.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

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
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 4], [10, 8], [100, 2]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 4], [10, 8], [100, 2]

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