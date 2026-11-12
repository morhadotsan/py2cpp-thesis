Translate the computation `run(X, Y)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. A block that starts with 'kept: error check, ...' raises an error: implement every such check that the inputs can trigger, so that the program rejects the same inputs as Python. Functions listed as left out are configuration or dispatch helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from sklearn.metrics.pairwise import euclidean_distances

def run(X, Y):
    return euclidean_distances(X, Y)

# ===== module sklearn.utils._param_validation
import functools
from abc import ABC
from inspect import signature
import numpy as np
from sklearn._config import config_context, get_config
from sklearn.utils.validation import _is_arraylike_not_scalar

def validate_parameter_constraints(parameter_constraints, params, caller_name):
    for param_name, param_val in params.items():
        if param_name not in parameter_constraints:
            raise NotImplementedError('pruned: not executed (param_name not in parameter_constraints)')
        constraints = parameter_constraints[param_name]
        if constraints == 'no_validation':
            raise NotImplementedError("pruned: not executed (constraints == 'no_validation')")
        constraints = [make_constraint(constraint) for constraint in constraints]
        for constraint in constraints:
            if constraint.is_satisfied_by(param_val):
                break
        else:
            'kept: not executed in discovery, condition depends on data (loop else never reached)'
            constraints = [constraint for constraint in constraints if not constraint.hidden]
            if len(constraints) == 1:
                constraints_str = f'{constraints[0]}'
            else:
                constraints_str = f'{', '.join([str(c) for c in constraints[:-1]])} or {constraints[-1]}'
            raise InvalidParameterError(f'The {param_name!r} parameter of {caller_name} must be {constraints_str}. Got {param_val!r} instead.')

def make_constraint(constraint):
    if isinstance(constraint, str) and constraint == 'array-like':
        return _ArrayLikes()
    if isinstance(constraint, str) and constraint == 'sparse matrix':
        return _SparseMatrices()
    if isinstance(constraint, str) and constraint == 'random_state':
        raise NotImplementedError("pruned: not executed (isinstance(constraint, str) and constraint == 'random_state')")
    if constraint is callable:
        raise NotImplementedError('pruned: not executed (constraint is callable)')
    if constraint is None:
        return _NoneConstraint()
    if isinstance(constraint, type):
        raise NotImplementedError('pruned: not executed (isinstance(constraint, type))')
    if isinstance(constraint, (Interval, StrOptions, Options, HasMethods, MissingValues)):
        raise NotImplementedError('pruned: not executed (isinstance(constraint, (Interval, StrOptions, Options, HasMethods, MissingValues)))')
    if isinstance(constraint, str) and constraint == 'boolean':
        return _Booleans()
    raise NotImplementedError("pruned: not executed (not (isinstance(constraint, str) and constraint == 'boolean'))")

def validate_params(parameter_constraints, *, prefer_skip_nested_validation):

    def decorator(func):
        raise NotImplementedError('pruned: not executed (after an exit)')

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            global_skip_validation = get_config()['skip_parameter_validation']
            if global_skip_validation:
                raise NotImplementedError('pruned: not executed (global_skip_validation)')
            func_sig = signature(func)
            params = func_sig.bind(*args, **kwargs)
            params.apply_defaults()
            to_ignore = [p.name for p in func_sig.parameters.values() if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
            to_ignore += ['self', 'cls']
            params = {k: v for k, v in params.arguments.items() if k not in to_ignore}
            validate_parameter_constraints(parameter_constraints, params, caller_name=func.__qualname__)
            try:
                with config_context(skip_parameter_validation=prefer_skip_nested_validation or global_skip_validation):
                    return func(*args, **kwargs)
            except InvalidParameterError as e:
                raise NotImplementedError('pruned: not executed (InvalidParameterError never raised)')
        raise NotImplementedError('pruned: not executed (after an exit)')
    raise NotImplementedError('pruned: not executed (after an exit)')

class _Constraint(ABC):

    def __init__(self):
        self.hidden = False

class _InstancesOf(_Constraint):

    def __init__(self, type):
        super().__init__()
        self.type = type

    def is_satisfied_by(self, val):
        return isinstance(val, self.type)

class _NoneConstraint(_Constraint):

    def is_satisfied_by(self, val):
        return val is None

class _ArrayLikes(_Constraint):

    def is_satisfied_by(self, val):
        return _is_arraylike_not_scalar(val)

class _Booleans(_Constraint):

    def __init__(self):
        super().__init__()
        self._constraints = [_InstancesOf(bool), _InstancesOf(np.bool_)]

    def is_satisfied_by(self, val):
        return any((c.is_satisfied_by(val) for c in self._constraints))

# ===== module sklearn.utils.validation
import numbers
import warnings
import narwhals.stable.v2 as nw
import numpy as np
import scipy.sparse as sp
from sklearn import get_config as _get_config
from sklearn.utils._array_api import _asarray_with_order, _is_numpy_namespace, get_namespace
from sklearn.utils.fixes import ComplexWarning

def _nw_into_df_or_series(x):
    return nw.dependencies.is_into_dataframe(x) or nw.dependencies.is_into_series(x)

def _assert_all_finite(X, allow_nan=False, msg_dtype=None, estimator_name=None, input_name=''):
    xp, is_array_api = get_namespace(X)
    if _get_config()['assume_finite']:
        raise NotImplementedError("pruned: not executed (_get_config()['assume_finite'])")
    X = xp.asarray(X)
    if not is_array_api and X.dtype == np.dtype('object') and (not allow_nan):
        raise NotImplementedError("pruned: not executed (not is_array_api and X.dtype == np.dtype('object') and (not allow_nan))")
    if not xp.isdtype(X.dtype, ('real floating', 'complex floating')):
        raise NotImplementedError("pruned: not executed (not xp.isdtype(X.dtype, ('real floating', 'complex floating')))")
    with np.errstate(over='ignore'):
        first_pass_isfinite = xp.isfinite(xp.sum(X))
    if first_pass_isfinite:
        return
    'kept: not executed in discovery, condition depends on data (not (first_pass_isfinite))'
    _assert_all_finite_element_wise(X, xp=xp, allow_nan=allow_nan, msg_dtype=msg_dtype, estimator_name=estimator_name, input_name=input_name)

def _is_arraylike(x):
    if sp.issparse(x):
        raise NotImplementedError('pruned: not executed (sp.issparse(x))')
    return hasattr(x, '__len__') or hasattr(x, 'shape') or hasattr(x, '__array__')

def _is_arraylike_not_scalar(array):
    return _is_arraylike(array) and (not np.isscalar(array))

def _num_samples(x):
    message = 'Expected sequence or array-like, got %s' % type(x)
    if hasattr(x, 'fit') and callable(x.fit):
        "kept: error check, not executed in discovery (hasattr(x, 'fit') and callable(x.fit))"
        raise TypeError(message)
    if hasattr(x, 'shape') and x.shape is not None:
        if len(x.shape) == 0:
            'kept: error check, not executed in discovery (len(x.shape) == 0)'
            raise TypeError(f'Input should have at least 1 dimension i.e. satisfy `len(x.shape) > 0`, got scalar `{x!r}` instead.')
        if isinstance(x.shape[0], numbers.Integral):
            return x.shape[0]
    raise NotImplementedError("pruned: not executed (not (hasattr(x, 'shape') and x.shape is not None))")

def _ensure_no_complex_data(array):
    if hasattr(array, 'dtype') and array.dtype is not None and hasattr(array.dtype, 'kind') and (array.dtype.kind == 'c'):
        "kept: error check, not executed in discovery (hasattr(array, 'dtype') and array.dtype is not None and hasattr(array.dtype, 'kind') and (array.dtype.kind == 'c'))"
        raise ValueError('Complex data not supported\n{}\n'.format(array))

def _check_estimator_name(estimator):
    if estimator is not None:
        if isinstance(estimator, str):
            return estimator
        else:
            raise NotImplementedError('pruned: not executed (not (isinstance(estimator, str)))')
    raise NotImplementedError('pruned: not executed (not (estimator is not None))')

def _is_extension_array_dtype(array):
    return hasattr(array, 'dtype') and hasattr(array.dtype, 'na_value')

def check_array(array, accept_sparse=False, *, accept_large_sparse=True, dtype='numeric', order=None, copy=False, force_writeable=False, ensure_all_finite=True, ensure_non_negative=False, ensure_2d=True, allow_nd=False, ensure_min_samples=1, ensure_min_features=1, estimator=None, input_name=''):
    if isinstance(array, np.matrix):
        'kept: error check, not executed in discovery (isinstance(array, np.matrix))'
        raise TypeError('np.matrix is not supported. Please convert to a numpy array with np.asarray. For more information see: https://numpy.org/doc/stable/reference/generated/numpy.matrix.html')
    xp, is_array_api_compliant = get_namespace(array)
    array_orig = array
    dtype_numeric = isinstance(dtype, str) and dtype == 'numeric'
    dtype_orig = getattr(array, 'dtype', None)
    if not is_array_api_compliant and (not hasattr(dtype_orig, 'kind')):
        raise NotImplementedError("pruned: not executed (not is_array_api_compliant and (not hasattr(dtype_orig, 'kind')))")
    dtypes_orig = None
    pandas_requires_conversion = False
    type_if_series = None
    if _nw_into_df_or_series(array):
        'kept: not executed in discovery, condition depends on data (_nw_into_df_or_series(array))'
        array_df = nw.from_native(array, allow_series=True)
    else:
        array_df = None
    is_pandas_fully_sparse_df = False
    if array_df is not None and array_df.implementation.is_pandas() and (len(array_df.shape) >= 2):
        raise NotImplementedError('pruned: not executed (array_df is not None and array_df.implementation.is_pandas() and (len(array_df.shape) >= 2))')
    elif (_is_extension_array_dtype(array) or hasattr(array, 'iloc')) and hasattr(array, 'dtype'):
        raise NotImplementedError("pruned: not executed ((_is_extension_array_dtype(array) or hasattr(array, 'iloc')) and hasattr(array, 'dtype'))")
    if dtype_numeric:
        raise NotImplementedError('pruned: not executed (dtype_numeric)')
    if isinstance(dtype, (list, tuple)):
        raise NotImplementedError('pruned: not executed (isinstance(dtype, (list, tuple)))')
    if pandas_requires_conversion:
        'kept: not executed in discovery, condition depends on data (pandas_requires_conversion)'
        new_dtype = dtype_orig if dtype is None else dtype
        array = array.astype(new_dtype)
        dtype = None
    if ensure_all_finite not in (True, False, 'allow-nan'):
        "kept: error check, not executed in discovery (ensure_all_finite not in (True, False, 'allow-nan'))"
        raise ValueError(f"ensure_all_finite should be a bool or 'allow-nan'. Got {ensure_all_finite!r} instead.")
    if dtype is not None and _is_numpy_namespace(xp):
        dtype = np.dtype(dtype)
    estimator_name = _check_estimator_name(estimator)
    context = ' by %s' % estimator_name if estimator is not None else ''
    if is_pandas_fully_sparse_df:
        raise NotImplementedError('pruned: not executed (is_pandas_fully_sparse_df)')
    if sp.issparse(array):
        raise NotImplementedError('pruned: not executed (sp.issparse(array))')
    else:
        with warnings.catch_warnings():
            try:
                warnings.simplefilter('error', ComplexWarning)
                if dtype is not None and xp.isdtype(dtype, 'integral'):
                    raise NotImplementedError("pruned: not executed (dtype is not None and xp.isdtype(dtype, 'integral'))")
                else:
                    array = _asarray_with_order(array, order=order, dtype=dtype, xp=xp)
            except ComplexWarning as complex_warning:
                raise NotImplementedError('pruned: not executed (ComplexWarning never raised)')
        _ensure_no_complex_data(array)
        if ensure_2d:
            if array.ndim == 0:
                'kept: error check, not executed in discovery (array.ndim == 0)'
                raise ValueError('Expected 2D array, got scalar array instead:\narray={}.\nReshape your data either using array.reshape(-1, 1) if your data has a single feature or array.reshape(1, -1) if it contains a single sample.'.format(array))
            if array.ndim == 1:
                raise NotImplementedError('pruned: not executed (array.ndim == 1)')
        if dtype_numeric and hasattr(array.dtype, 'kind') and (array.dtype.kind in 'USV'):
            "kept: error check, not executed in discovery (dtype_numeric and hasattr(array.dtype, 'kind') and (array.dtype.kind in 'USV'))"
            raise ValueError("dtype='numeric' is not compatible with arrays of bytes/strings.Convert your data to numeric values explicitly instead.")
        if not allow_nd and array.ndim >= 3:
            'kept: error check, not executed in discovery (not allow_nd and array.ndim >= 3)'
            raise ValueError(f'Found array with dim {array.ndim}, while dim <= 2 is required{context}.')
        if ensure_all_finite:
            _assert_all_finite(array, input_name=input_name, estimator_name=estimator_name, allow_nan=ensure_all_finite == 'allow-nan')
        if copy:
            raise NotImplementedError('pruned: not executed (copy)')
    if ensure_min_samples > 0:
        n_samples = _num_samples(array)
        if n_samples < ensure_min_samples:
            'kept: error check, not executed in discovery (n_samples < ensure_min_samples)'
            raise ValueError('Found array with %d sample(s) (shape=%s) while a minimum of %d is required%s.' % (n_samples, array.shape, ensure_min_samples, context))
    if ensure_min_features > 0 and array.ndim == 2:
        n_features = array.shape[1]
        if n_features < ensure_min_features:
            'kept: error check, not executed in discovery (n_features < ensure_min_features)'
            raise ValueError('Found array with %d feature(s) (shape=%s) while a minimum of %d is required%s.' % (n_features, array.shape, ensure_min_features, context))
    if ensure_non_negative:
        raise NotImplementedError('pruned: not executed (ensure_non_negative)')
    if force_writeable:
        raise NotImplementedError('pruned: not executed (force_writeable)')
    return array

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
        raise NotImplementedError('pruned: not executed (not issparse(X) and (not isinstance(X, np.ndarray)))')
    if Y is None:
        raise NotImplementedError('pruned: not executed (Y is None)')
    elif not issparse(Y) and (not isinstance(Y, np.ndarray)):
        raise NotImplementedError('pruned: not executed (not issparse(Y) and (not isinstance(Y, np.ndarray)))')
    else:
        Y_dtype = Y.dtype
    if X.dtype == Y_dtype == np.float32:
        raise NotImplementedError('pruned: not executed (X.dtype == Y_dtype == np.float32)')
    else:
        dtype = float
    return (X, Y, dtype)

def _find_floating_dtype_allow_sparse(X, Y, xp=None):
    if any([issparse(X), issparse(Y)]) or _is_numpy_namespace(xp):
        X, Y, dtype_float = _return_float_dtype(X, Y)
    else:
        raise NotImplementedError('pruned: not executed (not (any([issparse(X), issparse(Y)]) or _is_numpy_namespace(xp)))')
    return (X, Y, dtype_float)

def check_pairwise_arrays(X, Y, *, precomputed=False, dtype='infer_float', accept_sparse='csr', ensure_all_finite=True, ensure_2d=True, copy=False):
    xp, _ = get_namespace(X, Y)
    X, Y, dtype_float = _find_floating_dtype_allow_sparse(X, Y, xp=xp)
    estimator = 'check_pairwise_arrays'
    if dtype == 'infer_float':
        dtype = dtype_float
    if Y is X or Y is None:
        raise NotImplementedError('pruned: not executed (Y is X or Y is None)')
    else:
        X = check_array(X, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
        Y = check_array(Y, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
    if precomputed:
        raise NotImplementedError('pruned: not executed (precomputed)')
    elif ensure_2d and X.shape[1] != Y.shape[1]:
        'kept: error check, not executed in discovery (ensure_2d and X.shape[1] != Y.shape[1])'
        raise ValueError('Incompatible dimension for X and Y matrices: X.shape[1] == %d while Y.shape[1] == %d' % (X.shape[1], Y.shape[1]))
    return (X, Y)

def euclidean_distances(X, Y=None, *, Y_norm_squared=None, squared=False, X_norm_squared=None):
    xp, _ = get_namespace(X, Y)
    X, Y = check_pairwise_arrays(X, Y)
    if X_norm_squared is not None:
        raise NotImplementedError('pruned: not executed (X_norm_squared is not None)')
    if Y_norm_squared is not None:
        raise NotImplementedError('pruned: not executed (Y_norm_squared is not None)')
    return _euclidean_distances(X, Y, X_norm_squared, Y_norm_squared, squared)

def _euclidean_distances(X, Y, X_norm_squared=None, Y_norm_squared=None, squared=False):
    xp, _, device_ = get_namespace_and_device(X, Y)
    if X_norm_squared is not None and X_norm_squared.dtype != xp.float32:
        raise NotImplementedError('pruned: not executed (X_norm_squared is not None and X_norm_squared.dtype != xp.float32)')
    elif X.dtype != xp.float32:
        XX = row_norms(X, squared=True)[:, None]
    else:
        raise NotImplementedError('pruned: not executed (not (X.dtype != xp.float32))')
    if Y is X:
        raise NotImplementedError('pruned: not executed (Y is X)')
    elif Y_norm_squared is not None and Y_norm_squared.dtype != xp.float32:
        raise NotImplementedError('pruned: not executed (Y_norm_squared is not None and Y_norm_squared.dtype != xp.float32)')
    elif Y.dtype != xp.float32:
        YY = row_norms(Y, squared=True)[None, :]
    else:
        raise NotImplementedError('pruned: not executed (not (Y.dtype != xp.float32))')
    if X.dtype == xp.float32 or Y.dtype == xp.float32:
        raise NotImplementedError('pruned: not executed (X.dtype == xp.float32 or Y.dtype == xp.float32)')
    else:
        distances = -2 * safe_sparse_dot(X, Y.T, dense_output=True)
        distances += XX
        distances += YY
    xp_zero = xp.asarray(0, device=device_, dtype=distances.dtype)
    distances = _modify_in_place_if_numpy(xp, xp.maximum, distances, xp_zero, out=distances)
    if X is Y:
        raise NotImplementedError('pruned: not executed (X is Y)')
    if squared:
        raise NotImplementedError('pruned: not executed (squared)')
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
            processed_kinds.update(sctypes['int'] + sctypes['uint'])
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

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        'kept: error check, not executed in discovery (isinstance(a, _gentype))'
        raise TypeError('Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

# ===== module sklearn.utils.extmath
import numpy as np
from scipy import sparse
from sklearn.utils._array_api import _is_numpy_namespace, get_namespace

def row_norms(X, squared=False):
    if sparse.issparse(X):
        raise NotImplementedError('pruned: not executed (sparse.issparse(X))')
    else:
        xp, _ = get_namespace(X)
        if _is_numpy_namespace(xp):
            X = np.asarray(X)
            norms = np.einsum('ij,ij->i', X, X)
            norms = xp.asarray(norms)
        else:
            raise NotImplementedError('pruned: not executed (not (_is_numpy_namespace(xp)))')
        if not squared:
            raise NotImplementedError('pruned: not executed (not squared)')
    return norms

def safe_sparse_dot(a, b, *, dense_output=False):
    xp, _ = get_namespace(a, b)
    if a.ndim > 2 or b.ndim > 2:
        raise NotImplementedError('pruned: not executed (a.ndim > 2 or b.ndim > 2)')
    elif dense_output and a.ndim == 2 and (b.ndim == 2) and (sparse.issparse(a) and a.format in ('csc', 'csr')) and (sparse.issparse(b) and b.format in ('csc', 'csr')) and (a.dtype in (np.float32, np.float64)) and (b.dtype in (np.float32, np.float64)):
        raise NotImplementedError("pruned: not executed (dense_output and a.ndim == 2 and (b.ndim == 2) and (sparse.issparse(a) and a.format in ('csc', 'csr')) and (sparse.isspa)")
    else:
        ret = a @ b
    if sparse.issparse(a) and sparse.issparse(b) and dense_output and hasattr(ret, 'toarray'):
        raise NotImplementedError("pruned: not executed (sparse.issparse(a) and sparse.issparse(b) and dense_output and hasattr(ret, 'toarray'))")
    return ret

# ===== module numpy._core.einsumfunc
from numpy._core.multiarray import c_einsum

def einsum(*operands, out=None, optimize=False, **kwargs):
    specified_out = out is not None
    if optimize is False:
        if specified_out:
            raise NotImplementedError('pruned: not executed (specified_out)')
        return c_einsum(*operands, **kwargs)
    raise NotImplementedError('pruned: not executed (not (optimize is False))')

# ===== Functions called only from kept branches (never ran in discovery; whole)
# sklearn.utils.validation._assert_all_finite_element_wise
def _assert_all_finite_element_wise(X, *, xp, allow_nan, msg_dtype=None, estimator_name=None, input_name=''):
    use_cython = xp is np and X.data.contiguous and (X.dtype.type in {np.float32, np.float64})
    if use_cython:
        out = cy_isfinite(X.reshape(-1), allow_nan=allow_nan)
        has_nan_error = False if allow_nan else out == FiniteStatus.has_nan
        has_inf = out == FiniteStatus.has_infinite
    else:
        has_inf = xp.any(xp.isinf(X))
        has_nan_error = False if allow_nan else xp.any(xp.isnan(X))
    if has_inf or has_nan_error:
        if has_nan_error:
            type_err = 'NaN'
        else:
            msg_dtype = msg_dtype if msg_dtype is not None else X.dtype
            type_err = f'infinity or a value too large for {msg_dtype!r}'
        padded_input_name = input_name + ' ' if input_name else ''
        msg_err = f'Input {padded_input_name}contains {type_err}.'
        if estimator_name and input_name == 'X' and has_nan_error:
            msg_err += f'\n{estimator_name} does not accept missing values encoded as NaN natively. For supervised learning, you might want to consider sklearn.ensemble.HistGradientBoostingClassifier and Regressor which accept missing values encoded as NaNs natively. Alternatively, it is possible to preprocess the data, for instance by using an imputer transformer in a pipeline or drop samples with missing values. See https://scikit-learn.org/stable/modules/impute.html You can find a list of all estimators that handle NaN values at the following page: https://scikit-learn.org/stable/modules/impute.html#estimators-that-handle-nan-values'
        raise ValueError(msg_err)

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.einsumfunc._einsum_dispatcher, numpy._core.fromnumeric._sum_dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._modify_in_place_if_numpy, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data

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