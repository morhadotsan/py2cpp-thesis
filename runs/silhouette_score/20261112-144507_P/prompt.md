Translate the computation `run(X, labels)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. A block that starts with 'kept: error check, ...' raises an error: implement every such check that the inputs can trigger, so that the program rejects the same inputs as Python. Functions listed as left out are configuration or dispatch helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from sklearn.metrics import silhouette_score

def run(X, labels):
    return silhouette_score(X, labels)

# ===== module sklearn.utils._param_validation
import functools
from abc import ABC
from inspect import signature
from numbers import Integral, Real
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
        return _RandomStates()
    if constraint is callable:
        return _Callables()
    if constraint is None:
        return _NoneConstraint()
    if isinstance(constraint, type):
        raise NotImplementedError('pruned: not executed (isinstance(constraint, type))')
    if isinstance(constraint, (Interval, StrOptions, Options, HasMethods, MissingValues)):
        return constraint
    raise NotImplementedError('pruned: not executed (not (isinstance(constraint, (Interval, StrOptions, Options, HasMethods, MissingValues))))')

def validate_params(parameter_constraints, *, prefer_skip_nested_validation):

    def decorator(func):
        raise NotImplementedError('pruned: not executed (after an exit)')

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            global_skip_validation = get_config()['skip_parameter_validation']
            if global_skip_validation:
                return func(*args, **kwargs)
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

class Options(_Constraint):

    def is_satisfied_by(self, val):
        return isinstance(val, self.type) and val in self.options

class Interval(_Constraint):

    def __init__(self, type, left, right, *, closed):
        super().__init__()
        self.type = type
        self.left = left
        self.right = right
        self.closed = closed
        self._check_params()

    def _check_params(self):
        if self.type not in (Integral, Real, RealNotInt):
            'kept: error check, not executed in discovery (self.type not in (Integral, Real, RealNotInt))'
            raise ValueError(f'type must be either numbers.Integral, numbers.Real or RealNotInt. Got {self.type} instead.')
        if self.closed not in ('left', 'right', 'both', 'neither'):
            "kept: error check, not executed in discovery (self.closed not in ('left', 'right', 'both', 'neither'))"
            raise ValueError(f"closed must be either 'left', 'right', 'both' or 'neither'. Got {self.closed} instead.")
        if self.type is Integral:
            suffix = 'for an interval over the integers.'
            if self.left is not None and (not isinstance(self.left, Integral)):
                'kept: error check, not executed in discovery (self.left is not None and (not isinstance(self.left, Integral)))'
                raise TypeError(f'Expecting left to be an int {suffix}')
            if self.right is not None and (not isinstance(self.right, Integral)):
                'kept: error check, not executed in discovery (self.right is not None and (not isinstance(self.right, Integral)))'
                raise TypeError(f'Expecting right to be an int {suffix}')
            if self.left is None and self.closed in ('left', 'both'):
                "kept: error check, not executed in discovery (self.left is None and self.closed in ('left', 'both'))"
                raise ValueError(f"left can't be None when closed == {self.closed} {suffix}")
            if self.right is None and self.closed in ('right', 'both'):
                "kept: error check, not executed in discovery (self.right is None and self.closed in ('right', 'both'))"
                raise ValueError(f"right can't be None when closed == {self.closed} {suffix}")
        else:
            raise NotImplementedError('pruned: not executed (not (self.type is Integral))')
        if self.right is not None and self.left is not None and (self.right <= self.left):
            'kept: error check, not executed in discovery (self.right is not None and self.left is not None and (self.right <= self.left))'
            raise ValueError(f"right can't be less than left. Got left={self.left} and right={self.right}")

    def is_satisfied_by(self, val):
        if not isinstance(val, self.type):
            return False
        raise NotImplementedError('pruned: not executed (not (not isinstance(val, self.type)))')

class _ArrayLikes(_Constraint):

    def is_satisfied_by(self, val):
        return _is_arraylike_not_scalar(val)

class _RandomStates(_Constraint):

    def __init__(self):
        super().__init__()
        self._constraints = [Interval(Integral, 0, 2 ** 32 - 1, closed='both'), _InstancesOf(np.random.RandomState), _NoneConstraint()]

    def is_satisfied_by(self, val):
        return any((c.is_satisfied_by(val) for c in self._constraints))

# ===== module sklearn.utils.validation
import numbers
import warnings
import narwhals.stable.v2 as nw
import numpy as np
import scipy.sparse as sp
from sklearn import get_config as _get_config
from sklearn.exceptions import DataConversionWarning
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
        return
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

def check_consistent_length(*arrays):
    lengths = [_num_samples(X) for X in arrays if X is not None]
    if len(set(lengths)) > 1:
        'kept: error check, not executed in discovery (len(set(lengths)) > 1)'
        raise ValueError('Found input variables with inconsistent numbers of samples: %r' % [int(l) for l in lengths])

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
    return None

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
        if dtype_orig is not None and (hasattr(dtype_orig, 'kind') and dtype_orig.kind == 'O' or dtype_orig == object):
            raise NotImplementedError("pruned: not executed (dtype_orig is not None and (hasattr(dtype_orig, 'kind') and dtype_orig.kind == 'O' or dtype_orig == object))")
        else:
            dtype = None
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

def check_X_y(X, y, accept_sparse=False, *, accept_large_sparse=True, dtype='numeric', order=None, copy=False, force_writeable=False, ensure_all_finite=True, ensure_2d=True, allow_nd=False, multi_output=False, ensure_min_samples=1, ensure_min_features=1, y_numeric=False, estimator=None):
    if y is None:
        raise NotImplementedError('pruned: not executed (y is None)')
    X = check_array(X, accept_sparse=accept_sparse, accept_large_sparse=accept_large_sparse, dtype=dtype, order=order, copy=copy, force_writeable=force_writeable, ensure_all_finite=ensure_all_finite, ensure_2d=ensure_2d, allow_nd=allow_nd, ensure_min_samples=ensure_min_samples, ensure_min_features=ensure_min_features, estimator=estimator, input_name='X')
    y = _check_y(y, multi_output=multi_output, y_numeric=y_numeric, estimator=estimator)
    check_consistent_length(X, y)
    return (X, y)

def _check_y(y, multi_output=False, y_numeric=False, estimator=None):
    if multi_output:
        raise NotImplementedError('pruned: not executed (multi_output)')
    else:
        estimator_name = _check_estimator_name(estimator)
        y = column_or_1d(y, warn=True)
        _assert_all_finite(y, input_name='y', estimator_name=estimator_name)
        _ensure_no_complex_data(y)
    if y_numeric and hasattr(y.dtype, 'kind') and (y.dtype.kind == 'O'):
        raise NotImplementedError("pruned: not executed (y_numeric and hasattr(y.dtype, 'kind') and (y.dtype.kind == 'O'))")
    return y

def column_or_1d(y, *, dtype=None, input_name='y', warn=False, device=None):
    xp, _ = get_namespace(y)
    y = check_array(y, ensure_2d=False, dtype=dtype, input_name=input_name, ensure_all_finite=False, ensure_min_samples=0)
    shape = y.shape
    if len(shape) == 1:
        return _asarray_with_order(xp.reshape(y, (-1,)), order='C', xp=xp, device=device)
    'kept: not executed in discovery, condition depends on data (not (len(shape) == 1))'
    if len(shape) == 2 and shape[1] == 1:
        if warn:
            warnings.warn('A column-vector y was passed when a 1d array was expected. Please change the shape of y to (n_samples, ), for example using ravel().', DataConversionWarning, stacklevel=2)
        return _asarray_with_order(xp.reshape(y, (-1,)), order='C', xp=xp, device=device)
    raise ValueError('y should be a 1d array, got an array of shape {} instead.'.format(shape))

# ===== module scipy._lib._sparse
def issparse(x):
    return isinstance(x, SparseABC)

# ===== module numpy._core.numeric
import numbers

def isscalar(element):
    return isinstance(element, generic) or type(element) in ScalarType or isinstance(element, numbers.Number)

# ===== module sklearn.metrics.cluster._unsupervised
import functools
import numpy as np
from scipy.sparse import issparse
from sklearn.metrics.pairwise import pairwise_distances_chunked
from sklearn.preprocessing import LabelEncoder
from sklearn.utils import check_X_y
from sklearn.utils._array_api import xpx

def check_number_of_labels(n_labels, n_samples):
    if not 1 < n_labels < n_samples:
        'kept: error check, not executed in discovery (not 1 < n_labels < n_samples)'
        raise ValueError('Number of labels is %d. Valid values are 2 to n_samples - 1 (inclusive)' % n_labels)

def silhouette_score(X, labels, *, metric='euclidean', sample_size=None, random_state=None, **kwds):
    if sample_size is not None:
        raise NotImplementedError('pruned: not executed (sample_size is not None)')
    return float(np.mean(silhouette_samples(X, labels, metric=metric, **kwds)))

def _silhouette_reduce(D_chunk, start, labels, label_freqs):
    n_chunk_samples = D_chunk.shape[0]
    cluster_distances = np.zeros((n_chunk_samples, len(label_freqs)), dtype=D_chunk.dtype)
    if issparse(D_chunk):
        raise NotImplementedError('pruned: not executed (issparse(D_chunk))')
    else:
        for i in range(n_chunk_samples):
            sample_weights = D_chunk[i]
            sample_labels = labels
            cluster_distances[i] += np.bincount(sample_labels, weights=sample_weights, minlength=len(label_freqs))
    end = start + n_chunk_samples
    intra_index = (np.arange(n_chunk_samples), labels[start:end])
    intra_cluster_distances = cluster_distances[intra_index]
    cluster_distances[intra_index] = np.inf
    cluster_distances /= label_freqs
    inter_cluster_distances = cluster_distances.min(axis=1)
    return (intra_cluster_distances, inter_cluster_distances)

def silhouette_samples(X, labels, *, metric='euclidean', **kwds):
    X, labels = check_X_y(X, labels, accept_sparse=['csr'])
    if metric == 'precomputed':
        raise NotImplementedError("pruned: not executed (metric == 'precomputed')")
    le = LabelEncoder()
    labels = le.fit_transform(labels)
    n_samples = len(labels)
    label_freqs = np.bincount(labels)
    check_number_of_labels(len(le.classes_), n_samples)
    kwds['metric'] = metric
    reduce_func = functools.partial(_silhouette_reduce, labels=labels, label_freqs=label_freqs)
    results = zip(*pairwise_distances_chunked(X, reduce_func=reduce_func, **kwds))
    intra_clust_dists, inter_clust_dists = results
    intra_clust_dists = np.concatenate(intra_clust_dists)
    inter_clust_dists = np.concatenate(inter_clust_dists)
    denom = (label_freqs - 1).take(labels, mode='clip')
    with np.errstate(divide='ignore', invalid='ignore'):
        intra_clust_dists /= denom
    sil_samples = inter_clust_dists - intra_clust_dists
    with np.errstate(divide='ignore', invalid='ignore'):
        sil_samples /= np.maximum(intra_clust_dists, inter_clust_dists)
    return xpx.nan_to_num(sil_samples)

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
from . import _methods, multiarray as mu
_gentype = types.GeneratorType

def _wrapfunc(obj, method, *args, **kwds):
    bound = getattr(obj, method, None)
    if bound is None:
        raise NotImplementedError('pruned: not executed (bound is None)')
    try:
        return bound(*args, **kwds)
    except TypeError:
        raise NotImplementedError('pruned: not executed (TypeError never raised)')

def _wrapreduction(obj, ufunc, method, axis, dtype, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(obj) is not mu.ndarray)')
    return ufunc.reduce(obj, axis, dtype, out, **passkwargs)

def reshape(a, /, shape, order='C', *, copy=None):
    if copy is not None:
        raise NotImplementedError('pruned: not executed (copy is not None)')
    return _wrapfunc(a, 'reshape', shape, order=order)

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        'kept: error check, not executed in discovery (isinstance(a, _gentype))'
        raise TypeError('Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

def cumsum(a, axis=None, dtype=None, out=None):
    return _wrapfunc(a, 'cumsum', axis=axis, dtype=dtype, out=out)

def mean(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is not np._NoValue)')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed (where is not np._NoValue)')
    if type(a) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(a) is not mu.ndarray)')
    return _methods._mean(a, axis=axis, dtype=dtype, out=out, **kwargs)

# ===== module sklearn.preprocessing._label
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils import column_or_1d
from sklearn.utils._encode import _unique

class LabelEncoder(TransformerMixin, BaseEstimator, auto_wrap_output_keys=None):

    def fit_transform(self, y):
        y = column_or_1d(y, warn=True)
        self.classes_, y = _unique(y, return_inverse=True)
        return y

# ===== module sklearn.utils._encode
from sklearn.utils._array_api import get_namespace
from sklearn.utils._missing import is_scalar_nan

def _unique(values, *, return_inverse=False, return_counts=False):
    if values.dtype == object:
        raise NotImplementedError('pruned: not executed (values.dtype == object)')
    return _unique_np(values, return_inverse=return_inverse, return_counts=return_counts)

def _unique_np(values, return_inverse=False, return_counts=False):
    xp, _ = get_namespace(values)
    inverse, counts = (None, None)
    if return_inverse and return_counts:
        raise NotImplementedError('pruned: not executed (return_inverse and return_counts)')
    elif return_inverse:
        uniques, inverse = xp.unique_inverse(values)
    else:
        raise NotImplementedError('pruned: not executed (not (return_inverse))')
    if uniques.size and is_scalar_nan(uniques[-1]):
        raise NotImplementedError('pruned: not executed (uniques.size and is_scalar_nan(uniques[-1]))')
    ret = (uniques,)
    if return_inverse:
        ret += (inverse,)
    if return_counts:
        raise NotImplementedError('pruned: not executed (return_counts)')
    return ret[0] if len(ret) == 1 else ret

# ===== module numpy.lib._arraysetops_impl
import numpy as np
from numpy._core._multiarray_umath import _array_converter, _unique_hash

def _unpack_tuple(x):
    if len(x) == 1:
        'kept: not executed in discovery, condition depends on data (len(x) == 1)'
        return x[0]
    else:
        return x

def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True, sorted=True):
    ar = np.asanyarray(ar)
    if axis is None or ar.ndim == 1:
        if axis is not None:
            raise NotImplementedError('pruned: not executed (axis is not None)')
        ret = _unique1d(ar, return_index, return_inverse, return_counts, equal_nan=equal_nan, inverse_shape=ar.shape, axis=None, sorted=sorted)
        return _unpack_tuple(ret)
    raise NotImplementedError('pruned: not executed (not (axis is None or ar.ndim == 1))')

def _unique1d(ar, return_index=False, return_inverse=False, return_counts=False, *, equal_nan=True, inverse_shape=None, axis=None, sorted=True):
    ar = np.asanyarray(ar).flatten()
    if len(ar.shape) != 1:
        'kept: not executed in discovery, condition depends on data (len(ar.shape) != 1)'
        ar = np.asarray(ar).flatten()
    optional_indices = return_index or return_inverse
    if not optional_indices and (not return_counts) and (not np.ma.is_masked(ar)):
        'kept: not executed in discovery, condition depends on data (not optional_indices and (not return_counts) and (not np.ma.is_masked(ar)))'
        conv = _array_converter(ar)
        ar_, = conv
        if (hash_unique := _unique_hash(ar_, equal_nan=equal_nan)) is not NotImplemented:
            if sorted:
                hash_unique.sort()
            return (conv.wrap(hash_unique),)
    if optional_indices:
        perm = ar.argsort(kind='mergesort' if return_index else 'quicksort')
        aux = ar[perm]
    else:
        raise NotImplementedError('pruned: not executed (not (optional_indices))')
    mask = np.empty(aux.shape, dtype=np.bool)
    mask[:1] = True
    if equal_nan and aux.shape[0] > 0 and (aux.dtype.kind in 'cfmM') and np.isnan(aux[-1]):
        raise NotImplementedError("pruned: not executed (equal_nan and aux.shape[0] > 0 and (aux.dtype.kind in 'cfmM') and np.isnan(aux[-1]))")
    else:
        mask[1:] = aux[1:] != aux[:-1]
    ret = (aux[mask],)
    if return_index:
        raise NotImplementedError('pruned: not executed (return_index)')
    if return_inverse:
        imask = np.cumsum(mask) - 1
        inv_idx = np.empty(mask.shape, dtype=np.intp)
        inv_idx[perm] = imask
        ret += (inv_idx.reshape(inverse_shape) if axis is None else inv_idx,)
    if return_counts:
        raise NotImplementedError('pruned: not executed (return_counts)')
    return ret

# ===== module sklearn.utils._missing
import math
import numbers

def is_scalar_nan(x):
    return not isinstance(x, numbers.Integral) and isinstance(x, numbers.Real) and math.isnan(x)

# ===== module sklearn.metrics.pairwise
import numpy as np
from joblib import effective_n_jobs
from scipy.sparse import issparse
from sklearn.utils import check_array, gen_batches
from sklearn.utils._array_api import _fill_diagonal, _is_numpy_namespace, _modify_in_place_if_numpy, get_namespace, get_namespace_and_device
from sklearn.utils._chunking import get_chunk_n_rows
from sklearn.utils.extmath import row_norms, safe_sparse_dot
from sklearn.utils.validation import _num_samples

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
        X = Y = check_array(X, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
    else:
        raise NotImplementedError('pruned: not executed (not (Y is X or Y is None))')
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
        YY = None if XX is None else XX.T
    else:
        raise NotImplementedError('pruned: not executed (not (Y is X))')
    if X.dtype == xp.float32 or Y.dtype == xp.float32:
        raise NotImplementedError('pruned: not executed (X.dtype == xp.float32 or Y.dtype == xp.float32)')
    else:
        distances = -2 * safe_sparse_dot(X, Y.T, dense_output=True)
        distances += XX
        distances += YY
    xp_zero = xp.asarray(0, device=device_, dtype=distances.dtype)
    distances = _modify_in_place_if_numpy(xp, xp.maximum, distances, xp_zero, out=distances)
    if X is Y:
        _fill_diagonal(distances, 0, xp=xp)
    if squared:
        raise NotImplementedError('pruned: not executed (squared)')
    distances = _modify_in_place_if_numpy(xp, xp.sqrt, distances, out=distances)
    return distances
PAIRWISE_DISTANCE_FUNCTIONS = {'cityblock': manhattan_distances, 'cosine': cosine_distances, 'euclidean': euclidean_distances, 'haversine': haversine_distances, 'l2': euclidean_distances, 'l1': manhattan_distances, 'manhattan': manhattan_distances, 'precomputed': None, 'nan_euclidean': nan_euclidean_distances}

def _parallel_pairwise(X, Y, func, n_jobs, **kwds):
    xp, _, device = get_namespace_and_device(X, Y)
    X, Y, dtype_float = _find_floating_dtype_allow_sparse(X, Y, xp=xp)
    if Y is None:
        raise NotImplementedError('pruned: not executed (Y is None)')
    if effective_n_jobs(n_jobs) == 1:
        return func(X, Y, **kwds)
    raise NotImplementedError('pruned: not executed (not (effective_n_jobs(n_jobs) == 1))')

def _check_chunk_size(reduced, chunk_size):
    if reduced is None:
        raise NotImplementedError('pruned: not executed (reduced is None)')
    is_tuple = isinstance(reduced, tuple)
    if not is_tuple:
        raise NotImplementedError('pruned: not executed (not is_tuple)')
    if any((isinstance(r, tuple) or not hasattr(r, '__iter__') for r in reduced)):
        "kept: error check, not executed in discovery (any((isinstance(r, tuple) or not hasattr(r, '__iter__') for r in reduced)))"
        raise TypeError('reduce_func returned %r. Expected sequence(s) of length %d.' % (reduced if is_tuple else reduced[0], chunk_size))
    if any((_num_samples(r) != chunk_size for r in reduced)):
        'kept: error check, not executed in discovery (any((_num_samples(r) != chunk_size for r in reduced)))'
        actual_size = tuple((_num_samples(r) for r in reduced))
        raise ValueError('reduce_func returned object of length %s. Expected same length as input: %d.' % (actual_size if is_tuple else actual_size[0], chunk_size))

def _precompute_metric_params(X, Y, metric=None, **kwds):
    if metric == 'seuclidean' and 'V' not in kwds:
        raise NotImplementedError("pruned: not executed (metric == 'seuclidean' and 'V' not in kwds)")
    if metric == 'mahalanobis' and 'VI' not in kwds:
        raise NotImplementedError("pruned: not executed (metric == 'mahalanobis' and 'VI' not in kwds)")
    return {}

def pairwise_distances_chunked(X, Y=None, *, reduce_func=None, metric='euclidean', n_jobs=None, working_memory=None, **kwds):
    n_samples_X = _num_samples(X)
    if metric == 'precomputed':
        raise NotImplementedError("pruned: not executed (metric == 'precomputed')")
    else:
        if Y is None:
            Y = X
        chunk_n_rows = get_chunk_n_rows(row_bytes=8 * _num_samples(Y), max_n_rows=n_samples_X, working_memory=working_memory)
        slices = gen_batches(n_samples_X, chunk_n_rows)
    params = _precompute_metric_params(X, Y, metric=metric, **kwds)
    kwds.update(**params)
    for sl in slices:
        if sl.start == 0 and sl.stop == n_samples_X:
            X_chunk = X
        else:
            'kept: not executed in discovery, condition depends on data (not (sl.start == 0 and sl.stop == n_samples_X))'
            X_chunk = X[sl]
        D_chunk = pairwise_distances(X_chunk, Y, metric=metric, n_jobs=n_jobs, **kwds)
        if (X is Y or Y is None) and PAIRWISE_DISTANCE_FUNCTIONS.get(metric, None) is euclidean_distances:
            D_chunk.flat[sl.start::_num_samples(X) + 1] = 0
        if reduce_func is not None:
            chunk_size = D_chunk.shape[0]
            D_chunk = reduce_func(D_chunk, sl.start)
            _check_chunk_size(D_chunk, chunk_size)
        yield D_chunk

def pairwise_distances(X, Y=None, metric='euclidean', *, n_jobs=None, ensure_all_finite=True, **kwds):
    if metric == 'precomputed':
        raise NotImplementedError("pruned: not executed (metric == 'precomputed')")
    elif metric in PAIRWISE_DISTANCE_FUNCTIONS:
        func = PAIRWISE_DISTANCE_FUNCTIONS[metric]
    else:
        raise NotImplementedError('pruned: not executed (not (metric in PAIRWISE_DISTANCE_FUNCTIONS))')
    return _parallel_pairwise(X, Y, func, n_jobs, **kwds)

# ===== module sklearn.utils._chunking
import warnings
import numpy as np
from sklearn._config import get_config

def gen_batches(n, batch_size, *, min_batch_size=0):
    start = 0
    for _ in range(int(n // batch_size)):
        end = start + batch_size
        if end + min_batch_size > n:
            'kept: not executed in discovery, condition depends on data (end + min_batch_size > n)'
            continue
        yield slice(start, end)
        start = end
    if start < n:
        'kept: not executed in discovery, condition depends on data (start < n)'
        yield slice(start, n)

def get_chunk_n_rows(row_bytes, *, max_n_rows=None, working_memory=None):
    if working_memory is None:
        working_memory = get_config()['working_memory']
    chunk_n_rows = int(working_memory * 2 ** 20 // row_bytes)
    if max_n_rows is not None:
        chunk_n_rows = min(chunk_n_rows, max_n_rows)
    if chunk_n_rows < 1:
        'kept: not executed in discovery, condition depends on data (chunk_n_rows < 1)'
        warnings.warn('Could not adhere to working_memory config. Currently %.0fMiB, %.0fMiB required.' % (working_memory, np.ceil(row_bytes * 2 ** (-20))))
        chunk_n_rows = 1
    return chunk_n_rows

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

# ===== module numpy.lib._index_tricks_impl
def fill_diagonal(a, val, wrap=False):
    if a.ndim < 2:
        'kept: error check, not executed in discovery (a.ndim < 2)'
        raise ValueError('array must be at least 2-d')
    end = None
    if a.ndim == 2:
        step = a.shape[1] + 1
        if not wrap:
            end = a.shape[1] * a.shape[1]
    else:
        raise NotImplementedError('pruned: not executed (not (a.ndim == 2))')
    a.flat[:end:step] = val

# ===== module numpy._core._methods
from numpy._core import multiarray as mu, numerictypes as nt, umath as um
from numpy._core.multiarray import asanyarray
from numpy._globals import _NoValue
umr_minimum = um.minimum.reduce
umr_sum = um.add.reduce
umr_any = um.logical_or.reduce

def _amin(a, axis=None, out=None, keepdims=False, initial=_NoValue, where=True):
    return umr_minimum(a, axis, None, out, keepdims, initial, where)

def _count_reduce_items(arr, axis, keepdims=False, where=True):
    if where is True:
        if axis is None:
            axis = tuple(range(arr.ndim))
        else:
            raise NotImplementedError('pruned: not executed (not (axis is None))')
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

# ===== module sklearn.externals.array_api_extra._elementwise
from ._lib import _compat
from ._lib._typing import Array, ArrayNamespace

def nan_to_num(x: Array | complex, /, *, fill_value: float=0.0, xp: ArrayNamespace | None=None) -> Array:
    if isinstance(fill_value, complex):
        'kept: error check, not executed in discovery (isinstance(fill_value, complex))'
        msg = 'Complex fill values are not supported.'
        raise TypeError(msg)
    xp = _compat.array_namespace(x) if xp is None else xp
    y = xp.asarray(x)
    if _compat.is_cupy_namespace(xp) or _compat.is_jax_namespace(xp) or _compat.is_numpy_namespace(xp) or _compat.is_torch_namespace(xp):
        return xp.nan_to_num(y, nan=fill_value)
    raise NotImplementedError('pruned: not executed (not (_compat.is_cupy_namespace(xp) or _compat.is_jax_namespace(xp) or _compat.is_numpy_namespace(xp) or _compat.is_torch)')

# ===== module numpy.lib._type_check_impl
import numpy._core.numeric as _nx
from numpy._core import getlimits
from numpy._core.numeric import isnan
from ._ufunclike_impl import isneginf, isposinf

def _getmaxmin(t):
    from numpy._core import getlimits
    f = getlimits.finfo(t)
    return (f.max, f.min)

def nan_to_num(x, copy=True, nan=0.0, posinf=None, neginf=None):
    x = _nx.array(x, subok=True, copy=copy)
    xtype = x.dtype.type
    isscalar = x.ndim == 0
    if not issubclass(xtype, _nx.inexact):
        raise NotImplementedError('pruned: not executed (not issubclass(xtype, _nx.inexact))')
    iscomplex = issubclass(xtype, _nx.complexfloating)
    dest = (x.real, x.imag) if iscomplex else (x,)
    maxf, minf = _getmaxmin(x.real.dtype)
    if posinf is not None:
        raise NotImplementedError('pruned: not executed (posinf is not None)')
    if neginf is not None:
        raise NotImplementedError('pruned: not executed (neginf is not None)')
    for d in dest:
        idx_nan = isnan(d)
        idx_posinf = isposinf(d)
        idx_neginf = isneginf(d)
        _nx.copyto(d, nan, where=idx_nan)
        _nx.copyto(d, maxf, where=idx_posinf)
        _nx.copyto(d, minf, where=idx_neginf)
    return x[()] if isscalar else x

# ===== module numpy._core.getlimits
import types

class finfo:
    _finfo_cache = {}
    __class_getitem__ = classmethod(types.GenericAlias)

    def __new__(cls, dtype):
        if dtype is None:
            'kept: error check, not executed in discovery (dtype is None)'
            raise TypeError('dtype must not be None')
        try:
            obj = cls._finfo_cache.get(dtype)
            if obj is not None:
                return obj
        except TypeError:
            raise NotImplementedError('pruned: not executed (TypeError never raised)')
        raise NotImplementedError('pruned: not executed (not (dtype is None))')

# ===== module numpy.lib._ufunclike_impl
import numpy._core.numeric as nx

def isposinf(x, out=None):
    is_inf = nx.isinf(x)
    try:
        signbit = ~nx.signbit(x)
    except TypeError as e:
        raise NotImplementedError('pruned: not executed (TypeError never raised)')
    else:
        return nx.logical_and(is_inf, signbit, out)

def isneginf(x, out=None):
    is_inf = nx.isinf(x)
    try:
        signbit = nx.signbit(x)
    except TypeError as e:
        raise NotImplementedError('pruned: not executed (TypeError never raised)')
    else:
        return nx.logical_and(is_inf, signbit, out)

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
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.einsumfunc._einsum_dispatcher, numpy._core.fromnumeric._cumsum_dispatcher, numpy._core.fromnumeric._mean_dispatcher, numpy._core.fromnumeric._reshape_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.bincount, numpy._core.multiarray.concatenate, numpy._core.multiarray.copyto, numpy.lib._arraysetops_impl._unique_dispatcher, numpy.lib._index_tricks_impl._fill_diagonal_dispatcher, numpy.lib._type_check_impl._nan_to_num_dispatcher, numpy.lib._ufunclike_impl._dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases._unique_kwargs, sklearn.externals.array_api_compat.common._aliases.reshape, sklearn.externals.array_api_compat.common._aliases.unique_inverse, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.common._helpers._cls_to_namespace, sklearn.externals.array_api_compat.common._helpers._compat_module_name, sklearn.externals.array_api_compat.common._helpers._is_jax_zero_gradient_array, sklearn.externals.array_api_compat.common._helpers._issubclass_fast, sklearn.externals.array_api_compat.common._helpers.array_namespace, sklearn.externals.array_api_compat.common._helpers.is_cupy_namespace, sklearn.externals.array_api_compat.common._helpers.is_jax_namespace, sklearn.externals.array_api_compat.common._helpers.is_numpy_namespace, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._fill_diagonal, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._modify_in_place_if_numpy, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api._validate_diagonal_args, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath._unique_hash
#   Collect unique values via a hash map.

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

# --- numpy.arange(start_or_stop, /, stop=None, step=1, *, dtype=None, device=None, like=None)
#   arange([start,] stop[, step,], dtype=None, *, device=None, like=None)
#   
#   Return evenly spaced values within a given interval.

# --- numpy.array(object, dtype=None, *, copy=True, order='K', subok=False, ndmin=0, ndmax=0, like=None)
#   array(object, dtype=None, *, copy=True, order='K', subok=False, ndmin=0,
#         ndmax=0, like=None)

# --- numpy.asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an ndarray, but pass ndarray subclasses through.

# --- numpy.asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an array.

# --- numpy.bincount(x, /, weights=None, minlength=0)
#   bincount(x, /, weights=None, minlength=0)
#   
#   Count number of occurrences of each value in array of non-negative ints.
# Source (only the parts needed):
# from https://raw.githubusercontent.com/numpy/numpy/v2.5.4/numpy/_core/src/multiarray/compiled_base.c
NPY_NO_EXPORT PyObject *
arr_bincount(PyObject *NPY_UNUSED(self), PyObject *const *args,
                            Py_ssize_t len_args, PyObject *kwnames)
{
    PyObject *list = NULL, *weight = Py_None, *mlength = NULL;
    PyArrayObject *lst = NULL, *ans = NULL, *wts = NULL;
    npy_intp *numbers, *ians, len, mx, mn, ans_size;
    npy_intp minlength = 0;
    npy_intp i;
    double *weights , *dans;

    NPY_PREPARE_ARGPARSER;
    if (npy_parse_arguments("bincount", args, len_args, kwnames,
                {"list", NULL, &list},
                {"|weights", NULL, &weight},
                {"|minlength", NULL, &mlength}) < 0) {
        return NULL;
    }

    /*
     * Accepting arbitrary lists that are cast to NPY_INTP, possibly
     * losing precision because of unsafe casts, is deprecated.  We
     * continue to use PyArray_ContiguousFromAny(list, NPY_INTP, 1, 1)
     * to convert the input during the deprecation period, but we also
     * check to see if a deprecation warning should be generated.
     * Some refactoring will be needed when the deprecation expires.
     */

    /* Check to see if we should generate a deprecation warning. */
    if (!PyArray_Check(list)) {
        /* list is not a numpy array, so convert it. */
        PyArrayObject *tmp1 = (PyArrayObject *)PyArray_FromAny(
                                                    list, NULL, 1, 1,
                                                    NPY_ARRAY_DEFAULT, NULL);
        if (tmp1 == NULL) {
            goto fail;
        }
        if (PyArray_SIZE(tmp1) > 0) {
            /* The input is not empty, so convert it to NPY_INTP. */
            int flags = NPY_ARRAY_WRITEABLE | NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS;
            if (PyArray_ISINTEGER(tmp1)) {
                flags = flags | NPY_ARRAY_FORCECAST;
            }
            PyArray_Descr* local_dtype = PyArray_DescrFromType(NPY_INTP);
            lst = (PyArrayObject *)PyArray_FromAny((PyObject *)tmp1, local_dtype, 1, 1, flags, NULL);
            Py_DECREF(tmp1);
            if (lst == NULL) {
                goto fail;
            }
        }
        else {
            /* Got an empty list. */
            Py_DECREF(tmp1);
        }
    }

    if (lst == NULL) {
        int flags = NPY_ARRAY_WRITEABLE | NPY_ARRAY_ALIGNED | NPY_ARRAY_C_CONTIGUOUS;
        if (PyArray_Check((PyObject *)list) &&
            PyArray_ISINTEGER((PyArrayObject *)list)) {
            flags = flags | NPY_ARRAY_FORCECAST;
        }
        PyArray_Descr* local_dtype = PyArray_DescrFromType(NPY_INTP);
        lst = (PyArrayObject *)PyArray_FromAny(list, local_dtype, 1, 1, flags, NULL);
        if (lst == NULL) {
            goto fail;
        }
    }
    len = PyArray_SIZE(lst);

    /*
     * This if/else if can be removed by changing the argspec above,
     */
    if (mlength == Py_None) {
        PyErr_SetString(PyExc_TypeError,
             "use 0 instead of None for minlength");
        goto fail;
    }
    else if (mlength != NULL) {
        minlength = PyArray_PyIntAsIntp(mlength);
        if (error_converting(minlength)) {
            goto fail;
        }
    }

    if (minlength < 0) {
        PyErr_SetString(PyExc_ValueError,
                        "'minlength' must not be negative");
        goto fail;
    }

    /* handle empty list */
    if (len == 0) {
        ans = (PyArrayObject *)PyArray_ZEROS(1, &minlength, NPY_INTP, 0);
        if (ans == NULL){
            goto fail;
        }
        Py_DECREF(lst);
        return (PyObject *)ans;
    }

    numbers = (npy_intp *)PyArray_DATA(lst);
    minmax(numbers, len, &mn, &mx);
    if (mn < 0) {
        PyErr_SetString(PyExc_ValueError,
                "'list' argument must have no negative elements");
        goto fail;
    }
    ans_size = mx + 1;
    if (mlength != Py_None) {
        if (ans_size < minlength) {
            ans_size = minlength;
        }
    }
    if (weight == Py_None) {
        ans = (PyArrayObject *)PyArray_ZEROS(1, &ans_size, NPY_INTP, 0);
        if (ans == NULL) {
            goto fail;
        }
        ians = (npy_intp *)PyArray_DATA(ans);
        NPY_BEGIN_ALLOW_THREADS;
        for (i = 0; i < len; i++)
            ians[numbers[i]] += 1;
        NPY_END_ALLOW_THREADS;
        Py_DECREF(lst);
    }
    else {
        wts = (PyArrayObject *)PyArray_ContiguousFromAny(
                                                weight, NPY_DOUBLE, 1, 1);
        if (wts == NULL) {
            goto fail;
        }
        weights = (double *)PyArray_DATA(wts);
        if (PyArray_SIZE(wts) != len) {
            PyErr_SetString(PyExc_ValueError,
                    "The weights and list don't have the same length.");
            goto fail;
        }
        ans = (PyArrayObject *)PyArray_ZEROS(1, &ans_size, NPY_DOUBLE, 0);
        if (ans == NULL) {
            goto fail;
        }
        dans = (double *)PyArray_DATA(ans);
        NPY_BEGIN_ALLOW_THREADS;
        for (i = 0; i < len; i++) {
            dans[numbers[i]] += weights[i];
        }
        NPY_END_ALLOW_THREADS;
        Py_DECREF(lst);
        Py_DECREF(wts);
    }
    return (PyObject *)ans;

fail:
    Py_XDECREF(lst);
    Py_XDECREF(wts);
    Py_XDECREF(ans);
    return NULL;
}

# --- numpy.ceil(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   ceil(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Return the ceiling of the input, element-wise.

# --- numpy.concatenate(arrays, /, axis=0, out=None, *, dtype=None, casting='same_kind')
#   Join a sequence of arrays along an existing axis.
#   
#   .. versionadded:: 2.0

# --- numpy.copyto(dst, src, casting='same_kind', where=True)
#   copyto(dst, src, casting='same_kind', where=True)
#   
#   Copies values from one array to another, broadcasting as necessary.

# --- numpy.empty(shape, dtype=None, order='C', *, device=None, like=None)
#   empty(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, without initializing entries.

# --- numpy.isinf(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isinf(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for positive or negative infinity.

# --- numpy.isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for NaN and return result as a boolean array.

# --- numpy.lib.array_utils.normalize_axis_index
#   normalize_axis_index(axis, ndim, msg_prefix=None)
#   
#   Normalizes an axis index, `axis`, such that is a valid positive index into

# --- numpy.logical_and(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   logical_and(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Compute the truth value of x1 AND x2 element-wise.

# --- numpy.logical_or.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise maximum of array elements.

# --- numpy.minimum.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.ndarray.argsort(self, /, axis=-1, kind=None, order=None, *, stable=None, descending=None)
#   a.argsort(axis=-1, kind=None, order=None, *, stable=None, descending=None)
#   
#   Returns the indices that would sort this array.

# --- numpy.ndarray.cumsum(self, /, axis=None, dtype=None, out=None)
#   a.cumsum(axis=None, dtype=None, out=None)
#   
#   Return the cumulative sum of the elements along the given axis.

# --- numpy.ndarray.flatten(self, /, order='C')
#   a.flatten(order='C')
#   
#   Return a copy of the array collapsed into one dimension.

# --- numpy.ndarray.min(self, /, axis=None, out=None, **kwargs)
#   a.min(axis=None, out=None, *, keepdims=<no value>, initial=<no value>, where=<no value>)
#   
#   Return the minimum along a given axis.

# --- numpy.ndarray.reshape(self, /, *shape, order='C', copy=None)
#   a.reshape(shape, /, *, order='C', copy=None)
#   a.reshape(*shape, order='C', copy=None)

# --- numpy.ndarray.take(self, indices, /, axis=None, out=None, mode='raise')
#   a.take(indices, axis=None, out=None, mode='raise')
#   
#   Return an array formed from the elements of `a` at the given indices.

# --- numpy.signbit(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   signbit(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Returns element-wise True where signbit is set (less than zero).

# --- numpy.zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, filled with zeros.
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [30, 2], [150, 4], [60, 3], [100, 2], [40, 5]
- `labels`: int64 (std::int64_t), 1-d array, e.g. shapes [30], [150], [60], [100], [40]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), scalar (0-d array)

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