Translate the computation `run(X, centers)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. A block that starts with 'kept: error check, ...' raises an error: implement every such check that the inputs can trigger, so that the program rejects the same inputs as Python. Functions listed as left out are configuration or dispatch helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from sklearn.cluster import KMeans

def run(X, centers):
    model = KMeans(n_clusters=len(centers))
    model.cluster_centers_ = centers
    model.n_features_in_ = centers.shape[1]
    model._n_threads = 1
    return model.predict(X)

# ===== module sklearn.cluster._kmeans
from abc import ABC
from numbers import Integral, Real
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, ClusterMixin, TransformerMixin
from sklearn.cluster._k_means_common import _inertia_dense
from sklearn.cluster._k_means_lloyd import lloyd_iter_chunked_dense
from sklearn.utils._param_validation import Interval, StrOptions
from sklearn.utils.parallel import _threadpool_controller_decorator
from sklearn.utils.validation import check_is_fitted, validate_data

def _labels_inertia(X, sample_weight, centers, n_threads=1, return_inertia=True):
    n_samples = X.shape[0]
    n_clusters = centers.shape[0]
    labels = np.full(n_samples, -1, dtype=np.int32)
    center_shift = np.zeros(n_clusters, dtype=centers.dtype)
    if sp.issparse(X):
        raise NotImplementedError('pruned: not executed (sp.issparse(X))')
    else:
        _labels = lloyd_iter_chunked_dense
        _inertia = _inertia_dense
    _labels(X, sample_weight, centers, centers_new=None, weight_in_clusters=None, labels=labels, center_shift=center_shift, n_threads=n_threads, update_centers=False)
    if return_inertia:
        raise NotImplementedError('pruned: not executed (return_inertia)')
    return labels
_labels_inertia_threadpool_limit = _threadpool_controller_decorator(limits=1, user_api='blas')(_labels_inertia)

class _BaseKMeans(ClassNamePrefixFeaturesOutMixin, TransformerMixin, ClusterMixin, BaseEstimator, ABC):
    _parameter_constraints: dict = {'n_clusters': [Interval(Integral, 1, None, closed='left')], 'init': [StrOptions({'k-means++', 'random'}), callable, 'array-like'], 'n_init': [StrOptions({'auto'}), Interval(Integral, 1, None, closed='left')], 'max_iter': [Interval(Integral, 1, None, closed='left')], 'tol': [Interval(Real, 0, None, closed='left')], 'verbose': ['verbose'], 'random_state': ['random_state']}

    def __init__(self, n_clusters, *, init, n_init, max_iter, tol, verbose, random_state):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.verbose = verbose
        self.random_state = random_state

    def _check_test_data(self, X):
        X = validate_data(self, X, accept_sparse='csr', reset=False, dtype=[np.float64, np.float32], order='C', accept_large_sparse=False)
        return X

    def predict(self, X):
        check_is_fitted(self)
        X = self._check_test_data(X)
        sample_weight = np.ones(X.shape[0], dtype=X.dtype)
        labels = _labels_inertia_threadpool_limit(X, sample_weight, self.cluster_centers_, n_threads=self._n_threads, return_inertia=False)
        return labels

class KMeans(_BaseKMeans):
    _parameter_constraints: dict = {**_BaseKMeans._parameter_constraints, 'copy_x': ['boolean'], 'algorithm': [StrOptions({'lloyd', 'elkan'})]}

    def __init__(self, n_clusters=8, *, init='k-means++', n_init='auto', max_iter=300, tol=0.0001, verbose=0, random_state=None, copy_x=True, algorithm='lloyd'):
        super().__init__(n_clusters=n_clusters, init=init, n_init=n_init, max_iter=max_iter, tol=tol, verbose=verbose, random_state=random_state)
        self.copy_x = copy_x
        self.algorithm = algorithm

# ===== module sklearn.utils.validation
import numbers
import warnings
from inspect import isclass
import narwhals.stable.v2 as nw
import numpy as np
import scipy.sparse as sp
from sklearn import get_config as _get_config
from sklearn.exceptions import NotFittedError
from sklearn.utils._array_api import _asarray_with_order, _is_numpy_namespace, get_namespace
from sklearn.utils._tags import get_tags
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

def _num_features(X):
    type_ = type(X)
    if type_.__module__ == 'builtins':
        raise NotImplementedError("pruned: not executed (type_.__module__ == 'builtins')")
    else:
        type_name = f'{type_.__module__}.{type_.__qualname__}'
    message = f'Unable to find the number of features from X of type {type_name}'
    if not hasattr(X, '__len__') and (not hasattr(X, 'shape')):
        raise NotImplementedError("pruned: not executed (not hasattr(X, '__len__') and (not hasattr(X, 'shape')))")
    if hasattr(X, 'shape'):
        if not hasattr(X.shape, '__len__') or len(X.shape) <= 1:
            raise NotImplementedError("pruned: not executed (not hasattr(X.shape, '__len__') or len(X.shape) <= 1)")
        return X.shape[1]
    raise NotImplementedError("pruned: not executed (not (hasattr(X, 'shape')))")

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
            raise NotImplementedError('pruned: not executed (isinstance(estimator, str))')
        else:
            return estimator.__class__.__name__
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
        if dtype_orig is not None and dtype_orig in dtype:
            dtype = None
        else:
            raise NotImplementedError('pruned: not executed (not (dtype_orig is not None and dtype_orig in dtype))')
    if pandas_requires_conversion:
        'kept: not executed in discovery, condition depends on data (pandas_requires_conversion)'
        new_dtype = dtype_orig if dtype is None else dtype
        array = array.astype(new_dtype)
        dtype = None
    if ensure_all_finite not in (True, False, 'allow-nan'):
        "kept: error check, not executed in discovery (ensure_all_finite not in (True, False, 'allow-nan'))"
        raise ValueError(f"ensure_all_finite should be a bool or 'allow-nan'. Got {ensure_all_finite!r} instead.")
    if dtype is not None and _is_numpy_namespace(xp):
        raise NotImplementedError('pruned: not executed (dtype is not None and _is_numpy_namespace(xp))')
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

def _is_fitted(estimator, attributes=None, all_or_any=all):
    if attributes is not None:
        raise NotImplementedError('pruned: not executed (attributes is not None)')
    if hasattr(estimator, '__sklearn_is_fitted__'):
        raise NotImplementedError("pruned: not executed (hasattr(estimator, '__sklearn_is_fitted__'))")
    fitted_attrs = [v for v in vars(estimator) if v.endswith('_') and (not v.startswith('__'))]
    return len(fitted_attrs) > 0

def check_is_fitted(estimator, attributes=None, *, msg=None, all_or_any=all):
    if isclass(estimator):
        'kept: error check, not executed in discovery (isclass(estimator))'
        raise TypeError(f'{estimator} is a class, not an instance.')
    if msg is None:
        msg = "This %(name)s instance is not fitted yet. Call 'fit' with appropriate arguments before using this estimator."
    if not hasattr(estimator, 'fit'):
        "kept: error check, not executed in discovery (not hasattr(estimator, 'fit'))"
        raise TypeError(f'{estimator} is not an estimator instance.')
    tags = get_tags(estimator)
    if not tags.requires_fit and attributes is None:
        raise NotImplementedError('pruned: not executed (not tags.requires_fit and attributes is None)')
    if not _is_fitted(estimator, attributes, all_or_any):
        'kept: error check, not executed in discovery (not _is_fitted(estimator, attributes, all_or_any))'
        raise NotFittedError(msg % {'name': type(estimator).__name__})

def _get_feature_names(X):
    feature_names = None
    if nw.dependencies.is_into_dataframe(X):
        raise NotImplementedError('pruned: not executed (nw.dependencies.is_into_dataframe(X))')
    if feature_names is None or len(feature_names) == 0:
        return
    raise NotImplementedError('pruned: not executed (not (feature_names is None or len(feature_names) == 0))')

def _check_feature_names(estimator, X, *, reset):
    if reset:
        raise NotImplementedError('pruned: not executed (reset)')
    fitted_feature_names = getattr(estimator, 'feature_names_in_', None)
    X_feature_names = _get_feature_names(X)
    if fitted_feature_names is None and X_feature_names is None:
        return
    raise NotImplementedError('pruned: not executed (not (fitted_feature_names is None and X_feature_names is None))')

def _check_n_features(estimator, X, reset):
    try:
        n_features = _num_features(X)
    except TypeError as e:
        raise NotImplementedError('pruned: not executed (TypeError never raised)')
    if reset:
        raise NotImplementedError('pruned: not executed (reset)')
    if not hasattr(estimator, 'n_features_in_'):
        raise NotImplementedError("pruned: not executed (not hasattr(estimator, 'n_features_in_'))")
    if n_features != estimator.n_features_in_:
        'kept: error check, not executed in discovery (n_features != estimator.n_features_in_)'
        raise ValueError(f'X has {n_features} features, but {estimator.__class__.__name__} is expecting {estimator.n_features_in_} features as input.')

def validate_data(_estimator, /, X='no_validation', y='no_validation', reset=True, validate_separately=False, skip_check_array=False, **check_params):
    _check_feature_names(_estimator, X, reset=reset)
    tags = get_tags(_estimator)
    if y is None and tags.target_tags.required:
        'kept: error check, not executed in discovery (y is None and tags.target_tags.required)'
        raise ValueError(f'This {_estimator.__class__.__name__} estimator requires y to be passed, but the target y is None.')
    no_val_X = isinstance(X, str) and X == 'no_validation'
    no_val_y = y is None or (isinstance(y, str) and y == 'no_validation')
    if no_val_X and no_val_y:
        'kept: error check, not executed in discovery (no_val_X and no_val_y)'
        raise ValueError('Validation should be done on X, y or both.')
    default_check_params = {'estimator': _estimator}
    check_params = {**default_check_params, **check_params}
    if skip_check_array:
        raise NotImplementedError('pruned: not executed (skip_check_array)')
    elif not no_val_X and no_val_y:
        out = check_array(X, input_name='X', **check_params)
    else:
        raise NotImplementedError('pruned: not executed (not (not no_val_X and no_val_y))')
    if not no_val_X and check_params.get('ensure_2d', True):
        _check_n_features(_estimator, X, reset=reset)
    return out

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

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        'kept: error check, not executed in discovery (isinstance(a, _gentype))'
        raise TypeError('Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

# ===== module numpy._core.numeric
from . import multiarray
from .multiarray import dtype, empty

def ones(shape, dtype=None, order='C', *, device=None, like=None):
    if like is not None:
        raise NotImplementedError('pruned: not executed (like is not None)')
    a = empty(shape, dtype, order, device=device)
    multiarray.copyto(a, 1, casting='unsafe')
    return a

def full(shape, fill_value, dtype=None, order='C', *, device=None, like=None):
    if like is not None:
        raise NotImplementedError('pruned: not executed (like is not None)')
    if dtype is None:
        raise NotImplementedError('pruned: not executed (dtype is None)')
    a = empty(shape, dtype, order, device=device)
    multiarray.copyto(a, fill_value, casting='unsafe')
    return a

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
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.einsumfunc._einsum_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.copyto, sklearn._config._get_threadlocal_config, sklearn._config.get_config, sklearn.base.BaseEstimator.__sklearn_tags__, sklearn.base.ClusterMixin.__sklearn_tags__, sklearn.base.TransformerMixin.__sklearn_tags__, sklearn.cluster._kmeans._BaseKMeans.__sklearn_tags__, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api.get_namespace, sklearn.utils._tags.get_tags, sklearn.utils.parallel._get_threadpool_controller, sklearn.utils.parallel._threadpool_controller_decorator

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

# --- numpy.copyto(dst, src, casting='same_kind', where=True)
#   copyto(dst, src, casting='same_kind', where=True)
#   
#   Copies values from one array to another, broadcasting as necessary.

# --- numpy.empty(shape, dtype=None, order='C', *, device=None, like=None)
#   empty(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, without initializing entries.

# --- numpy.zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, filled with zeros.

# --- sklearn.cluster._k_means_common._inertia_dense(X, sample_weight, centers, labels, n_threads, single_label=-1)
# Source (only the parts needed):
# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/cluster/_k_means_common.pyx

cpdef floating _inertia_dense(
        const floating[:, ::1] X,           # IN
        const floating[::1] sample_weight,  # IN
        const floating[:, ::1] centers,     # IN
        const int[::1] labels,              # IN
        int n_threads,
        int single_label=-1,
):
    """Compute inertia for dense input data

    Sum of squared distance between each sample and its assigned center.

    If single_label is >= 0, the inertia is computed only for that label.
    """
    cdef:
        int n_samples = X.shape[0]
        int n_features = X.shape[1]
        int i, j

        floating sq_dist = 0.0
        floating inertia = 0.0

    for i in prange(n_samples, nogil=True, num_threads=n_threads,
                    schedule='static'):
        j = labels[i]
        if single_label < 0 or single_label == j:
            sq_dist = _euclidean_dense_dense(&X[i, 0], &centers[j, 0],
                                             n_features, True)
            inertia += sq_dist * sample_weight[i]

    return inertia

cdef floating _euclidean_dense_dense(
        const floating* a,  # IN
        const floating* b,  # IN
        int n_features,
        bint squared
) noexcept nogil:
    """Euclidean distance between a dense and b dense"""
    cdef:
        int i
        int n = n_features // 4
        int rem = n_features % 4
        floating result = 0

    # We manually unroll the loop for better cache optimization.
    for _ in range(n):
        result += (
            (a[0] - b[0]) * (a[0] - b[0]) +
            (a[1] - b[1]) * (a[1] - b[1]) +
            (a[2] - b[2]) * (a[2] - b[2]) +
            (a[3] - b[3]) * (a[3] - b[3])
        )
        a += 4
        b += 4

    for i in range(rem):
        result += (a[i] - b[i]) * (a[i] - b[i])

    return result if squared else sqrt(result)

# --- sklearn.cluster._k_means_lloyd.lloyd_iter_chunked_dense(X, sample_weight, centers_old, centers_new, weight_in_clusters, labels, center_shift, n_threads, update_centers=True)
# Source (only the parts needed):
# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/cluster/_k_means_lloyd.pyx

def lloyd_iter_chunked_dense(
        const floating[:, ::1] X,            # IN
        const floating[::1] sample_weight,   # IN
        const floating[:, ::1] centers_old,  # IN
        floating[:, ::1] centers_new,        # OUT
        floating[::1] weight_in_clusters,    # OUT
        int[::1] labels,                     # OUT
        floating[::1] center_shift,          # OUT
        int n_threads,
        bint update_centers=True):
    """Single iteration of K-means lloyd algorithm with dense input.

    Update labels and centers (inplace), for one iteration, distributed
    over data chunks.

    Parameters
    ----------
    X : ndarray of shape (n_samples, n_features), dtype=floating
        The observations to cluster.

    sample_weight : ndarray of shape (n_samples,), dtype=floating
        The weights for each observation in X.

    centers_old : ndarray of shape (n_clusters, n_features), dtype=floating
        Centers before previous iteration, placeholder for the centers after
        previous iteration.

    centers_new : ndarray of shape (n_clusters, n_features), dtype=floating
        Centers after previous iteration, placeholder for the new centers
        computed during this iteration. `centers_new` can be `None` if
        `update_centers` is False.

    weight_in_clusters : ndarray of shape (n_clusters,), dtype=floating
        Placeholder for the sums of the weights of every observation assigned
        to each center. `weight_in_clusters` can be `None` if `update_centers`
        is False.

    labels : ndarray of shape (n_samples,), dtype=int
        labels assignment.

    center_shift : ndarray of shape (n_clusters,), dtype=floating
        Distance between old and new centers.

    n_threads : int
        The number of threads to be used by openmp.

    update_centers : bool
        - If True, the labels and the new centers will be computed, i.e. runs
          the E-step and the M-step of the algorithm.
        - If False, only the labels will be computed, i.e runs the E-step of
          the algorithm. This is useful especially when calling predict on a
          fitted model.
    """
    cdef:
        int n_samples = X.shape[0]
        int n_features = X.shape[1]
        int n_clusters = centers_old.shape[0]

    if n_samples == 0:
        # An empty array was passed, do nothing and return early (before
        # attempting to compute n_chunks). This can typically happen when
        # calling the prediction function of a bisecting k-means model with a
        # large fraction of outliers.
        return

    cdef:
        # hard-coded number of samples per chunk. Appeared to be close to
        # optimal in all situations.
        int n_samples_chunk = CHUNK_SIZE if n_samples > CHUNK_SIZE else n_samples
        int n_chunks = n_samples // n_samples_chunk
        int n_samples_rem = n_samples % n_samples_chunk
        int chunk_idx
        int start, end

        int j, k

        floating[::1] centers_squared_norms = row_norms(centers_old, squared=True)

        floating *centers_new_chunk
        floating *weight_in_clusters_chunk
        floating *pairwise_distances_chunk

        omp_lock_t lock

    # count remainder chunk in total number of chunks
    n_chunks += n_samples != n_chunks * n_samples_chunk

    # number of threads should not be bigger than number of chunks
    n_threads = min(n_threads, n_chunks)

    if update_centers:
        memset(&centers_new[0, 0], 0, n_clusters * n_features * sizeof(floating))
        memset(&weight_in_clusters[0], 0, n_clusters * sizeof(floating))
        omp_init_lock(&lock)

    with nogil, parallel(num_threads=n_threads):
        # thread local buffers
        centers_new_chunk = <floating*> calloc(n_clusters * n_features, sizeof(floating))
        weight_in_clusters_chunk = <floating*> calloc(n_clusters, sizeof(floating))
        pairwise_distances_chunk = <floating*> malloc(n_samples_chunk * n_clusters * sizeof(floating))

        for chunk_idx in prange(n_chunks, schedule='static'):
            start = chunk_idx * n_samples_chunk
            if chunk_idx == n_chunks - 1 and n_samples_rem > 0:
                end = start + n_samples_rem
            else:
                end = start + n_samples_chunk

            _update_chunk_dense(
                X[start: end],
                sample_weight[start: end],
                centers_old,
                centers_squared_norms,
                labels[start: end],
                centers_new_chunk,
                weight_in_clusters_chunk,
                pairwise_distances_chunk,
                update_centers)

        # reduction from local buffers.
        if update_centers:
            # The lock is necessary to avoid race conditions when aggregating
            # info from different thread-local buffers.
            omp_set_lock(&lock)
            for j in range(n_clusters):
                weight_in_clusters[j] += weight_in_clusters_chunk[j]
                for k in range(n_features):
                    centers_new[j, k] += centers_new_chunk[j * n_features + k]

            omp_unset_lock(&lock)

        free(centers_new_chunk)
        free(weight_in_clusters_chunk)
        free(pairwise_distances_chunk)

    if update_centers:
        omp_destroy_lock(&lock)
        _relocate_empty_clusters_dense(
            X, sample_weight, centers_old, centers_new, weight_in_clusters, labels
        )

        _average_centers(centers_new, weight_in_clusters)
        _center_shift(centers_old, centers_new, center_shift)

cdef void _update_chunk_dense(
        const floating[:, ::1] X,                   # IN
        const floating[::1] sample_weight,          # IN
        const floating[:, ::1] centers_old,         # IN
        const floating[::1] centers_squared_norms,  # IN
        int[::1] labels,                            # OUT
        floating *centers_new,                      # OUT
        floating *weight_in_clusters,               # OUT
        floating *pairwise_distances,               # OUT
        bint update_centers) noexcept nogil:
    """K-means combined EM step for one dense data chunk.

    Compute the partial contribution of a single data chunk to the labels and
    centers.
    """
    cdef:
        int n_samples = labels.shape[0]
        int n_clusters = centers_old.shape[0]
        int n_features = centers_old.shape[1]

        floating sq_dist, min_sq_dist
        int i, j, k, label

    # Instead of computing the full pairwise squared distances matrix,
    # ||X - C||² = ||X||² - 2 X.C^T + ||C||², we only need to store
    # the - 2 X.C^T + ||C||² term since the argmin for a given sample only
    # depends on the centers.
    # pairwise_distances = ||C||²
    for i in range(n_samples):
        for j in range(n_clusters):
            pairwise_distances[i * n_clusters + j] = centers_squared_norms[j]

    # pairwise_distances += -2 * X.dot(C.T)
    _gemm(RowMajor, NoTrans, Trans, n_samples, n_clusters, n_features,
          -2.0, &X[0, 0], n_features, &centers_old[0, 0], n_features,
          1.0, pairwise_distances, n_clusters)

    for i in range(n_samples):
        min_sq_dist = pairwise_distances[i * n_clusters]
        label = 0
        for j in range(1, n_clusters):
            sq_dist = pairwise_distances[i * n_clusters + j]
            if sq_dist < min_sq_dist:
                min_sq_dist = sq_dist
                label = j
        labels[i] = label

        if update_centers:
            weight_in_clusters[label] += sample_weight[i]
            for k in range(n_features):
                centers_new[label * n_features + k] += X[i, k] * sample_weight[i]

# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/cluster/_k_means_common.pyx

cpdef void _relocate_empty_clusters_dense(
        const floating[:, ::1] X,            # IN
        const floating[::1] sample_weight,   # IN
        const floating[:, ::1] centers_old,  # IN
        floating[:, ::1] centers_new,        # INOUT
        floating[::1] weight_in_clusters,    # INOUT
        const int[::1] labels                # IN
):
    """Relocate centers which have no sample assigned to them."""
    cdef:
        int[::1] empty_clusters = np.where(np.equal(weight_in_clusters, 0))[0].astype(np.int32)
        int n_empty = empty_clusters.shape[0]

    if n_empty == 0:
        return

    cdef:
        int n_features = X.shape[1]

        floating[::1] distances = ((np.asarray(X) - np.asarray(centers_old)[labels])**2).sum(axis=1)
        int[::1] far_from_centers = np.argpartition(distances, -n_empty)[:-n_empty-1:-1].astype(np.int32)

        int new_cluster_id, old_cluster_id, far_idx, idx, k
        floating weight

    if np.max(distances) == 0:
        # Happens when there are more clusters than non-duplicate samples. Relocating
        # is pointless in this case.
        return

    for idx in range(n_empty):

        new_cluster_id = empty_clusters[idx]

        far_idx = far_from_centers[idx]
        weight = sample_weight[far_idx]

        old_cluster_id = labels[far_idx]

        for k in range(n_features):
            centers_new[old_cluster_id, k] -= X[far_idx, k] * weight
            centers_new[new_cluster_id, k] = X[far_idx, k] * weight

        weight_in_clusters[new_cluster_id] = weight
        weight_in_clusters[old_cluster_id] -= weight

cdef void _average_centers(
        floating[:, ::1] centers,               # INOUT
        const floating[::1] weight_in_clusters  # IN
):
    """Average new centers wrt weights."""
    cdef:
        int n_clusters = centers.shape[0]
        int n_features = centers.shape[1]
        int j, k
        floating alpha
        int argmax_weight = np.argmax(weight_in_clusters)

    for j in range(n_clusters):
        if weight_in_clusters[j] > 0:
            alpha = 1.0 / weight_in_clusters[j]
            for k in range(n_features):
                centers[j, k] *= alpha
        else:
            # For convenience, we avoid setting empty clusters at the origin but place
            # them at the location of the biggest cluster.
            for k in range(n_features):
                centers[j, k] = centers[argmax_weight, k]

cdef void _center_shift(
        const floating[:, ::1] centers_old,  # IN
        const floating[:, ::1] centers_new,  # IN
        floating[::1] center_shift           # OUT
):
    """Compute shift between old and new centers."""
    cdef:
        int n_clusters = centers_old.shape[0]
        int n_features = centers_old.shape[1]
        int j

    for j in range(n_clusters):
        center_shift[j] = _euclidean_dense_dense(
            &centers_new[j, 0], &centers_old[j, 0], n_features, False)

# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/utils/_cython_blas.pyx

cdef void _gemm(BLAS_Order order, BLAS_Trans ta, BLAS_Trans tb, int m, int n,
                int k, floating alpha, const floating *A, int lda, const floating *B,
                int ldb, floating beta, floating *C, int ldc) noexcept nogil:
    """C := alpha * op(A).op(B) + beta * C"""
    # TODO: Remove the pointer casts below once SciPy uses const-qualification.
    # See: https://github.com/scipy/scipy/issues/14262
    cdef:
        char ta_ = ta
        char tb_ = tb
        blas_int m_ = m, n_ = n, k_ = k, lda_ = lda, ldb_ = ldb, ldc_ = ldc
    if order == BLAS_Order.RowMajor:
        if floating is float:
            sgemm(&tb_, &ta_, &n_, &m_, &k_, &alpha, <float*>B,
                  &ldb_, <float*>A, &lda_, &beta, C, &ldc_)
        else:
            dgemm(&tb_, &ta_, &n_, &m_, &k_, &alpha, <double*>B,
                  &ldb_, <double*>A, &lda_, &beta, C, &ldc_)
    else:
        if floating is float:
            sgemm(&ta_, &tb_, &m_, &n_, &k_, &alpha, <float*>A,
                  &lda_, <float*>B, &ldb_, &beta, C, &ldc_)
        else:
            dgemm(&ta_, &tb_, &m_, &n_, &k_, &alpha, <double*>A,
                  &lda_, <double*>B, &ldb_, &beta, C, &ldc_)
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [50, 2], [150, 4], [80, 3], [120, 2], [60, 5]
- `centers`: float64 (double), 2-d array, e.g. shapes [3, 2], [3, 4], [4, 3], [5, 2], [2, 5]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: int32 (std::int32_t), 1-d array, e.g. shapes [50], [150], [80], [120], [60]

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