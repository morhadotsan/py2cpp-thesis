Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. A block that starts with 'kept: error check, ...' raises an error: implement every such check that the inputs can trigger, so that the program rejects the same inputs as Python. Functions listed as left out are configuration or dispatch helpers; do not translate them.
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
    _parameter_constraints: dict = {'copy': ['boolean'], 'with_mean': ['boolean'], 'with_std': ['boolean']}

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
import functools
import inspect
from sklearn._config import config_context, get_config
from sklearn.utils._metadata_requests import _MetadataRequester, _routing_enabled
from sklearn.utils._param_validation import validate_parameter_constraints
from sklearn.utils._repr_html.base import ReprHTMLMixin, _HTMLDocumentationLinkMixin
from sklearn.utils._repr_html.estimator import estimator_html_repr
from sklearn.utils._set_output import _SetOutputMixin
from sklearn.utils.validation import _is_fitted

class BaseEstimator(ReprHTMLMixin, _HTMLDocumentationLinkMixin, _MetadataRequester):
    _html_repr = estimator_html_repr

    @classmethod
    def _get_param_names(cls):
        init = cls.__init__
        if init is object.__init__:
            raise NotImplementedError('pruned: not executed (init is object.__init__)')
        init_signature = inspect.signature(init)
        parameters = [p for p in init_signature.parameters.values() if p.name != 'self' and p.kind != p.VAR_KEYWORD]
        for p in parameters:
            if p.kind == p.VAR_POSITIONAL:
                'kept: error check, not executed in discovery (p.kind == p.VAR_POSITIONAL)'
                raise RuntimeError("scikit-learn estimators should always specify their parameters in the signature of their __init__ (no varargs). %s with constructor %s doesn't  follow this convention." % (cls, init_signature))
        return sorted([p.name for p in parameters])

    def get_params(self, deep=True):
        out = dict()
        for key in self._get_param_names():
            value = getattr(self, key)
            if deep and hasattr(value, 'get_params') and (not isinstance(value, type)):
                raise NotImplementedError("pruned: not executed (deep and hasattr(value, 'get_params') and (not isinstance(value, type)))")
            out[key] = value
        return out

    def _validate_params(self):
        validate_parameter_constraints(self._parameter_constraints, self.get_params(deep=False), caller_name=self.__class__.__name__)

class TransformerMixin(_SetOutputMixin):

    def fit_transform(self, X, y=None, **fit_params):
        if _routing_enabled():
            raise NotImplementedError('pruned: not executed (_routing_enabled())')
        if y is None:
            return self.fit(X, **fit_params).transform(X)
        else:
            raise NotImplementedError('pruned: not executed (not (y is None))')

def _fit_context(*, prefer_skip_nested_validation):

    def decorator(fit_method):

        @functools.wraps(fit_method)
        def wrapper(estimator, *args, **kwargs):
            from sklearn.callback._callback_support import callback_management_context
            global_skip_validation = get_config()['skip_parameter_validation']
            partial_fit_and_fitted = fit_method.__name__ == 'partial_fit' and _is_fitted(estimator)
            if not global_skip_validation and (not partial_fit_and_fitted):
                estimator._validate_params()
            with config_context(skip_parameter_validation=prefer_skip_nested_validation or global_skip_validation), callback_management_context(estimator):
                return fit_method(estimator, *args, **kwargs)
        raise NotImplementedError('pruned: not executed (after an exit)')
    raise NotImplementedError('pruned: not executed (after an exit)')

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
            if _is_numpy_namespace(xp):
                if np.may_share_memory(array, array_orig):
                    array = _asarray_with_order(array, dtype=dtype, order=order, copy=True, xp=xp)
            else:
                raise NotImplementedError('pruned: not executed (not (_is_numpy_namespace(xp)))')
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
        copy_params = {'order': 'K'} if not sp.issparse(array) else {}
        array_data = array.data if sp.issparse(array) else array
        flags = getattr(array_data, 'flags', None)
        if not getattr(flags, 'writeable', True):
            raise NotImplementedError("pruned: not executed (not getattr(flags, 'writeable', True))")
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
        feature_names_in = _get_feature_names(X)
        if feature_names_in is not None:
            raise NotImplementedError('pruned: not executed (feature_names_in is not None)')
        elif hasattr(estimator, 'feature_names_in_'):
            raise NotImplementedError("pruned: not executed (hasattr(estimator, 'feature_names_in_'))")
        return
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
        estimator.n_features_in_ = n_features
        return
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

# ===== module sklearn.utils._param_validation
from abc import ABC
import numpy as np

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
        raise NotImplementedError("pruned: not executed (isinstance(constraint, str) and constraint == 'array-like')")
    if isinstance(constraint, str) and constraint == 'sparse matrix':
        raise NotImplementedError("pruned: not executed (isinstance(constraint, str) and constraint == 'sparse matrix')")
    if isinstance(constraint, str) and constraint == 'random_state':
        raise NotImplementedError("pruned: not executed (isinstance(constraint, str) and constraint == 'random_state')")
    if constraint is callable:
        raise NotImplementedError('pruned: not executed (constraint is callable)')
    if constraint is None:
        raise NotImplementedError('pruned: not executed (constraint is None)')
    if isinstance(constraint, type):
        raise NotImplementedError('pruned: not executed (isinstance(constraint, type))')
    if isinstance(constraint, (Interval, StrOptions, Options, HasMethods, MissingValues)):
        raise NotImplementedError('pruned: not executed (isinstance(constraint, (Interval, StrOptions, Options, HasMethods, MissingValues)))')
    if isinstance(constraint, str) and constraint == 'boolean':
        return _Booleans()
    raise NotImplementedError("pruned: not executed (not (isinstance(constraint, str) and constraint == 'boolean'))")

class _Constraint(ABC):

    def __init__(self):
        self.hidden = False

class _InstancesOf(_Constraint):

    def __init__(self, type):
        super().__init__()
        self.type = type

    def is_satisfied_by(self, val):
        return isinstance(val, self.type)

class _Booleans(_Constraint):

    def __init__(self):
        super().__init__()
        self._constraints = [_InstancesOf(bool), _InstancesOf(np.bool_)]

    def is_satisfied_by(self, val):
        return any((c.is_satisfied_by(val) for c in self._constraints))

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
        'kept: error check, not executed in discovery (isinstance(a, _gentype))'
        raise TypeError('Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.')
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
import types
from . import numeric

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
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.fromnumeric._any_dispatcher, numpy._core.fromnumeric._max_dispatcher, numpy._core.fromnumeric._min_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.may_share_memory, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.base.BaseEstimator.__sklearn_tags__, sklearn.base.TransformerMixin.__sklearn_tags__, sklearn.callback._callback_context.CallbackContext._call_hooks, sklearn.callback._callback_context.CallbackContext._from_estimator, sklearn.callback._callback_context.CallbackContext.call_on_fit_task_begin, sklearn.callback._callback_context.CallbackContext.call_on_fit_task_end, sklearn.callback._callback_support.CallbackSupportMixin._init_callback_context, sklearn.callback._callback_support.callback_management_context, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases.finfo, sklearn.externals.array_api_compat.common._aliases.zeros, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.externals.array_api_compat.numpy._aliases.astype, sklearn.externals.array_api_compat.numpy._info.__array_namespace_info__.dtypes, sklearn.preprocessing._data.StandardScaler.__sklearn_tags__, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._max_precision_float_dtype, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._array_api.supported_float_dtypes, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._metadata_requests._routing_enabled, sklearn.utils._set_output.ContainerAdaptersManager.supported_outputs, sklearn.utils._set_output._get_output_config, sklearn.utils._set_output._wrap_data_with_container, sklearn.utils._set_output._wrap_method_output, sklearn.utils._tags.get_tags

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

# --- numpy.may_share_memory(a, b, /, max_work=0)
#   may_share_memory(a, b, /, max_work=0)
#   
#   Determine if two arrays might share memory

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