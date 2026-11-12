Translate the computation `run(X, init, max_iter, tol)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. Functions listed as left out are configuration or input-validation helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

def run(X, init, max_iter, tol):
    with threadpool_limits(limits=1, user_api='openmp'):
        model = KMeans(n_clusters=len(init), init=init, n_init=1, max_iter=int(max_iter), tol=float(tol)).fit(X)
    return (model.labels_, model.cluster_centers_, model.inertia_, model.n_iter_)

# ===== module sklearn.cluster._kmeans
import warnings
from abc import ABC
import numpy as np
import scipy.sparse as sp
from sklearn.base import BaseEstimator, ClassNamePrefixFeaturesOutMixin, ClusterMixin, TransformerMixin
from sklearn.cluster._k_means_common import CHUNK_SIZE, _inertia_dense, _is_same_clustering
from sklearn.cluster._k_means_lloyd import lloyd_iter_chunked_dense
from sklearn.exceptions import ConvergenceWarning
from sklearn.utils import check_array, check_random_state
from sklearn.utils._openmp_helpers import _openmp_effective_n_threads
from sklearn.utils.extmath import row_norms
from sklearn.utils.parallel import _get_threadpool_controller
from sklearn.utils.validation import _check_sample_weight, _is_arraylike_not_scalar, validate_data

def _tolerance(X, tol):
    if tol == 0:
        return 0
    if sp.issparse(X):
        raise NotImplementedError('pruned: not executed (sp.issparse(X))')
    else:
        variances = np.var(X, axis=0)
    return np.mean(variances) * tol

def _kmeans_single_lloyd(X, sample_weight, centers_init, max_iter=300, verbose=False, tol=0.0001, n_threads=1):
    n_clusters = centers_init.shape[0]
    centers = centers_init
    centers_new = np.zeros_like(centers)
    labels = np.full(X.shape[0], -1, dtype=np.int32)
    labels_old = labels.copy()
    weight_in_clusters = np.zeros(n_clusters, dtype=X.dtype)
    center_shift = np.zeros(n_clusters, dtype=X.dtype)
    if sp.issparse(X):
        raise NotImplementedError('pruned: not executed (sp.issparse(X))')
    else:
        lloyd_iter = lloyd_iter_chunked_dense
        _inertia = _inertia_dense
    strict_convergence = False
    for i in range(max_iter):
        lloyd_iter(X, sample_weight, centers, centers_new, weight_in_clusters, labels, center_shift, n_threads)
        if verbose:
            raise NotImplementedError('pruned: not executed (verbose)')
        centers, centers_new = (centers_new, centers)
        if np.array_equal(labels, labels_old):
            if verbose:
                raise NotImplementedError('pruned: not executed (verbose)')
            strict_convergence = True
            break
        else:
            center_shift_tot = (center_shift ** 2).sum()
            if center_shift_tot <= tol:
                if verbose:
                    raise NotImplementedError('pruned: not executed (verbose)')
                break
        labels_old[:] = labels
    if not strict_convergence:
        lloyd_iter(X, sample_weight, centers, centers, weight_in_clusters, labels, center_shift, n_threads, update_centers=False)
    inertia = _inertia(X, sample_weight, centers, labels, n_threads)
    return (labels, inertia, centers, i + 1)

class _BaseKMeans(ClassNamePrefixFeaturesOutMixin, TransformerMixin, ClusterMixin, BaseEstimator, ABC):

    def __init__(self, n_clusters, *, init, n_init, max_iter, tol, verbose, random_state):
        self.n_clusters = n_clusters
        self.init = init
        self.max_iter = max_iter
        self.tol = tol
        self.n_init = n_init
        self.verbose = verbose
        self.random_state = random_state

    def _check_params_vs_input(self, X, default_n_init=None):
        if X.shape[0] < self.n_clusters:
            'kept: not executed in discovery, condition depends on data (X.shape[0] < self.n_clusters)'
            raise ValueError(f'n_samples={X.shape[0]} should be >= n_clusters={self.n_clusters}.')
        self._tol = _tolerance(X, self.tol)
        if self.n_init == 'auto':
            raise NotImplementedError("pruned: not executed (self.n_init == 'auto')")
        else:
            self._n_init = self.n_init
        if _is_arraylike_not_scalar(self.init) and self._n_init != 1:
            'kept: not executed in discovery, condition depends on data (_is_arraylike_not_scalar(self.init) and self._n_init != 1)'
            warnings.warn(f'Explicit initial center position passed: performing only one init in {self.__class__.__name__} instead of n_init={self._n_init}.', RuntimeWarning, stacklevel=2)
            self._n_init = 1

    def _check_mkl_vcomp(self, X, n_samples):
        if sp.issparse(X):
            raise NotImplementedError('pruned: not executed (sp.issparse(X))')
        n_active_threads = int(np.ceil(n_samples / CHUNK_SIZE))
        if n_active_threads < self._n_threads:
            'kept: not executed in discovery, condition depends on data (n_active_threads < self._n_threads)'
            modules = _get_threadpool_controller().info()
            has_vcomp = 'vcomp' in [module['prefix'] for module in modules]
            has_mkl = ('mkl', 'intel') in [(module['internal_api'], module.get('threading_layer', None)) for module in modules]
            if has_vcomp and has_mkl:
                self._warn_mkl_vcomp(n_active_threads)

    def _validate_center_shape(self, X, centers, n_centroids=None):
        if n_centroids is None:
            n_centroids = self.n_clusters
        if centers.shape[0] != n_centroids:
            'kept: not executed in discovery, condition depends on data (centers.shape[0] != n_centroids)'
            raise ValueError(f'The shape of the initial centers {centers.shape} does not match the number of clusters {n_centroids}.')
        if centers.shape[1] != X.shape[1]:
            'kept: not executed in discovery, condition depends on data (centers.shape[1] != X.shape[1])'
            raise ValueError(f'The shape of the initial centers {centers.shape} does not match the number of features of the data {X.shape[1]}.')

    def _init_centroids(self, X, x_squared_norms, init, random_state, sample_weight, init_size=None, n_centroids=None):
        n_samples = X.shape[0]
        n_clusters = self.n_clusters if n_centroids is None else n_centroids
        if init_size is not None and init_size < n_samples:
            raise NotImplementedError('pruned: not executed (init_size is not None and init_size < n_samples)')
        if isinstance(init, str) and init == 'k-means++':
            raise NotImplementedError("pruned: not executed (isinstance(init, str) and init == 'k-means++')")
        elif isinstance(init, str) and init == 'random':
            raise NotImplementedError("pruned: not executed (isinstance(init, str) and init == 'random')")
        elif _is_arraylike_not_scalar(self.init):
            centers = init
        else:
            raise NotImplementedError('pruned: not executed (not (_is_arraylike_not_scalar(self.init)))')
        if sp.issparse(centers):
            raise NotImplementedError('pruned: not executed (sp.issparse(centers))')
        return centers

class KMeans(_BaseKMeans):

    def __init__(self, n_clusters=8, *, init='k-means++', n_init='auto', max_iter=300, tol=0.0001, verbose=0, random_state=None, copy_x=True, algorithm='lloyd'):
        super().__init__(n_clusters=n_clusters, init=init, n_init=n_init, max_iter=max_iter, tol=tol, verbose=verbose, random_state=random_state)
        self.copy_x = copy_x
        self.algorithm = algorithm

    def _check_params_vs_input(self, X):
        super()._check_params_vs_input(X, default_n_init=10)
        self._algorithm = self.algorithm
        if self._algorithm == 'elkan' and self.n_clusters == 1:
            raise NotImplementedError("pruned: not executed (self._algorithm == 'elkan' and self.n_clusters == 1)")

    def fit(self, X, y=None, sample_weight=None):
        X = validate_data(self, X, accept_sparse='csr', dtype=[np.float64, np.float32], order='C', copy=self.copy_x, accept_large_sparse=False)
        self._check_params_vs_input(X)
        random_state = check_random_state(self.random_state)
        sample_weight = _check_sample_weight(sample_weight, X, dtype=X.dtype)
        self._n_threads = _openmp_effective_n_threads()
        init = self.init
        init_is_array_like = _is_arraylike_not_scalar(init)
        if init_is_array_like:
            init = check_array(init, dtype=X.dtype, copy=True, order='C')
            self._validate_center_shape(X, init)
        if not sp.issparse(X):
            X_mean = X.mean(axis=0)
            X -= X_mean
            if init_is_array_like:
                init -= X_mean
        x_squared_norms = row_norms(X, squared=True)
        if self._algorithm == 'elkan':
            raise NotImplementedError("pruned: not executed (self._algorithm == 'elkan')")
        else:
            kmeans_single = _kmeans_single_lloyd
            self._check_mkl_vcomp(X, X.shape[0])
        best_inertia, best_labels = (None, None)
        for i in range(self._n_init):
            centers_init = self._init_centroids(X, x_squared_norms=x_squared_norms, init=init, random_state=random_state, sample_weight=sample_weight)
            if self.verbose:
                raise NotImplementedError('pruned: not executed (self.verbose)')
            labels, inertia, centers, n_iter_ = kmeans_single(X, sample_weight, centers_init, max_iter=self.max_iter, verbose=self.verbose, tol=self._tol, n_threads=self._n_threads)
            if best_inertia is None or (inertia < best_inertia and (not _is_same_clustering(labels, best_labels, self.n_clusters))):
                best_labels = labels
                best_centers = centers
                best_inertia = inertia
                best_n_iter = n_iter_
        if not sp.issparse(X):
            if not self.copy_x:
                raise NotImplementedError('pruned: not executed (not self.copy_x)')
            best_centers += X_mean
        distinct_clusters = len(set(best_labels))
        if distinct_clusters < self.n_clusters:
            'kept: not executed in discovery, condition depends on data (distinct_clusters < self.n_clusters)'
            warnings.warn('Number of distinct clusters ({}) found smaller than n_clusters ({}). Possibly due to duplicate points in X.'.format(distinct_clusters, self.n_clusters), ConvergenceWarning, stacklevel=2)
        self.cluster_centers_ = best_centers
        self._n_features_out = self.cluster_centers_.shape[0]
        self.labels_ = best_labels
        self.inertia_ = best_inertia
        self.n_iter_ = best_n_iter
        return self

# ===== module scipy._lib._sparse
def issparse(x):
    return isinstance(x, SparseABC)

# ===== module numpy._core.numeric
import builtins
import numbers
from . import multiarray
from .multiarray import asanyarray, asarray, dtype, empty, empty_like, zeros

def zeros_like(a, dtype=None, order='K', subok=True, shape=None, *, device=None):
    res = empty_like(a, dtype=dtype, order=order, subok=subok, shape=shape, device=device)
    z = zeros(1, dtype=res.dtype)
    multiarray.copyto(res, z, casting='unsafe')
    return res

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

def isscalar(element):
    return isinstance(element, generic) or type(element) in ScalarType or isinstance(element, numbers.Number)

def array_equal(a1, a2, equal_nan=False):
    try:
        a1, a2 = (asarray(a1), asarray(a2))
    except Exception:
        raise NotImplementedError('pruned: not executed (Exception never raised)')
    if a1.shape != a2.shape:
        'kept: not executed in discovery, condition depends on data (a1.shape != a2.shape)'
        return False
    if not equal_nan:
        return builtins.bool(asanyarray(a1 == a2).all())
    raise NotImplementedError('pruned: not executed (not (not equal_nan))')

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
from ._multiarray_umath import _array_converter
_gentype = types.GeneratorType

def _wrapit(obj, method, *args, **kwds):
    conv = _array_converter(obj)
    arr, = conv.as_arrays(subok=False)
    result = getattr(arr, method)(*args, **kwds)
    return conv.wrap(result, to_scalar=False)

def _wrapfunc(obj, method, *args, **kwds):
    bound = getattr(obj, method, None)
    if bound is None:
        return _wrapit(obj, method, *args, **kwds)
    raise NotImplementedError('pruned: not executed (not (bound is None))')

def _wrapreduction(obj, ufunc, method, axis, dtype, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        try:
            reduction = getattr(obj, method)
        except AttributeError:
            pass
        else:
            raise NotImplementedError('pruned: not executed (try else never reached)')
    return ufunc.reduce(obj, axis, dtype, out, **passkwargs)

def _wrapreduction_any_all(obj, ufunc, method, axis, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(obj) is not mu.ndarray)')
    return ufunc.reduce(obj, axis, bool, out, **passkwargs)

def argpartition(a, kth, axis=-1, kind='introselect', order=None):
    return _wrapfunc(a, 'argpartition', kth, axis=axis, kind=kind, order=order)

def argmax(a, axis=None, out=None, *, keepdims=np._NoValue):
    kwds = {'keepdims': keepdims} if keepdims is not np._NoValue else {}
    return _wrapfunc(a, 'argmax', axis=axis, out=out, **kwds)

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        raise NotImplementedError('pruned: not executed (isinstance(a, _gentype))')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

def all(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    return _wrapreduction_any_all(a, np.logical_and, 'all', axis, out, keepdims=keepdims, where=where)

def max(a, axis=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    return _wrapreduction(a, np.maximum, 'max', axis, None, out, keepdims=keepdims, initial=initial, where=where)

def mean(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is not np._NoValue)')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed (where is not np._NoValue)')
    if type(a) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(a) is not mu.ndarray)')
    return _methods._mean(a, axis=axis, dtype=dtype, out=out, **kwargs)

def var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=np._NoValue, *, where=np._NoValue, mean=np._NoValue, correction=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is not np._NoValue)')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed (where is not np._NoValue)')
    if mean is not np._NoValue:
        raise NotImplementedError('pruned: not executed (mean is not np._NoValue)')
    if correction != np._NoValue:
        'kept: not executed in discovery, condition depends on data (correction != np._NoValue)'
        if ddof != 0:
            raise ValueError("ddof and correction can't be provided simultaneously.")
        else:
            ddof = correction
    if type(a) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(a) is not mu.ndarray)')
    return _methods._var(a, axis=axis, dtype=dtype, out=out, ddof=ddof, **kwargs)

# ===== module numpy._core._methods
from numpy._core import multiarray as mu, numerictypes as nt, umath as um
from numpy._core.multiarray import asanyarray
from numpy._globals import _NoValue
bool_dt = mu.dtype('bool')
umr_sum = um.add.reduce
umr_any = um.logical_or.reduce
umr_all = um.logical_and.reduce

def _sum(a, axis=None, dtype=None, out=None, keepdims=False, initial=_NoValue, where=True):
    return umr_sum(a, axis, dtype, out, keepdims, initial, where)

def _all(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    if dtype is None:
        dtype = bool_dt
    if where is True:
        return umr_all(a, axis, dtype, out, keepdims)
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
        ret = um.true_divide(ret, rcount, out=ret, casting='unsafe', subok=False)
        if is_float16_result and out is None:
            raise NotImplementedError('pruned: not executed (is_float16_result and out is None)')
    elif hasattr(ret, 'dtype'):
        if is_float16_result:
            raise NotImplementedError('pruned: not executed (is_float16_result)')
        else:
            ret = ret.dtype.type(ret / rcount)
    else:
        raise NotImplementedError("pruned: not executed (not (hasattr(ret, 'dtype')))")
    return ret

def _var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, *, where=True, mean=None):
    arr = asanyarray(a)
    rcount = _count_reduce_items(arr, axis, keepdims=keepdims, where=where)
    if ddof >= rcount if where is True else umr_any(ddof >= rcount, axis=None):
        raise NotImplementedError('pruned: not executed (ddof >= rcount if where is True else umr_any(ddof >= rcount, axis=None))')
    if dtype is None and issubclass(arr.dtype.type, (nt.integer, nt.bool)):
        raise NotImplementedError('pruned: not executed (dtype is None and issubclass(arr.dtype.type, (nt.integer, nt.bool)))')
    if mean is not None:
        raise NotImplementedError('pruned: not executed (mean is not None)')
    else:
        arrmean = umr_sum(arr, axis, dtype, keepdims=True, where=where)
        if rcount.ndim == 0:
            div = rcount
        else:
            raise NotImplementedError('pruned: not executed (not (rcount.ndim == 0))')
        if isinstance(arrmean, mu.ndarray):
            arrmean = um.true_divide(arrmean, div, out=arrmean, casting='unsafe', subok=False)
        else:
            raise NotImplementedError('pruned: not executed (not (isinstance(arrmean, mu.ndarray)))')
    x = um.subtract(arr, arrmean, out=...)
    if issubclass(arr.dtype.type, (nt.floating, nt.integer)):
        x = um.square(x, out=x)
    else:
        raise NotImplementedError('pruned: not executed (not (issubclass(arr.dtype.type, (nt.floating, nt.integer))))')
    ret = umr_sum(x, axis, dtype, out, keepdims=keepdims, where=where)
    rcount = um.maximum(rcount - ddof, 0)
    if isinstance(ret, mu.ndarray):
        ret = um.true_divide(ret, rcount, out=ret, casting='unsafe', subok=False)
    else:
        raise NotImplementedError('pruned: not executed (not (isinstance(ret, mu.ndarray)))')
    return ret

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

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.einsumfunc._einsum_dispatcher, numpy._core.fromnumeric._all_dispatcher, numpy._core.fromnumeric._argmax_dispatcher, numpy._core.fromnumeric._argpartition_dispatcher, numpy._core.fromnumeric._max_dispatcher, numpy._core.fromnumeric._mean_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.fromnumeric._var_dispatcher, numpy._core.multiarray.copyto, numpy._core.multiarray.empty_like, numpy._core.multiarray.may_share_memory, numpy._core.multiarray.where, numpy._core.numeric._array_equal_dispatcher, numpy._core.numeric._zeros_like_dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.base.BaseEstimator.__sklearn_tags__, sklearn.base.BaseEstimator._get_param_names, sklearn.base.BaseEstimator._validate_params, sklearn.base.BaseEstimator.get_params, sklearn.base.ClusterMixin.__sklearn_tags__, sklearn.base.TransformerMixin.__sklearn_tags__, sklearn.base._fit_context, sklearn.callback._callback_support.callback_management_context, sklearn.cluster._kmeans._BaseKMeans.__sklearn_tags__, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases.ones, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._max_precision_float_dtype, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._param_validation.Interval.__contains__, sklearn.utils._param_validation.Interval.__init__, sklearn.utils._param_validation.Interval._check_params, sklearn.utils._param_validation.Interval.is_satisfied_by, sklearn.utils._param_validation.Options.is_satisfied_by, sklearn.utils._param_validation._ArrayLikes.is_satisfied_by, sklearn.utils._param_validation._Booleans.__init__, sklearn.utils._param_validation._Booleans.is_satisfied_by, sklearn.utils._param_validation._Callables.is_satisfied_by, sklearn.utils._param_validation._Constraint.__init__, sklearn.utils._param_validation._InstancesOf.__init__, sklearn.utils._param_validation._InstancesOf.is_satisfied_by, sklearn.utils._param_validation._NoneConstraint.is_satisfied_by, sklearn.utils._param_validation._RandomStates.__init__, sklearn.utils._param_validation._RandomStates.is_satisfied_by, sklearn.utils._param_validation._VerboseHelper.__init__, sklearn.utils._param_validation._VerboseHelper.is_satisfied_by, sklearn.utils._param_validation.make_constraint, sklearn.utils._param_validation.validate_parameter_constraints, sklearn.utils._tags.get_tags, sklearn.utils.parallel._get_threadpool_controller, sklearn.utils.parallel._threadpool_controller_decorator, sklearn.utils.validation._assert_all_finite, sklearn.utils.validation._check_estimator_name, sklearn.utils.validation._check_feature_names, sklearn.utils.validation._check_n_features, sklearn.utils.validation._check_sample_weight, sklearn.utils.validation._ensure_no_complex_data, sklearn.utils.validation._get_feature_names, sklearn.utils.validation._is_arraylike, sklearn.utils.validation._is_arraylike_not_scalar, sklearn.utils.validation._is_extension_array_dtype, sklearn.utils.validation._num_features, sklearn.utils.validation._num_samples, sklearn.utils.validation._nw_into_df_or_series, sklearn.utils.validation.check_array, sklearn.utils.validation.check_random_state, sklearn.utils.validation.validate_data

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath._array_converter.as_arrays
#   as_arrays(/, subok=True, pyscalars="convert_if_no_array")
#   
#   Return the inputs as arrays or scalars.

# --- numpy._core._multiarray_umath._array_converter.wrap
#   wrap(arr, /, to_scalar=None)
#   
#   Call ``__array_wrap__`` on ``arr`` if ``arr`` is not the same subclass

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

# --- numpy.asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asanyarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an ndarray, but pass ndarray subclasses through.

# --- numpy.asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   asarray(a, dtype=None, order=None, *, device=None, copy=None, like=None)
#   
#   Convert the input to an array.

# --- numpy.ceil(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   ceil(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Return the ceiling of the input, element-wise.

# --- numpy.copyto(dst, src, casting='same_kind', where=True)
#   copyto(dst, src, casting='same_kind', where=True)
#   
#   Copies values from one array to another, broadcasting as necessary.

# --- numpy.divide(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   divide(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Divide arguments element-wise.

# --- numpy.empty(shape, dtype=None, order='C', *, device=None, like=None)
#   empty(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, without initializing entries.

# --- numpy.empty_like(prototype, /, dtype=None, order='K', subok=True, shape=None, *, device=None)
#   Return a new array with the same shape and type as a given array.
#   
#   Parameters

# --- numpy.lib.array_utils.normalize_axis_index
#   normalize_axis_index(axis, ndim, msg_prefix=None)
#   
#   Normalizes an axis index, `axis`, such that is a valid positive index into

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

# --- numpy.maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   maximum(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Element-wise maximum of array elements.

# --- numpy.maximum.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.ndarray.all(self, /, axis=None, out=None, keepdims=False, *, where=True)
#   a.all(axis=None, out=None, *, keepdims=<no value>, where=<no value>)
#   
#   Returns True if all elements evaluate to True.

# --- numpy.ndarray.argmax(self, /, axis=None, out=None, *, keepdims=False)
#   a.argmax(axis=None, out=None, *, keepdims=False)
#   
#   Return indices of the maximum values along the given axis.

# --- numpy.ndarray.argpartition(self, kth, /, axis=-1, kind='introselect', order=None)
#   a.argpartition(kth, axis=-1, kind='introselect', order=None)
#   
#   Returns the indices that would partition this array.

# --- numpy.ndarray.copy(self, /, order='C')
#   a.copy(order='C')
#   
#   Return a copy of the array.

# --- numpy.ndarray.mean(self, /, axis=None, dtype=None, out=None, **kwargs)
#   a.mean(axis=None, dtype=None, out=None, *, keepdims=<no value>, where=<no value>)
#   
#   Returns the average of the array elements along given axis.

# --- numpy.ndarray.sum(self, /, axis=None, dtype=None, out=None, **kwargs)
#   a.sum(axis=None, dtype=None, out=None, *, keepdims=<no value>, initial=<no value>, where=<no value>)
#   
#   Return the sum of the array elements over the given axis.

# --- numpy.square(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   square(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Return the element-wise square of the input.

# --- numpy.subtract(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   subtract(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Subtract arguments, element-wise.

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

# --- sklearn.cluster._k_means_common._is_same_clustering(labels1, labels2, n_clusters)
# Source (only the parts needed):
# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/cluster/_k_means_common.pyx

def _is_same_clustering(
    const int[::1] labels1,
    const int[::1] labels2,
    n_clusters
):
    """Check if two arrays of labels are the same up to a permutation of the labels"""
    cdef int[::1] mapping = np.full(fill_value=-1, shape=(n_clusters,), dtype=np.int32)
    cdef int i

    for i in range(labels1.shape[0]):
        if mapping[labels1[i]] == -1:
            mapping[labels1[i]] = labels2[i]
        elif mapping[labels1[i]] != labels2[i]:
            return False
    return True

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

# --- sklearn.utils._openmp_helpers._openmp_effective_n_threads(n_threads=None, only_physical_cores=True)
# Source (only the parts needed):
# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/utils/_openmp_helpers.pyx

cpdef _openmp_effective_n_threads(n_threads=None, only_physical_cores=True):
    """Determine the effective number of threads to be used for OpenMP calls

    - For ``n_threads = None``,
      - if the ``OMP_NUM_THREADS`` environment variable is set, return
        ``openmp.omp_get_max_threads()``
      - otherwise, return the minimum between ``openmp.omp_get_max_threads()``
        and the number of cpus, taking cgroups quotas into account. Cgroups
        quotas can typically be set by tools such as Docker.
      The result of ``omp_get_max_threads`` can be influenced by environment
      variable ``OMP_NUM_THREADS`` or at runtime by ``omp_set_num_threads``.

    - For ``n_threads > 0``, return this as the maximal number of threads for
      parallel OpenMP calls.

    - For ``n_threads < 0``, return the maximal number of threads minus
      ``|n_threads + 1|``. In particular ``n_threads = -1`` will use as many
      threads as there are available cores on the machine.

    - Raise a ValueError for ``n_threads = 0``.

    Passing the `only_physical_cores=False` flag makes it possible to use extra
    threads for SMT/HyperThreading logical cores. It has been empirically
    observed that using as many threads as available SMT cores can slightly
    improve the performance in some cases, but can severely degrade
    performance other times. Therefore it is recommended to use
    `only_physical_cores=True` unless an empirical study has been conducted to
    assess the impact of SMT on a case-by-case basis (using various input data
    shapes, in particular small data shapes).

    If scikit-learn is built without OpenMP support, always return 1.
    """
    if n_threads == 0:
        raise ValueError("n_threads = 0 is invalid")

    if not SKLEARN_OPENMP_PARALLELISM_ENABLED:
        # OpenMP disabled at build-time => sequential mode
        return 1

    if os.getenv("OMP_NUM_THREADS"):
        # Fall back to user provided number of threads making it possible
        # to exceed the number of cpus.
        max_n_threads = omp_get_max_threads()
    else:
        try:
            n_cpus = _CPU_COUNTS[only_physical_cores]
        except KeyError:
            n_cpus = cpu_count(only_physical_cores=only_physical_cores)
            _CPU_COUNTS[only_physical_cores] = n_cpus
        max_n_threads = min(omp_get_max_threads(), n_cpus)

    if n_threads is None:
        return max_n_threads
    elif n_threads < 0:
        return max(1, max_n_threads + n_threads + 1)

    return n_threads
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [50, 2], [150, 4], [80, 3], [120, 2], [60, 5]
- `init`: float64 (double), 2-d array, e.g. shapes [3, 2], [3, 4], [4, 3], [5, 2], [2, 5]
- `max_iter`: int64 (std::int64_t), scalar (0-d array)
- `tol`: float64 (double), scalar (0-d array)

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: int32 (std::int32_t), 1-d array, e.g. shapes [50], [150], [80], [120], [60]
- `out_1`: float64 (double), 2-d array, e.g. shapes [3, 2], [3, 4], [4, 3], [5, 2], [2, 5]
- `out_2`: float64 (double), scalar (0-d array)
- `out_3`: int64 (std::int64_t), scalar (0-d array)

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