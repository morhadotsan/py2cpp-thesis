Translate the computation `run(X, labels)` from the module `target` into one C++17 program.

Library functions that ran are included in full below the example's own code. Functions listed as left out are configuration or input-validation helpers; do not translate them.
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
from sklearn.utils import check_random_state, check_X_y
from sklearn.utils._array_api import xpx

def check_number_of_labels(n_labels, n_samples):
    if not 1 < n_labels < n_samples:
        raise ValueError('Number of labels is %d. Valid values are 2 to n_samples - 1 (inclusive)' % n_labels)

def silhouette_score(X, labels, *, metric='euclidean', sample_size=None, random_state=None, **kwds):
    if sample_size is not None:
        X, labels = check_X_y(X, labels, accept_sparse=['csc', 'csr'])
        random_state = check_random_state(random_state)
        indices = random_state.permutation(X.shape[0])[:sample_size]
        if metric == 'precomputed':
            X, labels = (X[indices].T[indices].T, labels[indices])
        else:
            X, labels = (X[indices], labels[indices])
    return float(np.mean(silhouette_samples(X, labels, metric=metric, **kwds)))

def _silhouette_reduce(D_chunk, start, labels, label_freqs):
    n_chunk_samples = D_chunk.shape[0]
    cluster_distances = np.zeros((n_chunk_samples, len(label_freqs)), dtype=D_chunk.dtype)
    if issparse(D_chunk):
        if D_chunk.format != 'csr':
            raise TypeError('Expected CSR matrix. Please pass sparse matrix in CSR format.')
        for i in range(n_chunk_samples):
            indptr = D_chunk.indptr
            indices = D_chunk.indices[indptr[i]:indptr[i + 1]]
            sample_weights = D_chunk.data[indptr[i]:indptr[i + 1]]
            sample_labels = np.take(labels, indices)
            cluster_distances[i] += np.bincount(sample_labels, weights=sample_weights, minlength=len(label_freqs))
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
        error_msg = ValueError('The precomputed distance matrix contains non-zero elements on the diagonal. Use np.fill_diagonal(X, 0).')
        if X.dtype.kind == 'f':
            atol = np.finfo(X.dtype).eps * 100
            if np.any(np.abs(X.diagonal()) > atol):
                raise error_msg
        elif np.any(X.diagonal() != 0):
            raise error_msg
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
from . import _methods, multiarray as mu
_gentype = types.GeneratorType

def _wrapfunc(obj, method, *args, **kwds):
    bound = getattr(obj, method, None)
    if bound is None:
        return _wrapit(obj, method, *args, **kwds)
    try:
        return bound(*args, **kwds)
    except TypeError:
        return _wrapit(obj, method, *args, **kwds)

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

def reshape(a, /, shape, order='C', *, copy=None):
    if copy is not None:
        return _wrapfunc(a, 'reshape', shape, order=order, copy=copy)
    return _wrapfunc(a, 'reshape', shape, order=order)

def sum(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, initial=np._NoValue, where=np._NoValue):
    if isinstance(a, _gentype):
        raise TypeError('Calling np.sum(generator) is deprecated. Use np.sum(np.fromiter(generator)) or the python sum builtin instead.')
    return _wrapreduction(a, np.add, 'sum', axis, dtype, out, keepdims=keepdims, initial=initial, where=where)

def cumsum(a, axis=None, dtype=None, out=None):
    return _wrapfunc(a, 'cumsum', axis=axis, dtype=dtype, out=out)

def mean(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        kwargs['keepdims'] = keepdims
    if where is not np._NoValue:
        kwargs['where'] = where
    if type(a) is not mu.ndarray:
        try:
            mean = a.mean
        except AttributeError:
            pass
        else:
            return mean(axis=axis, dtype=dtype, out=out, **kwargs)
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
        return _unique_python(values, return_inverse=return_inverse, return_counts=return_counts)
    return _unique_np(values, return_inverse=return_inverse, return_counts=return_counts)

def _unique_np(values, return_inverse=False, return_counts=False):
    xp, _ = get_namespace(values)
    inverse, counts = (None, None)
    if return_inverse and return_counts:
        uniques, _, inverse, counts = xp.unique_all(values)
    elif return_inverse:
        uniques, inverse = xp.unique_inverse(values)
    elif return_counts:
        uniques, counts = xp.unique_counts(values)
    else:
        uniques = xp.unique_values(values)
    if uniques.size and is_scalar_nan(uniques[-1]):
        nan_idx = xp.searchsorted(uniques, xp.nan)
        uniques = uniques[:nan_idx + 1]
        if return_inverse:
            inverse[inverse > nan_idx] = nan_idx
        if return_counts:
            counts[nan_idx] = xp.sum(counts[nan_idx:])
            counts = counts[:nan_idx + 1]
    ret = (uniques,)
    if return_inverse:
        ret += (inverse,)
    if return_counts:
        ret += (counts,)
    return ret[0] if len(ret) == 1 else ret

# ===== module numpy.lib._arraysetops_impl
import numpy as np
from numpy._core._multiarray_umath import _array_converter, _unique_hash
from numpy.lib.array_utils import normalize_axis_index

def _unpack_tuple(x):
    if len(x) == 1:
        return x[0]
    else:
        return x

def unique(ar, return_index=False, return_inverse=False, return_counts=False, axis=None, *, equal_nan=True, sorted=True):
    ar = np.asanyarray(ar)
    if axis is None or ar.ndim == 1:
        if axis is not None:
            normalize_axis_index(axis, ar.ndim)
        ret = _unique1d(ar, return_index, return_inverse, return_counts, equal_nan=equal_nan, inverse_shape=ar.shape, axis=None, sorted=sorted)
        return _unpack_tuple(ret)
    try:
        ar = np.moveaxis(ar, axis, 0)
    except np.exceptions.AxisError:
        raise np.exceptions.AxisError(axis, ar.ndim) from None
    inverse_shape = [1] * ar.ndim
    inverse_shape[axis] = ar.shape[0]
    orig_shape, orig_dtype = (ar.shape, ar.dtype)
    ar = ar.reshape(orig_shape[0], np.prod(orig_shape[1:], dtype=np.intp))
    ar = np.ascontiguousarray(ar)
    dtype = [(f'f{i}', ar.dtype) for i in range(ar.shape[1])]
    try:
        if ar.shape[1] > 0:
            consolidated = ar.view(dtype)
        else:
            consolidated = np.empty(len(ar), dtype=dtype)
    except TypeError as e:
        msg = 'The axis argument to unique is not supported for dtype {dt}'
        raise TypeError(msg.format(dt=ar.dtype)) from e

    def reshape_uniq(uniq):
        n = len(uniq)
        uniq = uniq.view(orig_dtype)
        uniq = uniq.reshape(n, *orig_shape[1:])
        uniq = np.moveaxis(uniq, 0, axis)
        return uniq
    output = _unique1d(consolidated, return_index, return_inverse, return_counts, equal_nan=equal_nan, inverse_shape=inverse_shape, axis=axis, sorted=sorted)
    output = (reshape_uniq(output[0]),) + output[1:]
    return _unpack_tuple(output)

def _unique1d(ar, return_index=False, return_inverse=False, return_counts=False, *, equal_nan=True, inverse_shape=None, axis=None, sorted=True):
    ar = np.asanyarray(ar).flatten()
    if len(ar.shape) != 1:
        ar = np.asarray(ar).flatten()
    optional_indices = return_index or return_inverse
    if not optional_indices and (not return_counts) and (not np.ma.is_masked(ar)):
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
        ar.sort()
        aux = ar
    mask = np.empty(aux.shape, dtype=np.bool)
    mask[:1] = True
    if equal_nan and aux.shape[0] > 0 and (aux.dtype.kind in 'cfmM') and np.isnan(aux[-1]):
        if aux.dtype.kind == 'c':
            aux_firstnan = np.searchsorted(np.isnan(aux), True, side='left')
        else:
            aux_firstnan = np.searchsorted(aux, aux[-1], side='left')
        if aux_firstnan > 0:
            mask[1:aux_firstnan] = aux[1:aux_firstnan] != aux[:aux_firstnan - 1]
        mask[aux_firstnan] = True
        mask[aux_firstnan + 1:] = False
    else:
        mask[1:] = aux[1:] != aux[:-1]
    ret = (aux[mask],)
    if return_index:
        ret += (perm[mask],)
    if return_inverse:
        imask = np.cumsum(mask) - 1
        inv_idx = np.empty(mask.shape, dtype=np.intp)
        inv_idx[perm] = imask
        ret += (inv_idx.reshape(inverse_shape) if axis is None else inv_idx,)
    if return_counts:
        idx = np.concatenate(np.nonzero(mask) + ([mask.size],))
        ret += (np.diff(idx),)
    return ret

# ===== module sklearn.utils._missing
import math
import numbers

def is_scalar_nan(x):
    return not isinstance(x, numbers.Integral) and isinstance(x, numbers.Real) and math.isnan(x)

# ===== module sklearn.metrics.pairwise
import warnings
from functools import partial
import numpy as np
from joblib import effective_n_jobs
from scipy.sparse import issparse
from scipy.spatial import distance
from sklearn.exceptions import DataConversionWarning
from sklearn.utils import check_array, gen_batches, gen_even_slices
from sklearn.utils._array_api import _fill_diagonal, _find_matching_floating_dtype, _is_numpy_namespace, _modify_in_place_if_numpy, get_namespace, get_namespace_and_device
from sklearn.utils._chunking import get_chunk_n_rows
from sklearn.utils.extmath import row_norms, safe_sparse_dot
from sklearn.utils.parallel import Parallel, delayed
from sklearn.utils.validation import _num_samples, check_non_negative

def _return_float_dtype(X, Y):
    xp, _ = get_namespace(X, Y)
    if not issparse(X) and (not isinstance(X, np.ndarray)):
        X = xp.asarray(X)
    if Y is None:
        Y_dtype = X.dtype
    elif not issparse(Y) and (not isinstance(Y, np.ndarray)):
        Y = np.asarray(Y)
        Y_dtype = Y.dtype
    else:
        Y_dtype = Y.dtype
    if X.dtype == Y_dtype == np.float32:
        dtype = np.float32
    else:
        dtype = float
    return (X, Y, dtype)

def _find_floating_dtype_allow_sparse(X, Y, xp=None):
    if any([issparse(X), issparse(Y)]) or _is_numpy_namespace(xp):
        X, Y, dtype_float = _return_float_dtype(X, Y)
    else:
        dtype_float = _find_matching_floating_dtype(X, Y, xp=xp)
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
        X = check_array(X, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
        Y = check_array(Y, accept_sparse=accept_sparse, dtype=dtype, copy=copy, ensure_all_finite=ensure_all_finite, estimator=estimator, ensure_2d=ensure_2d)
    if precomputed:
        if X.shape[1] != Y.shape[0]:
            raise ValueError('Precomputed metric requires shape (n_queries, n_indexed). Got (%d, %d) for %d indexed.' % (X.shape[0], X.shape[1], Y.shape[0]))
    elif ensure_2d and X.shape[1] != Y.shape[1]:
        raise ValueError('Incompatible dimension for X and Y matrices: X.shape[1] == %d while Y.shape[1] == %d' % (X.shape[1], Y.shape[1]))
    return (X, Y)

def euclidean_distances(X, Y=None, *, Y_norm_squared=None, squared=False, X_norm_squared=None):
    xp, _ = get_namespace(X, Y)
    X, Y = check_pairwise_arrays(X, Y)
    if X_norm_squared is not None:
        X_norm_squared = check_array(X_norm_squared, ensure_2d=False)
        original_shape = X_norm_squared.shape
        if X_norm_squared.shape == (X.shape[0],):
            X_norm_squared = xp.reshape(X_norm_squared, (-1, 1))
        if X_norm_squared.shape == (1, X.shape[0]):
            X_norm_squared = X_norm_squared.T
        if X_norm_squared.shape != (X.shape[0], 1):
            raise ValueError(f'Incompatible dimensions for X of shape {X.shape} and X_norm_squared of shape {original_shape}.')
    if Y_norm_squared is not None:
        Y_norm_squared = check_array(Y_norm_squared, ensure_2d=False)
        original_shape = Y_norm_squared.shape
        if Y_norm_squared.shape == (Y.shape[0],):
            Y_norm_squared = xp.reshape(Y_norm_squared, (1, -1))
        if Y_norm_squared.shape == (Y.shape[0], 1):
            Y_norm_squared = Y_norm_squared.T
        if Y_norm_squared.shape != (1, Y.shape[0]):
            raise ValueError(f'Incompatible dimensions for Y of shape {Y.shape} and Y_norm_squared of shape {original_shape}.')
    return _euclidean_distances(X, Y, X_norm_squared, Y_norm_squared, squared)

def _euclidean_distances(X, Y, X_norm_squared=None, Y_norm_squared=None, squared=False):
    xp, _, device_ = get_namespace_and_device(X, Y)
    if X_norm_squared is not None and X_norm_squared.dtype != xp.float32:
        XX = xp.reshape(X_norm_squared, (-1, 1))
    elif X.dtype != xp.float32:
        XX = row_norms(X, squared=True)[:, None]
    else:
        XX = None
    if Y is X:
        YY = None if XX is None else XX.T
    elif Y_norm_squared is not None and Y_norm_squared.dtype != xp.float32:
        YY = xp.reshape(Y_norm_squared, (1, -1))
    elif Y.dtype != xp.float32:
        YY = row_norms(Y, squared=True)[None, :]
    else:
        YY = None
    if X.dtype == xp.float32 or Y.dtype == xp.float32:
        distances = _euclidean_distances_upcast(X, XX, Y, YY)
    else:
        distances = -2 * safe_sparse_dot(X, Y.T, dense_output=True)
        distances += XX
        distances += YY
    xp_zero = xp.asarray(0, device=device_, dtype=distances.dtype)
    distances = _modify_in_place_if_numpy(xp, xp.maximum, distances, xp_zero, out=distances)
    if X is Y:
        _fill_diagonal(distances, 0, xp=xp)
    if squared:
        return distances
    distances = _modify_in_place_if_numpy(xp, xp.sqrt, distances, out=distances)
    return distances
PAIRWISE_DISTANCE_FUNCTIONS = {'cityblock': manhattan_distances, 'cosine': cosine_distances, 'euclidean': euclidean_distances, 'haversine': haversine_distances, 'l2': euclidean_distances, 'l1': manhattan_distances, 'manhattan': manhattan_distances, 'precomputed': None, 'nan_euclidean': nan_euclidean_distances}

def _parallel_pairwise(X, Y, func, n_jobs, **kwds):
    xp, _, device = get_namespace_and_device(X, Y)
    X, Y, dtype_float = _find_floating_dtype_allow_sparse(X, Y, xp=xp)
    if Y is None:
        Y = X
    if effective_n_jobs(n_jobs) == 1:
        return func(X, Y, **kwds)
    fd = delayed(_transposed_dist_wrapper)
    ret = xp.empty((X.shape[0], Y.shape[0]), device=device, dtype=dtype_float).T
    Parallel(backend='threading', n_jobs=n_jobs)((fd(func, ret, s, X, Y[s, ...], **{k: v[s] if k == 'Y_norm_squared' else v for k, v in kwds.items()}) for s in gen_even_slices(_num_samples(Y), effective_n_jobs(n_jobs))))
    if (X is Y or Y is None) and func is euclidean_distances:
        _fill_diagonal(ret, 0, xp=xp)
    return ret.T

def _check_chunk_size(reduced, chunk_size):
    if reduced is None:
        return
    is_tuple = isinstance(reduced, tuple)
    if not is_tuple:
        reduced = (reduced,)
    if any((isinstance(r, tuple) or not hasattr(r, '__iter__') for r in reduced)):
        raise TypeError('reduce_func returned %r. Expected sequence(s) of length %d.' % (reduced if is_tuple else reduced[0], chunk_size))
    if any((_num_samples(r) != chunk_size for r in reduced)):
        actual_size = tuple((_num_samples(r) for r in reduced))
        raise ValueError('reduce_func returned object of length %s. Expected same length as input: %d.' % (actual_size if is_tuple else actual_size[0], chunk_size))

def _precompute_metric_params(X, Y, metric=None, **kwds):
    if metric == 'seuclidean' and 'V' not in kwds:
        if X is Y:
            V = np.var(X, axis=0, ddof=1)
        else:
            raise ValueError("The 'V' parameter is required for the seuclidean metric when Y is passed.")
        return {'V': V}
    if metric == 'mahalanobis' and 'VI' not in kwds:
        if X is Y:
            VI = np.linalg.inv(np.cov(X.T)).T
        else:
            raise ValueError("The 'VI' parameter is required for the mahalanobis metric when Y is passed.")
        return {'VI': VI}
    return {}

def pairwise_distances_chunked(X, Y=None, *, reduce_func=None, metric='euclidean', n_jobs=None, working_memory=None, **kwds):
    n_samples_X = _num_samples(X)
    if metric == 'precomputed':
        slices = (slice(0, n_samples_X),)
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
        X, _ = check_pairwise_arrays(X, Y, precomputed=True, ensure_all_finite=ensure_all_finite)
        whom = '`pairwise_distances`. Precomputed distance  need to have non-negative values.'
        check_non_negative(X, whom=whom)
        return X
    elif metric in PAIRWISE_DISTANCE_FUNCTIONS:
        func = PAIRWISE_DISTANCE_FUNCTIONS[metric]
    elif callable(metric):
        func = partial(_pairwise_callable, metric=metric, ensure_all_finite=ensure_all_finite, **kwds)
    else:
        if issparse(X) or issparse(Y):
            raise TypeError('scipy distance metrics do not support sparse matrices.')
        dtype = bool if metric in PAIRWISE_BOOLEAN_FUNCTIONS else 'infer_float'
        if dtype is bool and (X.dtype != bool or (Y is not None and Y.dtype != bool)):
            msg = 'Data was converted to boolean for metric %s' % metric
            warnings.warn(msg, DataConversionWarning)
        X, Y = check_pairwise_arrays(X, Y, dtype=dtype, ensure_all_finite=ensure_all_finite)
        params = _precompute_metric_params(X, Y, metric=metric, **kwds)
        kwds.update(**params)
        if effective_n_jobs(n_jobs) == 1 and X is Y:
            return distance.squareform(distance.pdist(X, metric=metric, **kwds))
        func = partial(distance.cdist, metric=metric, **kwds)
    return _parallel_pairwise(X, Y, func, n_jobs, **kwds)
PAIRWISE_BOOLEAN_FUNCTIONS = ['dice', 'jaccard', 'rogerstanimoto', 'russellrao', 'sokalsneath', 'yule']

# ===== module sklearn.utils._chunking
import warnings
import numpy as np
from sklearn._config import get_config

def gen_batches(n, batch_size, *, min_batch_size=0):
    start = 0
    for _ in range(int(n // batch_size)):
        end = start + batch_size
        if end + min_batch_size > n:
            continue
        yield slice(start, end)
        start = end
    if start < n:
        yield slice(start, n)

def get_chunk_n_rows(row_bytes, *, max_n_rows=None, working_memory=None):
    if working_memory is None:
        working_memory = get_config()['working_memory']
    chunk_n_rows = int(working_memory * 2 ** 20 // row_bytes)
    if max_n_rows is not None:
        chunk_n_rows = min(chunk_n_rows, max_n_rows)
    if chunk_n_rows < 1:
        warnings.warn('Could not adhere to working_memory config. Currently %.0fMiB, %.0fMiB required.' % (working_memory, np.ceil(row_bytes * 2 ** (-20))))
        chunk_n_rows = 1
    return chunk_n_rows

# ===== module sklearn.utils.extmath
import numpy as np
from scipy import sparse
from sklearn.utils._array_api import _is_numpy_namespace, get_namespace
from sklearn.utils.sparsefuncs import sparse_matmul_to_dense
from sklearn.utils.sparsefuncs_fast import csr_row_norms

def row_norms(X, squared=False):
    if sparse.issparse(X):
        X = X.tocsr()
        norms = csr_row_norms(X)
        if not squared:
            norms = np.sqrt(norms)
    else:
        xp, _ = get_namespace(X)
        if _is_numpy_namespace(xp):
            X = np.asarray(X)
            norms = np.einsum('ij,ij->i', X, X)
            norms = xp.asarray(norms)
        else:
            norms = xp.sum(xp.multiply(X, X), axis=1)
        if not squared:
            norms = xp.sqrt(norms)
    return norms

def safe_sparse_dot(a, b, *, dense_output=False):
    xp, _ = get_namespace(a, b)
    if a.ndim > 2 or b.ndim > 2:
        if sparse.issparse(a):
            b_ = np.rollaxis(b, -2)
            b_2d = b_.reshape((b.shape[-2], -1))
            ret = a @ b_2d
            ret = ret.reshape(a.shape[0], *b_.shape[1:])
        elif sparse.issparse(b):
            a_2d = a.reshape(-1, a.shape[-1])
            ret = a_2d @ b
            ret = ret.reshape(*a.shape[:-1], b.shape[1])
        else:
            b_axis = -1 if b.ndim == 1 else -2
            ret = xp.tensordot(a, b, axes=[-1, b_axis])
    elif dense_output and a.ndim == 2 and (b.ndim == 2) and (sparse.issparse(a) and a.format in ('csc', 'csr')) and (sparse.issparse(b) and b.format in ('csc', 'csr')) and (a.dtype in (np.float32, np.float64)) and (b.dtype in (np.float32, np.float64)):
        return sparse_matmul_to_dense(a, b)
    else:
        ret = a @ b
    if sparse.issparse(a) and sparse.issparse(b) and dense_output and hasattr(ret, 'toarray'):
        return ret.toarray()
    return ret

# ===== module numpy._core.einsumfunc
from numpy._core.multiarray import c_einsum

def einsum(*operands, out=None, optimize=False, **kwargs):
    specified_out = out is not None
    if optimize is False:
        if specified_out:
            kwargs['out'] = out
        return c_einsum(*operands, **kwargs)
    valid_einsum_kwargs = ['dtype', 'order', 'casting']
    unknown_kwargs = [k for k in kwargs if k not in valid_einsum_kwargs]
    if len(unknown_kwargs):
        raise TypeError(f'Did not understand the following kwargs: {unknown_kwargs}')
    operands, contraction_list = einsum_path(*operands, optimize=optimize, einsum_call=True)
    for num, contraction in enumerate(contraction_list):
        inds, einsum_str, _ = contraction
        tmp_operands = [operands.pop(x) for x in inds]
        handle_out = specified_out and num + 1 == len(contraction_list)
        if handle_out:
            kwargs['out'] = out
        if len(tmp_operands) == 2:
            new_view = bmm_einsum(einsum_str, *tmp_operands, **kwargs)
        else:
            new_view = c_einsum(einsum_str, *tmp_operands, **kwargs)
        operands.append(new_view)
        del tmp_operands, new_view
    if specified_out:
        return out
    else:
        return operands[0]

# ===== module numpy.lib._index_tricks_impl
import numpy as np
from numpy.lib._function_base_impl import diff

def fill_diagonal(a, val, wrap=False):
    if a.ndim < 2:
        raise ValueError('array must be at least 2-d')
    end = None
    if a.ndim == 2:
        step = a.shape[1] + 1
        if not wrap:
            end = a.shape[1] * a.shape[1]
    else:
        if not np.all(diff(a.shape) == 0):
            raise ValueError('All dimensions of input must be of equal length')
        step = 1 + np.cumprod(a.shape[:-1]).sum()
    a.flat[:end:step] = val

# ===== module numpy._core._methods
import warnings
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
        elif not isinstance(axis, tuple):
            axis = (axis,)
        items = 1
        for ax in axis:
            items *= arr.shape[mu.normalize_axis_index(ax, arr.ndim)]
        items = nt.intp(items)
    else:
        from numpy.lib._stride_tricks_impl import broadcast_to
        items = umr_sum(broadcast_to(where, arr.shape), axis, nt.intp, None, keepdims)
    return items

def _mean(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    arr = asanyarray(a)
    is_float16_result = False
    rcount = _count_reduce_items(arr, axis, keepdims=keepdims, where=where)
    if rcount == 0 if where is True else umr_any(rcount == 0, axis=None):
        warnings.warn('Mean of empty slice', RuntimeWarning, stacklevel=2)
    if dtype is None:
        if issubclass(arr.dtype.type, (nt.integer, nt.bool)):
            dtype = mu.dtype('f8')
        elif issubclass(arr.dtype.type, nt.float16):
            dtype = mu.dtype('f4')
            is_float16_result = True
    ret = umr_sum(arr, axis, dtype, out, keepdims, where=where)
    if isinstance(ret, mu.ndarray):
        ret = um.true_divide(ret, rcount, out=ret, casting='unsafe', subok=False)
        if is_float16_result and out is None:
            ret = arr.dtype.type(ret)
    elif hasattr(ret, 'dtype'):
        if is_float16_result:
            ret = arr.dtype.type(ret / rcount)
        else:
            ret = ret.dtype.type(ret / rcount)
    else:
        ret = ret / rcount
    return ret

# ===== module sklearn.externals.array_api_extra._elementwise
from . import _agnostic
from ._lib import _compat
from ._lib._typing import Array, ArrayNamespace

def nan_to_num(x: Array | complex, /, *, fill_value: float=0.0, xp: ArrayNamespace | None=None) -> Array:
    if isinstance(fill_value, complex):
        msg = 'Complex fill values are not supported.'
        raise TypeError(msg)
    xp = _compat.array_namespace(x) if xp is None else xp
    y = xp.asarray(x)
    if _compat.is_cupy_namespace(xp) or _compat.is_jax_namespace(xp) or _compat.is_numpy_namespace(xp) or _compat.is_torch_namespace(xp):
        return xp.nan_to_num(y, nan=fill_value)
    return _agnostic._elementwise.nan_to_num(y, fill_value=fill_value, xp=xp)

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
        return x[()] if isscalar else x
    iscomplex = issubclass(xtype, _nx.complexfloating)
    dest = (x.real, x.imag) if iscomplex else (x,)
    maxf, minf = _getmaxmin(x.real.dtype)
    if posinf is not None:
        maxf = posinf
    if neginf is not None:
        minf = neginf
    for d in dest:
        idx_nan = isnan(d)
        idx_posinf = isposinf(d)
        idx_neginf = isneginf(d)
        _nx.copyto(d, nan, where=idx_nan)
        _nx.copyto(d, maxf, where=idx_posinf)
        _nx.copyto(d, minf, where=idx_neginf)
    return x[()] if isscalar else x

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

# ===== module numpy.lib._ufunclike_impl
import numpy._core.numeric as nx

def isposinf(x, out=None):
    is_inf = nx.isinf(x)
    try:
        signbit = ~nx.signbit(x)
    except TypeError as e:
        dtype = nx.asanyarray(x).dtype
        raise TypeError(f'This operation is not supported for {dtype} values because it would be ambiguous.') from e
    else:
        return nx.logical_and(is_inf, signbit, out)

def isneginf(x, out=None):
    is_inf = nx.isinf(x)
    try:
        signbit = nx.signbit(x)
    except TypeError as e:
        dtype = nx.asanyarray(x).dtype
        raise TypeError(f'This operation is not supported for {dtype} values because it would be ambiguous.') from e
    else:
        return nx.logical_and(is_inf, signbit, out)

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__enter__, numpy._core._ufunc_config.errstate.__exit__, numpy._core._ufunc_config.errstate.__init__, numpy._core.einsumfunc._einsum_dispatcher, numpy._core.fromnumeric._cumsum_dispatcher, numpy._core.fromnumeric._mean_dispatcher, numpy._core.fromnumeric._reshape_dispatcher, numpy._core.fromnumeric._sum_dispatcher, numpy._core.multiarray.bincount, numpy._core.multiarray.concatenate, numpy._core.multiarray.copyto, numpy.lib._arraysetops_impl._unique_dispatcher, numpy.lib._index_tricks_impl._fill_diagonal_dispatcher, numpy.lib._type_check_impl._nan_to_num_dispatcher, numpy.lib._ufunclike_impl._dispatcher, sklearn._config._get_threadlocal_config, sklearn._config.config_context, sklearn._config.get_config, sklearn._config.set_config, sklearn.externals.array_api_compat._internal.get_xp, sklearn.externals.array_api_compat.common._aliases._unique_kwargs, sklearn.externals.array_api_compat.common._aliases.reshape, sklearn.externals.array_api_compat.common._aliases.unique_inverse, sklearn.externals.array_api_compat.common._helpers._check_device, sklearn.externals.array_api_compat.common._helpers._cls_to_namespace, sklearn.externals.array_api_compat.common._helpers._compat_module_name, sklearn.externals.array_api_compat.common._helpers._is_jax_zero_gradient_array, sklearn.externals.array_api_compat.common._helpers._issubclass_fast, sklearn.externals.array_api_compat.common._helpers.array_namespace, sklearn.externals.array_api_compat.common._helpers.is_cupy_namespace, sklearn.externals.array_api_compat.common._helpers.is_jax_namespace, sklearn.externals.array_api_compat.common._helpers.is_numpy_namespace, sklearn.externals.array_api_compat.numpy._aliases.asarray, sklearn.utils._array_api._asarray_with_order, sklearn.utils._array_api._check_array_api_dispatch, sklearn.utils._array_api._fill_diagonal, sklearn.utils._array_api._is_numpy_namespace, sklearn.utils._array_api._modify_in_place_if_numpy, sklearn.utils._array_api._remove_non_arrays, sklearn.utils._array_api._single_array_device, sklearn.utils._array_api._validate_diagonal_args, sklearn.utils._array_api.device, sklearn.utils._array_api.get_namespace, sklearn.utils._array_api.get_namespace_and_device, sklearn.utils._dataframe.is_df_or_series, sklearn.utils._dataframe.is_pandas_df_or_series, sklearn.utils._dataframe.is_polars_df_or_series, sklearn.utils._dataframe.is_pyarrow_data, sklearn.utils._param_validation.Interval.__init__, sklearn.utils._param_validation.Interval._check_params, sklearn.utils._param_validation.Interval.is_satisfied_by, sklearn.utils._param_validation.Options.is_satisfied_by, sklearn.utils._param_validation._ArrayLikes.is_satisfied_by, sklearn.utils._param_validation._Constraint.__init__, sklearn.utils._param_validation._InstancesOf.__init__, sklearn.utils._param_validation._InstancesOf.is_satisfied_by, sklearn.utils._param_validation._NoneConstraint.is_satisfied_by, sklearn.utils._param_validation._RandomStates.__init__, sklearn.utils._param_validation._RandomStates.is_satisfied_by, sklearn.utils._param_validation.make_constraint, sklearn.utils._param_validation.validate_parameter_constraints, sklearn.utils._param_validation.validate_params, sklearn.utils.validation._assert_all_finite, sklearn.utils.validation._check_estimator_name, sklearn.utils.validation._check_y, sklearn.utils.validation._ensure_no_complex_data, sklearn.utils.validation._is_arraylike, sklearn.utils.validation._is_arraylike_not_scalar, sklearn.utils.validation._is_extension_array_dtype, sklearn.utils.validation._num_samples, sklearn.utils.validation._nw_into_df_or_series, sklearn.utils.validation.check_X_y, sklearn.utils.validation.check_array, sklearn.utils.validation.check_consistent_length, sklearn.utils.validation.column_or_1d

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath._finfo_get_realdtype

# --- numpy._core._multiarray_umath._unique_hash
#   Collect unique values via a hash map.

# --- numpy._core._multiarray_umath.c_einsum
#   c_einsum(subscripts, *operands, out=None, dtype=None, order='K',
#          casting='safe')

# --- numpy.absolute(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   absolute(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Calculate the absolute value element-wise.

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

# --- numpy.ascontiguousarray(a, dtype=None, *, like=None)
#   ascontiguousarray(a, dtype=None, *, like=None)
#   
#   Return a contiguous array (ndim >= 1) in memory (C order).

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

# --- numpy.divide(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   divide(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Divide arguments element-wise.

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

# --- numpy.result_type(*arrays_and_dtypes)
#   result_type(*arrays_and_dtypes)
#   
#   Returns the type that results from applying the NumPy

# --- numpy.signbit(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   signbit(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Returns element-wise True where signbit is set (less than zero).

# --- numpy.sqrt(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   sqrt(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Return the non-negative square-root of an array, element-wise.

# --- numpy.zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, filled with zeros.

# --- sklearn.utils.sparsefuncs_fast.csr_row_norms(X)
# Source (only the parts needed):
# from https://raw.githubusercontent.com/scikit-learn/scikit-learn/1.9.1/sklearn/utils/sparsefuncs_fast.pyx

def csr_row_norms(X):
    """Squared L2 norm of each row in CSR matrix X."""
    if X.dtype not in [np.float32, np.float64]:
        X = X.astype(np.float64)
    return _sqeuclidean_row_norms_sparse(X.data, X.indptr)

def _sqeuclidean_row_norms_sparse(
    const floating[::1] X_data,
    const integral[::1] X_indptr,
):
    cdef:
        integral n_samples = X_indptr.shape[0] - 1
        integral i, j

    dtype = np.float32 if floating is float else np.float64

    cdef floating[::1] squared_row_norms = np.zeros(n_samples, dtype=dtype)

    with nogil:
        for i in range(n_samples):
            for j in range(X_indptr[i], X_indptr[i + 1]):
                squared_row_norms[i] += X_data[j] * X_data[j]

    return np.asarray(squared_row_norms)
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