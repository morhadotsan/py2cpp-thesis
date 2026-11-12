# Hand check of the branch sorting (4 Nov 2026)

Question for each never-run branch: can an input of the example's supported kind (same dtypes and number of dimensions, any values and sizes, same fixed options) make its condition true? If yes it should be *data* (kept), if no *config* (removed).

All 194 distinct conditions were read. The library source was read for the ones in doubt. The 194 come from 307 branches in the 8 full bundles (duplicates merged by function, condition and kind), after the `numpy.ma` import code was removed from the `lab_normalise` bundle. *Basis* is a coarse category for the correct rows; only the wrong rows have an individual reason.

## Wrong labels

| Function | Condition | Label | Verdict | Why | Times |
|---|---|---|---|---|---|
| `numpy._core.fromnumeric.var` | `correction != np._NoValue` | data | wrong: should be config | an option compared with its default | 1 |
| `numpy._core.numeric.array_equal` | `a1.shape != a2.shape` | data | wrong: should be config | the only call compares `labels` and `labels_old`, which have the same shape | 1 |
| `numpy.lib._arraysetops_impl._unique1d` | `len(ar.shape) != 1` | data | wrong: should be config | always 1-d after `flatten()` for plain arrays | 1 |
| `numpy.lib._arraysetops_impl._unique1d` | `not optional_indices and (not return_counts) and (not np.ma.is_masked(ar))` | data | wrong: should be config | decided by options; `is_masked` is false for plain arrays | 1 |
| `numpy.lib._arraysetops_impl._unpack_tuple` | `len(x) == 1` | data | wrong: should be config | the length follows the `return_*` options | 1 |
| `numpy.lib._function_base_impl._median` | `part.shape == ()` | data | wrong: should be config | 0-d input only; `np.median` gets a 1-d column here | 1 |
| `numpy.lib._utils_impl._median_nancheck` | `np.ma.isMaskedArray(n)` | data | wrong: should be config | a type test; `n` counts as data because it is set from `isnan` | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._check_mkl_vcomp` | `n_active_threads < self._n_threads` | data | wrong: should be config | a warning about vcomp + MKL; `run()` limits OpenMP to one thread | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._check_params_vs_input` | `_is_arraylike_not_scalar(self.init) and self._n_init != 1` | data | wrong: should be config | `n_init` is fixed at 1 by the example | 1 |
| `sklearn.metrics.pairwise._check_chunk_size` | `any((_num_samples(r) != chunk_size for r in reduced))` | data | wrong: should be config | an internal check of scikit-learn's own reduce function | 1 |
| `sklearn.preprocessing._data.MinMaxScaler.partial_fit` | `feature_range[0] >= feature_range[1]` | data | wrong: should be config | an option, fixed by the example | 1 |
| `sklearn.utils._chunking.gen_batches` | `end + min_batch_size > n` | data | wrong: should be config | `min_batch_size` is 0 here, and the loop keeps `end` <= n | 1 |
| `labnorm.normalise` | `X.ndim != 2 or X.shape[0] < 2` | config | wrong: should be data | `X.shape[0] < 2` depends on the input; `.ndim` in the same test forced config. It only raises, and the marker still fails loudly (outside case rejected in all runs) | 1 |
| `numpy._core._methods._mean` | `rcount == 0 if where is True else umr_any(rcount == 0, axis=None)` | config | wrong: should be data | true for an empty array; `where is True` in the same test forced config. Only a warning, on inputs outside the supported range | 3 |
| `numpy._core._methods._var` | `ddof >= rcount if where is True else umr_any(ddof >= rcount, axis=None)` | config | wrong: should be data | true for an empty array; same cause as `_mean`. Only a warning, on inputs outside the supported range | 1 |

## Correct labels

| Function | Condition | Label | Basis | Times |
|---|---|---|---|---|
| `numpy._core._methods._all` | `not (where is True)` | config | option, default or internal flag | 1 |
| `numpy._core._methods._any` | `not (where is True)` | config | option, default or internal flag | 2 |
| `numpy._core._methods._count_reduce_items` | `not (where is True)` | config | option, default or internal flag | 3 |
| `numpy._core._methods._count_reduce_items` | `not (axis is None)` | config | option, default or internal flag | 1 |
| `numpy._core._methods._mean` | `issubclass(arr.dtype.type, (nt.integer, nt.bool))` | config | type, dtype or number of dimensions | 3 |
| `numpy._core._methods._mean` | `issubclass(arr.dtype.type, nt.float16)` | config | type, dtype or number of dimensions | 3 |
| `numpy._core._methods._mean` | `is_float16_result and out is None` | config | option, default or internal flag | 1 |
| `numpy._core._methods._mean` | `is_float16_result` | config | option, default or internal flag | 3 |
| `numpy._core._methods._mean` | `not (hasattr(ret, 'dtype'))` | config | type, dtype or number of dimensions | 3 |
| `numpy._core._methods._mean` | `isinstance(ret, mu.ndarray)` | config | type, dtype or number of dimensions | 2 |
| `numpy._core._methods._var` | `dtype is None and issubclass(arr.dtype.type, (nt.integer, nt.bool))` | config | type, dtype or number of dimensions | 1 |
| `numpy._core._methods._var` | `mean is not None` | config | option, default or internal flag | 1 |
| `numpy._core._methods._var` | `not (rcount.ndim == 0)` | config | type, dtype or number of dimensions | 1 |
| `numpy._core._methods._var` | `not (isinstance(arrmean, mu.ndarray))` | config | type, dtype or number of dimensions | 1 |
| `numpy._core._methods._var` | `not (issubclass(arr.dtype.type, (nt.floating, nt.integer)))` | config | type, dtype or number of dimensions | 1 |
| `numpy._core._methods._var` | `not (isinstance(ret, mu.ndarray))` | config | type, dtype or number of dimensions | 1 |
| `numpy._core.einsumfunc.einsum` | `specified_out` | config | option, default or internal flag | 4 |
| `numpy._core.einsumfunc.einsum` | `not (optimize is False)` | config | option, default or internal flag | 4 |
| `numpy._core.fromnumeric._wrapfunc` | `not (bound is None)` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric._wrapfunc` | `bound is None` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric._wrapreduction` | `type(obj) is not mu.ndarray` | config | type, dtype or number of dimensions | 6 |
| `numpy._core.fromnumeric._wrapreduction_any_all` | `type(obj) is not mu.ndarray` | config | type, dtype or number of dimensions | 3 |
| `numpy._core.fromnumeric.mean` | `keepdims is not np._NoValue` | config | option, default or internal flag | 3 |
| `numpy._core.fromnumeric.mean` | `where is not np._NoValue` | config | option, default or internal flag | 3 |
| `numpy._core.fromnumeric.mean` | `type(a) is not mu.ndarray` | config | type, dtype or number of dimensions | 3 |
| `numpy._core.fromnumeric.partition` | `not (axis is None)` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.reshape` | `copy is not None` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.sort` | `axis is None` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.sort` | `descending is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.sum` | `isinstance(a, _gentype)` | config | type, dtype or number of dimensions | 7 |
| `numpy._core.fromnumeric.var` | `keepdims is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.var` | `where is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.var` | `mean is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy._core.fromnumeric.var` | `type(a) is not mu.ndarray` | config | type, dtype or number of dimensions | 1 |
| `numpy._core.getlimits.finfo.__new__` | `dtype is None` | config | type, dtype or number of dimensions | 3 |
| `numpy._core.getlimits.finfo.__new__` | `not (dtype is None)` | config | type, dtype or number of dimensions | 2 |
| `numpy._core.getlimits.finfo.__new__` | `not (obj is not None)` | config | option, default or internal flag | 1 |
| `numpy._core.numeric.array_equal` | `not (not equal_nan)` | config | option, default or internal flag | 1 |
| `numpy._core.numeric.full` | `like is not None` | config | option, default or internal flag | 2 |
| `numpy._core.numeric.full` | `dtype is None` | config | type, dtype or number of dimensions | 2 |
| `numpy._core.numeric.ones` | `like is not None` | config | option, default or internal flag | 3 |
| `numpy._core.numerictypes._preprocess_dtype` | `isinstance(dtype, ndarray) or dtype not in allTypes.values()` | config | type, dtype or number of dimensions | 6 |
| `numpy._core.numerictypes.isdtype` | `kind == 'bool'` | config | option (string) | 6 |
| `numpy._core.numerictypes.isdtype` | `kind == 'signed integer'` | config | option (string) | 6 |
| `numpy._core.numerictypes.isdtype` | `kind == 'unsigned integer'` | config | option (string) | 6 |
| `numpy._core.numerictypes.isdtype` | `not (kind == 'complex floating')` | config | option (string) | 6 |
| `numpy._core.numerictypes.isdtype` | `kind == 'integral'` | config | option (string) | 3 |
| `numpy._core.numerictypes.issubdtype` | `not issubclass_(arg2, generic)` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._arraysetops_impl._unique1d` | `not (optional_indices)` | config | option, default or internal flag | 1 |
| `numpy.lib._arraysetops_impl._unique1d` | `equal_nan and aux.shape[0] > 0 and (aux.dtype.kind in 'cfmM') and np.isnan(aux[-1])` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._arraysetops_impl._unique1d` | `return_index` | config | option, default or internal flag | 1 |
| `numpy.lib._arraysetops_impl._unique1d` | `return_counts` | config | option, default or internal flag | 1 |
| `numpy.lib._arraysetops_impl.unique` | `axis is not None` | config | option, default or internal flag | 1 |
| `numpy.lib._arraysetops_impl.unique` | `not (axis is None or ar.ndim == 1)` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._function_base_impl._median` | `not (axis is None)` | config | option, default or internal flag | 1 |
| `numpy.lib._function_base_impl._median` | `overwrite_input` | config | option, default or internal flag | 1 |
| `numpy.lib._function_base_impl._ureduce` | `keepdims is np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._function_base_impl._ureduce` | `axis is not None` | config | option, default or internal flag | 1 |
| `numpy.lib._function_base_impl._ureduce` | `keepdims and out is not None` | config | option, default or internal flag | 1 |
| `numpy.lib._function_base_impl._ureduce` | `out is not None` | config | option, default or internal flag | 1 |
| `numpy.lib._function_base_impl._ureduce` | `keepdims` | config | option, default or internal flag | 1 |
| `numpy.lib._index_tricks_impl.fill_diagonal` | `a.ndim < 2` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._index_tricks_impl.fill_diagonal` | `not (a.ndim == 2)` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._nanfunctions_impl.nanmax` | `keepdims is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._nanfunctions_impl.nanmax` | `initial is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._nanfunctions_impl.nanmax` | `where is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._nanfunctions_impl.nanmax` | `not ((type(a) is np.ndarray or type(a) is np.memmap) and a.dtype != np.object_)` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._nanfunctions_impl.nanmin` | `keepdims is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._nanfunctions_impl.nanmin` | `initial is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._nanfunctions_impl.nanmin` | `where is not np._NoValue` | config | option, default or internal flag | 1 |
| `numpy.lib._nanfunctions_impl.nanmin` | `not ((type(a) is np.ndarray or type(a) is np.memmap) and a.dtype != np.object_)` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._type_check_impl.nan_to_num` | `not issubclass(xtype, _nx.inexact)` | config | type, dtype or number of dimensions | 1 |
| `numpy.lib._type_check_impl.nan_to_num` | `posinf is not None` | config | option, default or internal flag | 1 |
| `numpy.lib._type_check_impl.nan_to_num` | `neginf is not None` | config | option, default or internal flag | 1 |
| `sklearn.base.TransformerMixin.fit_transform` | `_routing_enabled()` | config | option, default or internal flag | 2 |
| `sklearn.base.TransformerMixin.fit_transform` | `not (y is None)` | config | option, default or internal flag | 2 |
| `sklearn.cluster._kmeans.KMeans._check_params_vs_input` | `self._algorithm == 'elkan' and self.n_clusters == 1` | config | option (string) | 1 |
| `sklearn.cluster._kmeans.KMeans.fit` | `self._algorithm == 'elkan'` | config | option (string) | 1 |
| `sklearn.cluster._kmeans.KMeans.fit` | `self.verbose` | config | option, default or internal flag | 1 |
| `sklearn.cluster._kmeans.KMeans.fit` | `not self.copy_x` | config | option, default or internal flag | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._check_mkl_vcomp` | `sp.issparse(X)` | config | sparse input | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._check_params_vs_input` | `self.n_init == 'auto'` | config | option (string) | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._init_centroids` | `init_size is not None and init_size < n_samples` | config | option, default or internal flag | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._init_centroids` | `isinstance(init, str) and init == 'k-means++'` | config | option (string) | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._init_centroids` | `isinstance(init, str) and init == 'random'` | config | option (string) | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._init_centroids` | `not (_is_arraylike_not_scalar(self.init))` | config | option, default or internal flag | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._init_centroids` | `sp.issparse(centers)` | config | sparse input | 1 |
| `sklearn.cluster._kmeans._kmeans_single_lloyd` | `sp.issparse(X)` | config | sparse input | 1 |
| `sklearn.cluster._kmeans._kmeans_single_lloyd` | `verbose` | config | option, default or internal flag | 3 |
| `sklearn.cluster._kmeans._labels_inertia` | `sp.issparse(X)` | config | sparse input | 1 |
| `sklearn.cluster._kmeans._labels_inertia` | `return_inertia` | config | option, default or internal flag | 1 |
| `sklearn.cluster._kmeans._tolerance` | `sp.issparse(X)` | config | sparse input | 1 |
| `sklearn.externals.array_api_extra._elementwise.nan_to_num` | `isinstance(fill_value, complex)` | config | type, dtype or number of dimensions | 1 |
| `sklearn.externals.array_api_extra._elementwise.nan_to_num` | `not (_compat.is_cupy_namespace(xp) or _compat.is_jax_namespace(xp) or _compat.is_numpy_nam` | config | type, dtype or number of dimensions | 1 |
| `sklearn.metrics.cluster._unsupervised._silhouette_reduce` | `issparse(D_chunk)` | config | sparse input | 1 |
| `sklearn.metrics.cluster._unsupervised.silhouette_samples` | `metric == 'precomputed'` | config | option (string) | 1 |
| `sklearn.metrics.cluster._unsupervised.silhouette_score` | `sample_size is not None` | config | option, default or internal flag | 1 |
| `sklearn.metrics.pairwise._check_chunk_size` | `reduced is None` | config | option, default or internal flag | 1 |
| `sklearn.metrics.pairwise._check_chunk_size` | `not is_tuple` | config | option, default or internal flag | 1 |
| `sklearn.metrics.pairwise._check_chunk_size` | `any((isinstance(r, tuple) or not hasattr(r, '__iter__') for r in reduced))` | config | type, dtype or number of dimensions | 1 |
| `sklearn.metrics.pairwise._euclidean_distances` | `X_norm_squared is not None and X_norm_squared.dtype != xp.float32` | config | type, dtype or number of dimensions | 2 |
| `sklearn.metrics.pairwise._euclidean_distances` | `not (X.dtype != xp.float32)` | config | type, dtype or number of dimensions | 2 |
| `sklearn.metrics.pairwise._euclidean_distances` | `Y is X` | config | how the function is called | 1 |
| `sklearn.metrics.pairwise._euclidean_distances` | `Y_norm_squared is not None and Y_norm_squared.dtype != xp.float32` | config | type, dtype or number of dimensions | 1 |
| `sklearn.metrics.pairwise._euclidean_distances` | `not (Y.dtype != xp.float32)` | config | type, dtype or number of dimensions | 1 |
| `sklearn.metrics.pairwise._euclidean_distances` | `X.dtype == xp.float32 or Y.dtype == xp.float32` | config | type, dtype or number of dimensions | 2 |
| `sklearn.metrics.pairwise._euclidean_distances` | `X is Y` | config | how the function is called | 1 |
| `sklearn.metrics.pairwise._euclidean_distances` | `squared` | config | option, default or internal flag | 2 |
| `sklearn.metrics.pairwise._euclidean_distances` | `not (Y is X)` | config | how the function is called | 1 |
| `sklearn.metrics.pairwise._find_floating_dtype_allow_sparse` | `not (any([issparse(X), issparse(Y)]) or _is_numpy_namespace(xp))` | config | sparse input | 2 |
| `sklearn.metrics.pairwise._parallel_pairwise` | `Y is None` | config | how the function is called | 1 |
| `sklearn.metrics.pairwise._parallel_pairwise` | `not (effective_n_jobs(n_jobs) == 1)` | config | option, default or internal flag | 1 |
| `sklearn.metrics.pairwise._precompute_metric_params` | `metric == 'seuclidean' and 'V' not in kwds` | config | option (string) | 1 |
| `sklearn.metrics.pairwise._precompute_metric_params` | `metric == 'mahalanobis' and 'VI' not in kwds` | config | option (string) | 1 |
| `sklearn.metrics.pairwise._return_float_dtype` | `not issparse(X) and (not isinstance(X, np.ndarray))` | config | sparse input | 2 |
| `sklearn.metrics.pairwise._return_float_dtype` | `Y is None` | config | how the function is called | 2 |
| `sklearn.metrics.pairwise._return_float_dtype` | `not issparse(Y) and (not isinstance(Y, np.ndarray))` | config | sparse input | 2 |
| `sklearn.metrics.pairwise._return_float_dtype` | `X.dtype == Y_dtype == np.float32` | config | type, dtype or number of dimensions | 2 |
| `sklearn.metrics.pairwise.check_pairwise_arrays` | `Y is X or Y is None` | config | how the function is called | 1 |
| `sklearn.metrics.pairwise.check_pairwise_arrays` | `precomputed` | config | option, default or internal flag | 2 |
| `sklearn.metrics.pairwise.check_pairwise_arrays` | `not (Y is X or Y is None)` | config | how the function is called | 1 |
| `sklearn.metrics.pairwise.euclidean_distances` | `X_norm_squared is not None` | config | option, default or internal flag | 2 |
| `sklearn.metrics.pairwise.euclidean_distances` | `Y_norm_squared is not None` | config | option, default or internal flag | 2 |
| `sklearn.metrics.pairwise.pairwise_distances` | `metric == 'precomputed'` | config | option (string) | 1 |
| `sklearn.metrics.pairwise.pairwise_distances` | `not (metric in PAIRWISE_DISTANCE_FUNCTIONS)` | config | option (string) | 1 |
| `sklearn.metrics.pairwise.pairwise_distances_chunked` | `metric == 'precomputed'` | config | option (string) | 1 |
| `sklearn.preprocessing._data.MinMaxScaler._reset` | `hasattr(self, 'scale_')` | config | type, dtype or number of dimensions | 1 |
| `sklearn.preprocessing._data.MinMaxScaler.partial_fit` | `sparse.issparse(X)` | config | sparse input | 1 |
| `sklearn.preprocessing._data.MinMaxScaler.partial_fit` | `not (first_pass)` | config | option, default or internal flag | 1 |
| `sklearn.preprocessing._data.MinMaxScaler.transform` | `self.clip` | config | option, default or internal flag | 1 |
| `sklearn.preprocessing._data.StandardScaler._reset` | `hasattr(self, 'scale_')` | config | type, dtype or number of dimensions | 1 |
| `sklearn.preprocessing._data.StandardScaler.partial_fit` | `sample_weight is not None` | config | option, default or internal flag | 1 |
| `sklearn.preprocessing._data.StandardScaler.partial_fit` | `not (first_call)` | config | option, default or internal flag | 1 |
| `sklearn.preprocessing._data.StandardScaler.partial_fit` | `sparse.issparse(X)` | config | sparse input | 1 |
| `sklearn.preprocessing._data.StandardScaler.partial_fit` | `not (self.with_std)` | config | option, default or internal flag | 2 |
| `sklearn.preprocessing._data.StandardScaler.partial_fit` | `not self.with_mean and (not self.with_std)` | config | option, default or internal flag | 1 |
| `sklearn.preprocessing._data.StandardScaler.transform` | `sparse.issparse(X)` | config | sparse input | 1 |
| `sklearn.preprocessing._data._handle_zeros_in_scale` | `np.isscalar(scale)` | config | type, dtype or number of dimensions | 2 |
| `sklearn.preprocessing._data._handle_zeros_in_scale` | `constant_mask is None` | config | option, default or internal flag | 1 |
| `sklearn.preprocessing._data._handle_zeros_in_scale` | `copy` | config | option, default or internal flag | 1 |
| `sklearn.utils._encode._unique` | `values.dtype == object` | config | type, dtype or number of dimensions | 1 |
| `sklearn.utils._encode._unique_np` | `return_inverse and return_counts` | config | option, default or internal flag | 1 |
| `sklearn.utils._encode._unique_np` | `not (return_inverse)` | config | option, default or internal flag | 1 |
| `sklearn.utils._encode._unique_np` | `uniques.size and is_scalar_nan(uniques[-1])` | config | option, default or internal flag | 1 |
| `sklearn.utils._encode._unique_np` | `return_counts` | config | option, default or internal flag | 1 |
| `sklearn.utils.extmath._incremental_mean_and_var` | `sample_weight is not None` | config | option, default or internal flag | 2 |
| `sklearn.utils.extmath._incremental_mean_and_var` | `last_variance is None` | config | option, default or internal flag | 1 |
| `sklearn.utils.extmath._safe_accumulator_op` | `xp.isdtype(x.dtype, 'real floating') and xp.finfo(x.dtype).bits < xp.finfo(max_float_dtype` | config | option (string) | 1 |
| `sklearn.utils.extmath.row_norms` | `sparse.issparse(X)` | config | sparse input | 4 |
| `sklearn.utils.extmath.row_norms` | `not (_is_numpy_namespace(xp))` | config | type, dtype or number of dimensions | 4 |
| `sklearn.utils.extmath.row_norms` | `not squared` | config | option, default or internal flag | 4 |
| `sklearn.utils.extmath.safe_sparse_dot` | `a.ndim > 2 or b.ndim > 2` | config | type, dtype or number of dimensions | 2 |
| `sklearn.utils.extmath.safe_sparse_dot` | `dense_output and a.ndim == 2 and (b.ndim == 2) and (sparse.issparse(a) and a.format in ('c` | config | sparse input | 2 |
| `sklearn.utils.extmath.safe_sparse_dot` | `sparse.issparse(a) and sparse.issparse(b) and dense_output and hasattr(ret, 'toarray')` | config | sparse input | 2 |
| `labnorm.normalise` | `not np.all(np.isfinite(X))` | data | depends on input values or sizes | 1 |
| `numpy._core.numeric.convolve` | `len(a) == 0` | data | depends on input values or sizes | 1 |
| `numpy._core.numeric.convolve` | `len(v) == 0` | data | depends on input values or sizes | 1 |
| `numpy._core.numeric.convolve` | `len(v) > len(a)` | data | depends on input values or sizes | 1 |
| `numpy.lib._nanfunctions_impl.nanmax` | `np.isnan(res).any()` | data | depends on input values or sizes | 1 |
| `numpy.lib._nanfunctions_impl.nanmin` | `np.isnan(res).any()` | data | depends on input values or sizes | 1 |
| `numpy.lib._utils_impl._median_nancheck` | `data.size == 0` | data | depends on input values or sizes | 1 |
| `numpy.lib._utils_impl._median_nancheck` | `not (not n.any())` | data | depends on input values or sizes | 1 |
| `sklearn.cluster._kmeans.KMeans.fit` | `distinct_clusters < self.n_clusters` | data | depends on input values or sizes | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._check_params_vs_input` | `X.shape[0] < self.n_clusters` | data | depends on input values or sizes | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._validate_center_shape` | `centers.shape[0] != n_centroids` | data | depends on input values or sizes | 1 |
| `sklearn.cluster._kmeans._BaseKMeans._validate_center_shape` | `centers.shape[1] != X.shape[1]` | data | depends on input values or sizes | 1 |
| `sklearn.metrics.cluster._unsupervised.check_number_of_labels` | `not 1 < n_labels < n_samples` | data | depends on input values or sizes | 1 |
| `sklearn.metrics.pairwise.check_pairwise_arrays` | `ensure_2d and X.shape[1] != Y.shape[1]` | data | depends on input values or sizes | 2 |
| `sklearn.metrics.pairwise.pairwise_distances_chunked` | `not (sl.start == 0 and sl.stop == n_samples_X)` | data | depends on input values or sizes | 1 |
| `sklearn.utils._chunking.gen_batches` | `start < n` | data | depends on input values or sizes | 1 |
| `sklearn.utils._chunking.get_chunk_n_rows` | `chunk_n_rows < 1` | data | depends on input values or sizes | 1 |
| `sklearn.utils.extmath._incremental_mean_and_var` | `xp.any(X_nan_mask)` | data | depends on input values or sizes | 1 |
| `numpy._core.fromnumeric._wrapfunc` | `TypeError never raised` | error | handler for an error these inputs do not raise | 1 |
| `numpy._core.fromnumeric._wrapreduction` | `try else never reached` | error | handler for an error these inputs do not raise | 1 |
| `numpy._core.getlimits.finfo.__new__` | `TypeError never raised` | error | handler for an error these inputs do not raise | 4 |
| `numpy._core.numeric.array_equal` | `Exception never raised` | error | handler for an error these inputs do not raise | 1 |
| `numpy._core.numerictypes.isdtype` | `_PreprocessDTypeError never raised` | error | handler for an error these inputs do not raise | 6 |
| `numpy.lib._ufunclike_impl.isneginf` | `TypeError never raised` | error | handler for an error these inputs do not raise | 1 |
| `numpy.lib._ufunclike_impl.isposinf` | `TypeError never raised` | error | handler for an error these inputs do not raise | 1 |
