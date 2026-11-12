Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included in full below the example's own code. Functions listed as left out are configuration or input-validation helpers; do not translate them.
Compiled functions listed at the end have no Python source; implement what they do. Their C or Cython source
is given when it decides the result.
Where the Python code would raise an error for an input (for example a shape mismatch, too few samples, or
values it does not accept), the program must fail as well instead of writing outputs.

## Python code

```python
# ===== module target
from labnorm import normalise

def run(X):
    return normalise(X)

# ===== module labnorm
import numpy as np
CLIP = 4.0

def _centre(col):
    n = col.size
    s = np.sort(col)
    k = n // 8
    if n - 2 * k < 4:
        return float(np.median(s))
    return float(np.mean(s[k:n - k]))

def _spread(col):
    dev = np.abs(col - np.median(col))
    mad = np.median(dev)
    if mad > 0:
        return 1.4826 * mad
    mean_dev = np.mean(dev)
    if mean_dev > 0:
        return 1.2533 * mean_dev
    return 1.0

def _soft_clip(z, clip):
    big = np.abs(z) > clip
    out = z.copy()
    out[big] = np.sign(z[big]) * (clip + np.log1p(np.abs(z[big]) - clip))
    return out

def normalise(X, clip=CLIP):
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError('normalise needs a 2-d array with at least 2 rows')
    if not np.all(np.isfinite(X)):
        raise ValueError('normalise does not accept NaN or infinite values')
    out = np.empty_like(X)
    for j in range(X.shape[1]):
        col = X[:, j]
        out[:, j] = _soft_clip((col - _centre(col)) / _spread(col), clip)
    return out

# ===== module numpy._core.fromnumeric
import numpy as np
from . import _methods, multiarray as mu
from .multiarray import asanyarray

def _wrapreduction_any_all(obj, ufunc, method, axis, out, **kwargs):
    passkwargs = {k: v for k, v in kwargs.items() if v is not np._NoValue}
    if type(obj) is not mu.ndarray:
        try:
            reduction = getattr(obj, method)
        except AttributeError:
            pass
        else:
            return reduction(axis=axis, out=out, **passkwargs)
    return ufunc.reduce(obj, axis, bool, out, **passkwargs)

def partition(a, kth, axis=-1, kind='introselect', order=None):
    if axis is None:
        a = asanyarray(a).flatten()
        axis = -1
    else:
        a = asanyarray(a).copy(order='K')
    a.partition(kth, axis=axis, kind=kind, order=order)
    return a

def sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=np._NoValue):
    if axis is None:
        a = asanyarray(a).flatten()
        axis = -1
    else:
        a = asanyarray(a).copy(order='K')
    if descending is not np._NoValue:
        a.sort(axis=axis, kind=kind, order=order, stable=stable, descending=descending)
    else:
        a.sort(axis=axis, kind=kind, order=order, stable=stable)
    return a

def all(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    return _wrapreduction_any_all(a, np.logical_and, 'all', axis, out, keepdims=keepdims, where=where)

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

# ===== module numpy.lib._function_base_impl
import math
import numpy as np
import numpy._core.numeric as _nx
from numpy._core.fromnumeric import mean, partition

def _ureduce(a, func, keepdims=False, **kwargs):
    a = np.asanyarray(a)
    axis = kwargs.get('axis')
    out = kwargs.get('out')
    if keepdims is np._NoValue:
        keepdims = False
    nd = a.ndim
    if axis is not None:
        axis = _nx.normalize_axis_tuple(axis, nd)
        if keepdims and out is not None:
            index_out = tuple((0 if i in axis else slice(None) for i in range(nd)))
            kwargs['out'] = out[(Ellipsis,) + index_out]
        if len(axis) == 1:
            kwargs['axis'] = axis[0]
        else:
            keep = sorted(set(range(nd)) - set(axis))
            nkeep = len(keep)

            def reshape_arr(a):
                a = np.moveaxis(a, keep, range(nkeep))
                return a.reshape(a.shape[:nkeep] + (math.prod(a.shape[nkeep:]),))
            a = reshape_arr(a)
            weights = kwargs.get('weights')
            if weights is not None:
                kwargs['weights'] = reshape_arr(weights)
            kwargs['axis'] = -1
    elif keepdims and out is not None:
        index_out = (0,) * nd
        kwargs['out'] = out[(Ellipsis,) + index_out]
    r = func(a, **kwargs)
    if out is not None:
        return out
    if keepdims:
        if axis is None:
            index_r = (np.newaxis,) * nd
        else:
            index_r = tuple((np.newaxis if i in axis else slice(None) for i in range(nd)))
        r = r[(Ellipsis,) + index_r]
    return r

def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    return _ureduce(a, func=_median, keepdims=keepdims, axis=axis, out=out, overwrite_input=overwrite_input)

def _median(a, axis=None, out=None, overwrite_input=False):
    a = np.asanyarray(a)
    if axis is None:
        sz = a.size
    else:
        sz = a.shape[axis]
    if sz % 2 == 0:
        szh = sz // 2
        kth = [szh - 1, szh]
    else:
        kth = [(sz - 1) // 2]
    supports_nans = np.issubdtype(a.dtype, np.inexact) or a.dtype.kind in 'Mm'
    if supports_nans:
        kth.append(-1)
    if overwrite_input:
        if axis is None:
            part = a.ravel()
            part.partition(kth)
        else:
            a.partition(kth, axis=axis)
            part = a
    else:
        part = partition(a, kth, axis=axis)
    if part.shape == ():
        return part.item()
    if axis is None:
        axis = 0
    indexer = [slice(None)] * part.ndim
    index = part.shape[axis] // 2
    if part.shape[axis] % 2 == 1:
        indexer[axis] = slice(index, index + 1)
    else:
        indexer[axis] = slice(index - 1, index + 1)
    indexer = tuple(indexer)
    rout = mean(part[indexer], axis=axis, out=out)
    if supports_nans and sz > 0:
        rout = np.lib._utils_impl._median_nancheck(part, rout, axis)
    return rout

# ===== module numpy._core.numerictypes
from .multiarray import dtype
from ._type_aliases import allTypes
generic = allTypes['generic']

def issubclass_(arg1, arg2):
    try:
        return issubclass(arg1, arg2)
    except TypeError:
        return False

def issubdtype(arg1, arg2):
    if not issubclass_(arg1, generic):
        arg1 = dtype(arg1).type
    if not issubclass_(arg2, generic):
        arg2 = dtype(arg2).type
    return issubclass(arg1, arg2)

# ===== module numpy._core._methods
import warnings
from numpy._core import multiarray as mu, numerictypes as nt, umath as um
from numpy._core.multiarray import asanyarray
bool_dt = mu.dtype('bool')
umr_sum = um.add.reduce
umr_any = um.logical_or.reduce

def _any(a, axis=None, dtype=None, out=None, keepdims=False, *, where=True):
    if dtype is None:
        dtype = bool_dt
    if where is True:
        return umr_any(a, axis, dtype, out, keepdims)
    return umr_any(a, axis, dtype, out, keepdims, where=where)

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

# ===== module numpy.lib._utils_impl
import numpy as np

def _median_nancheck(data, result, axis):
    if data.size == 0:
        return result
    potential_nans = data.take(-1, axis=axis)
    n = np.isnan(potential_nans)
    if np.ma.isMaskedArray(n):
        n = n.filled(False)
    if not n.any():
        return result
    if isinstance(result, np.generic):
        return potential_nans
    np.copyto(result, potential_nans, where=n)
    return result

# ===== module numpy.ma.core
import builtins
import functools
import inspect
import re
import numpy as np
from numpy import ndarray
MaskType = np.bool
nomask = MaskType(0)

def doc_note(initialdoc, note):
    if initialdoc is None:
        return
    if note is None:
        return initialdoc
    notesplit = re.split('\\n\\s*?Notes\\n\\s*?-----', inspect.cleandoc(initialdoc))
    notedoc = f'\n\nNotes\n-----\n{inspect.cleandoc(note)}\n'
    return ''.join(notesplit[:1] + [notedoc] + notesplit[1:])
ufunc_domain = {}
ufunc_fills = {}

class _DomainCheckInterval:

    def __init__(self, a, b):
        if a > b:
            a, b = (b, a)
        self.a = a
        self.b = b

class _DomainTan:

    def __init__(self, eps):
        self.eps = eps

class _DomainSafeDivide:

    def __init__(self, tolerance=None):
        self.tolerance = tolerance

class _DomainGreater:

    def __init__(self, critical_value):
        self.critical_value = critical_value

class _DomainGreaterEqual:

    def __init__(self, critical_value):
        self.critical_value = critical_value

class _MaskedUFunc:

    def __init__(self, ufunc):
        self.f = ufunc
        self.__doc__ = ufunc.__doc__
        self.__name__ = ufunc.__name__
        self.__qualname__ = ufunc.__qualname__

class _MaskedUnaryOperation(_MaskedUFunc):

    def __init__(self, mufunc, fill=0, domain=None):
        super().__init__(mufunc)
        self.fill = fill
        self.domain = domain
        ufunc_domain[mufunc] = domain
        ufunc_fills[mufunc] = fill

class _MaskedBinaryOperation(_MaskedUFunc):

    def __init__(self, mbfunc, fillx=0, filly=0):
        super().__init__(mbfunc)
        self.fillx = fillx
        self.filly = filly
        ufunc_domain[mbfunc] = None
        ufunc_fills[mbfunc] = (fillx, filly)

class _DomainedBinaryOperation(_MaskedUFunc):

    def __init__(self, dbfunc, domain, fillx=0, filly=0):
        super().__init__(dbfunc)
        self.domain = domain
        self.fillx = fillx
        self.filly = filly
        ufunc_domain[dbfunc] = domain
        ufunc_fills[dbfunc] = (fillx, filly)

def _replace_dtype_fields_recursive(dtype, primitive_dtype):
    _recurse = _replace_dtype_fields_recursive
    if dtype.names is not None:
        descr = []
        for name in dtype.names:
            field = dtype.fields[name]
            if len(field) == 3:
                name = (field[-1], name)
            descr.append((name, _recurse(field[0], primitive_dtype)))
        new_dtype = np.dtype(descr)
    elif dtype.subdtype:
        descr = list(dtype.subdtype)
        descr[0] = _recurse(dtype.subdtype[0], primitive_dtype)
        new_dtype = np.dtype(tuple(descr))
    else:
        new_dtype = primitive_dtype
    if new_dtype == dtype:
        new_dtype = dtype
    return new_dtype

def _replace_dtype_fields(dtype, primitive_dtype):
    dtype = np.dtype(dtype)
    primitive_dtype = np.dtype(primitive_dtype)
    return _replace_dtype_fields_recursive(dtype, primitive_dtype)

def make_mask_descr(ndtype):
    return _replace_dtype_fields(ndtype, MaskType)

def getmask(a):
    return getattr(a, '_mask', nomask)

class _MaskedPrintOption:

    def __init__(self, display):
        self._display = display
        self._enabled = True

def _arraymethod(funcname, onmask=True):

    def wrapped_method(self, *args, **params):
        result = getattr(self._data, funcname)(*args, **params)
        result = result.view(type(self))
        result._update_from(self)
        mask = self._mask
        if not onmask:
            result.__setmask__(mask)
        elif mask is not nomask:
            result._mask = getattr(mask, funcname)(*args, **params)
        return result
    methdoc = getattr(ndarray, funcname, None) or getattr(np, funcname, None)
    if methdoc is not None:
        wrapped_method.__doc__ = methdoc.__doc__
    wrapped_method.__name__ = funcname
    return wrapped_method

class MaskedArray(ndarray):

    def __new__(cls, data=None, mask=nomask, dtype=None, copy=False, subok=True, ndmin=0, fill_value=None, keep_mask=True, hard_mask=None, shrink=True, order=None):
        copy = None if not copy else True
        _data = np.array(data, dtype=dtype, copy=copy, order=order, subok=True, ndmin=ndmin)
        _baseclass = getattr(data, '_baseclass', type(_data))
        if isinstance(data, MaskedArray) and data.shape != _data.shape:
            copy = True
        if isinstance(data, cls) and subok and (not isinstance(data, MaskedConstant)):
            _data = ndarray.view(_data, type(data))
        else:
            _data = ndarray.view(_data, cls)
        if hasattr(data, '_mask') and (not isinstance(data, ndarray)):
            _data._mask = data._mask
        mdtype = make_mask_descr(_data.dtype)
        if mask is nomask:
            if not keep_mask:
                if shrink:
                    _data._mask = nomask
                else:
                    _data._mask = np.zeros(_data.shape, dtype=mdtype)
            elif isinstance(data, (tuple, list)):
                try:
                    mask = np.array([getmaskarray(np.asanyarray(m, dtype=_data.dtype)) for m in data], dtype=mdtype)
                except (ValueError, TypeError):
                    mask = nomask
                if mdtype == MaskType and mask.any():
                    _data._mask = mask
                    _data._sharedmask = False
            else:
                _data._sharedmask = not copy
                if copy:
                    _data._mask = _data._mask.copy()
                    if getmask(data) is not nomask:
                        if data._mask.shape != data.shape:
                            data._mask = data._mask.reshape(data.shape)
        else:
            if mask is None:
                mask = False
            if mask is True and mdtype == MaskType:
                mask = np.ones(_data.shape, dtype=mdtype)
            elif mask is False and mdtype == MaskType:
                mask = np.zeros(_data.shape, dtype=mdtype)
            else:
                try:
                    mask = np.array(mask, copy=copy, dtype=mdtype)
                except TypeError:
                    mask = np.array([tuple([m] * len(mdtype)) for m in mask], dtype=mdtype)
            if mask.shape != _data.shape:
                nd, nm = (_data.size, mask.size)
                if nm == 1:
                    mask = np.resize(mask, _data.shape)
                elif nm == nd:
                    mask = np.reshape(mask, _data.shape)
                else:
                    msg = f'Mask and data not compatible: data size is {nd}, mask size is {nm}.'
                    raise MaskError(msg)
                copy = True
            if _data._mask is nomask:
                _data._mask = mask
                _data._sharedmask = not copy
            elif not keep_mask:
                _data._mask = mask
                _data._sharedmask = not copy
            else:
                if _data.dtype.names is not None:

                    def _recursive_or(a, b):
                        """do a|=b on each field of a, recursively"""
                        for name in a.dtype.names:
                            af, bf = (a[name], b[name])
                            if af.dtype.names is not None:
                                _recursive_or(af, bf)
                            else:
                                af |= bf
                    _recursive_or(_data._mask, mask)
                else:
                    _data._mask = np.logical_or(mask, _data._mask)
                _data._sharedmask = False
        if fill_value is not None:
            _data._fill_value = _check_fill_value(fill_value, _data.dtype)
        else:
            fill_value = getattr(data, '_fill_value', None)
            if fill_value is not None:
                if getattr(data, 'dtype', None) != _data.dtype:
                    fill_value = _check_fill_value_or_default(fill_value, _data.dtype)
                    if fill_value is not None:
                        _data._fill_value = fill_value
                else:
                    _data._fill_value = _check_fill_value(fill_value, _data.dtype)
        if hard_mask is None:
            _data._hardmask = getattr(data, '_hardmask', False)
        else:
            _data._hardmask = hard_mask
        _data._baseclass = _baseclass
        return _data

    def _update_from(self, obj):
        if isinstance(obj, ndarray):
            _baseclass = type(obj)
        else:
            _baseclass = ndarray
        _optinfo = {}
        _optinfo.update(getattr(obj, '_optinfo', {}))
        _optinfo.update(getattr(obj, '_basedict', {}))
        if not isinstance(obj, MaskedArray):
            _optinfo.update(getattr(obj, '__dict__', {}))
        _fill_value = getattr(obj, '_fill_value', None)
        if _fill_value is not None and getattr(obj, 'dtype', None) != self.dtype:
            _fill_value = _check_fill_value_or_default(_fill_value, self.dtype)
        _dict = {'_fill_value': _fill_value, '_hardmask': getattr(obj, '_hardmask', False), '_sharedmask': getattr(obj, '_sharedmask', False), '_isfield': getattr(obj, '_isfield', False), '_baseclass': getattr(obj, '_baseclass', _baseclass), '_optinfo': _optinfo, '_basedict': _optinfo}
        self.__dict__.update(_dict)
        self.__dict__.update(_optinfo)

    def __array_finalize__(self, obj):
        self._update_from(obj)
        if isinstance(obj, ndarray):
            if obj.dtype.names is not None:
                _mask = getmaskarray(obj)
            else:
                _mask = getmask(obj)
            if _mask is not nomask and obj.__array_interface__['data'][0] != self.__array_interface__['data'][0]:
                if self.dtype == obj.dtype:
                    _mask_dtype = _mask.dtype
                else:
                    _mask_dtype = make_mask_descr(self.dtype)
                if self.flags.c_contiguous:
                    order = 'C'
                elif self.flags.f_contiguous:
                    order = 'F'
                else:
                    order = 'K'
                _mask = _mask.astype(_mask_dtype, order)
            else:
                _mask = _mask.view()
        else:
            _mask = nomask
        self._mask = _mask
        if self._mask is not nomask:
            try:
                self._mask = self._mask.reshape(self.shape)
            except ValueError:
                self._mask = nomask
            except (TypeError, AttributeError):
                pass
        if self._fill_value is not None:
            self._fill_value = _check_fill_value(self._fill_value, self.dtype)
        elif self.dtype.names is not None:
            self._fill_value = _check_fill_value(None, self.dtype)

    def view(self, dtype=None, type=None, fill_value=None):
        if type is None and (isinstance(dtype, builtins.type) and issubclass(dtype, ndarray)):
            type = dtype
            dtype = None
        output = super().view(*[a for a in (dtype, type) if a is not None])
        if getattr(output, '_fill_value', None) is not None:
            if fill_value is None:
                if dtype is None:
                    pass
                else:
                    output._fill_value = None
            else:
                output.fill_value = fill_value
        return output

    @property
    def dtype(self):
        return super().dtype

    @property
    def shape(self):
        return super().shape

def isMaskedArray(x):
    return isinstance(x, MaskedArray)

class MaskedConstant(MaskedArray):

    @classmethod
    def __has_singleton(cls):
        return cls.__singleton is not None and type(cls.__singleton) is cls

    def __new__(cls):
        if not cls.__has_singleton():
            data = np.array(0.0)
            mask = np.array(True)
            data.flags.writeable = False
            mask.flags.writeable = False
            cls.__singleton = MaskedArray(data, mask=mask).view(cls)
        return cls.__singleton

    def __array_finalize__(self, obj):
        if not self.__has_singleton():
            return super().__array_finalize__(obj)
        elif self is self.__singleton:
            pass
        else:
            self.__class__ = MaskedArray
            MaskedArray.__array_finalize__(self, obj)

    def __setattr__(self, attr, value):
        if not self.__has_singleton():
            return super().__setattr__(attr, value)
        elif self is self.__singleton:
            raise AttributeError(f'attributes of {self!r} are not writeable')
        else:
            return super().__setattr__(attr, value)

class _extrema_operation(_MaskedUFunc):

    def __init__(self, ufunc, compare, fill_value):
        super().__init__(ufunc)
        self.compare = compare
        self.fill_value_func = fill_value

def _frommethod(methodname: str, reversed: bool=False):
    method = getattr(MaskedArray, methodname)
    assert callable(method)
    signature = inspect.signature(method)
    params = list(signature.parameters.values())
    params[0] = params[0].replace(name='a')
    if reversed:
        assert len(params) >= 2
        params[0], params[1] = (params[1], params[0])

        def wrapper(a, b, *args, **params):
            return getattr(asanyarray(b), methodname)(a, *args, **params)
    else:

        def wrapper(a, *args, **params):
            return getattr(asanyarray(a), methodname)(*args, **params)
    wrapper.__signature__ = signature.replace(parameters=params)
    wrapper.__name__ = wrapper.__qualname__ = methodname
    if method.__doc__ is not None:
        str_signature = f'{methodname}{signature}'
        wrapper.__doc__ = f'    {str_signature}\n{method.__doc__}'
    return wrapper
copy = _frommethod('copy')

def _convert2ma(funcname: str, np_ret: str, np_ma_ret: str, params: dict[str, str] | None=None):
    func = getattr(np, funcname)
    params = params or {}

    @functools.wraps(func, assigned=set(functools.WRAPPER_ASSIGNMENTS) - {'__module__'})
    def wrapper(*args, **kwargs):
        common_params = kwargs.keys() & params.keys()
        extras = params | {p: kwargs.pop(p) for p in common_params}
        result = func.__call__(*args, **kwargs).view(MaskedArray)
        if 'fill_value' in common_params:
            result.fill_value = extras['fill_value']
        if 'hardmask' in common_params:
            result._hardmask = bool(extras['hardmask'])
        return result
    del wrapper.__wrapped__
    try:
        signature = inspect.signature(func)
    except ValueError:
        signature = inspect.Signature([inspect.Parameter('args', inspect.Parameter.VAR_POSITIONAL), inspect.Parameter('kwargs', inspect.Parameter.VAR_KEYWORD)])
    if params:
        sig_params = list(signature.parameters.values())
        sig_kwargs = None
        if sig_params[-1].kind is inspect.Parameter.VAR_KEYWORD:
            sig_kwargs = sig_params.pop()
        for param_name, default in params.items():
            new_param = inspect.Parameter(param_name, inspect.Parameter.KEYWORD_ONLY, default=default)
            sig_params.append(new_param)
        if sig_kwargs:
            sig_params.append(sig_kwargs)
        signature = signature.replace(parameters=sig_params)
    wrapper.__signature__ = signature
    if func.__doc__ is not None:
        assert np_ret in func.__doc__, f'Failed to replace `{np_ret}` with `{np_ma_ret}`. The documentation string for return type, {np_ret}, is not found in the docstring for `np.{func.__name__}`. Fix the docstring for `np.{func.__name__}` or update the expected string for return type.'
        wrapper.__doc__ = inspect.cleandoc(func.__doc__).replace(np_ret, np_ma_ret)
    return wrapper

# ===== module numpy._core.getlimits
from . import numeric
from ._multiarray_umath import _finfo_get_realdtype, _populate_finfo_constants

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

    def _init(self, dtype):
        self.dtype = numeric.dtype(dtype)
        self.bits = self.dtype.itemsize * 8
        self._fmt = None
        self._repr = None
        _populate_finfo_constants(self, self.dtype)
        return self

class iinfo:

    def __init__(self, int_type):
        try:
            self.dtype = numeric.dtype(int_type)
        except TypeError:
            self.dtype = numeric.dtype(type(int_type))
        self.kind = self.dtype.kind
        self.bits = self.dtype.itemsize * 8
        self.key = f'{self.kind}{self.bits}'
        if self.kind not in 'iu':
            raise ValueError(f'Invalid integer data type {self.kind!r}.')

    @property
    def min(self):
        if self.kind == 'u':
            return 0
        else:
            try:
                val = iinfo._min_vals[self.key]
            except KeyError:
                val = int(-(1 << self.bits - 1))
                iinfo._min_vals[self.key] = val
            return val

    @property
    def max(self):
        try:
            val = iinfo._max_vals[self.key]
        except KeyError:
            if self.kind == 'u':
                val = int((1 << self.bits) - 1)
            else:
                val = int((1 << self.bits - 1) - 1)
            iinfo._max_vals[self.key] = val
        return val

# ===== module numpy._core._internal
def _ufunc_doc_signature_formatter(ufunc):
    if ufunc.nin == 1:
        in_args = 'x'
    else:
        in_args = ', '.join((f'x{i + 1}' for i in range(ufunc.nin)))
    if ufunc.nout == 0:
        out_args = ', /, out=()'
    elif ufunc.nout == 1:
        out_args = ', /, out=None'
    else:
        out_args = '[, {positional}], / [, out={default}]'.format(positional=', '.join((f'out{i + 1}' for i in range(ufunc.nout))), default=repr((None,) * ufunc.nout))
    kwargs = ", casting='same_kind', order='K', dtype=None, subok=True"
    if ufunc.signature is None:
        kwargs = f', where=True{kwargs}[, signature]'
    else:
        kwargs += '[, signature, axes, axis]'
    return f'{ufunc.__name__}({in_args}{out_args}, *{kwargs})'

# ===== module numpy._utils
def set_module(module):

    def decorator(func):
        if module is not None:
            if isinstance(func, type):
                try:
                    func._module_source = func.__module__
                except AttributeError:
                    pass
            func.__module__ = module
        return func
    return decorator

# ===== module numpy._globals
class _NoValueType:

    def __repr__(self):
        return '<no value>'

# ===== module numpy.ma.extras
import functools
from . import core as ma

def _fromnxfunction_function(_fromnxfunction):

    def decorator(npfunc, /):

        def wrapper(*args, **kwargs):
            return _fromnxfunction(npfunc, *args, **kwargs)
        functools.update_wrapper(wrapper, npfunc, assigned=('__name__', '__qualname__'))
        wrapper.__doc__ = ma.doc_note(npfunc.__doc__, 'The function is applied to both the ``_data`` and the ``_mask``, if any.')
        return wrapper
    return decorator

class mr_class(MAxisConcatenator):

    def __init__(self):
        MAxisConcatenator.__init__(self, 0)

# ===== module numpy.lib._index_tricks_impl
class AxisConcatenator:

    def __init__(self, axis=0, matrix=False, ndmin=1, trans1d=-1):
        self.axis = axis
        self.matrix = matrix
        self.trans1d = trans1d
        self.ndmin = ndmin

# ===== module numpy._pytesttester
class PytestTester:

    def __init__(self, module_name):
        self.module_name = module_name
        self.__module__ = module_name

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__call__, numpy._core._ufunc_config.errstate.__init__, numpy._core.fromnumeric._all_dispatcher, numpy._core.fromnumeric._mean_dispatcher, numpy._core.fromnumeric._partition_dispatcher, numpy._core.fromnumeric._sort_dispatcher, numpy._core.multiarray.empty_like, numpy._core.multiarray.result_type, numpy.lib._function_base_impl._median_dispatcher

# ===== Compiled functions called by the code above (C/Cython, no Python source)

# --- numpy._core._multiarray_umath._finfo_get_realdtype

# --- numpy._core._multiarray_umath._populate_finfo_constants

# --- numpy.absolute(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   absolute(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Calculate the absolute value element-wise.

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

# --- numpy.bool.any(self, /, axis=None, out=None, keepdims=False, *, where=True)
#   Scalar method identical to `ndarray.any`.

# --- numpy.bool.view(self, /, *args, **kwargs)
#   Scalar method identical to `ndarray.view`.

# --- numpy.copyto(dst, src, casting='same_kind', where=True)
#   copyto(dst, src, casting='same_kind', where=True)
#   
#   Copies values from one array to another, broadcasting as necessary.

# --- numpy.divide(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   divide(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Divide arguments element-wise.

# --- numpy.empty_like(prototype, /, dtype=None, order='K', subok=True, shape=None, *, device=None)
#   Return a new array with the same shape and type as a given array.
#   
#   Parameters

# --- numpy.isfinite(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isfinite(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for finiteness (not infinity and not Not a Number).

# --- numpy.isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   isnan(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Test element-wise for NaN and return result as a boolean array.

# --- numpy.lib.array_utils.normalize_axis_index
#   normalize_axis_index(axis, ndim, msg_prefix=None)
#   
#   Normalizes an axis index, `axis`, such that is a valid positive index into

# --- numpy.log1p(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   log1p(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Return the natural logarithm of one plus the input array, element-wise.

# --- numpy.logical_and(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   logical_and(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Compute the truth value of x1 AND x2 element-wise.

# --- numpy.logical_and.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.logical_or(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   logical_or(x1, x2, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Compute the truth value of x1 OR x2 element-wise.

# --- numpy.logical_or.reduce(array, /, axis=0, dtype=None, out=None, **kwargs)
#   reduce(array, axis=0, dtype=None, out=None, keepdims=False, initial=<no value>, where=True)
#   
#   Reduces `array`'s dimension by one, by applying ufunc along one axis.

# --- numpy.ma.MaskedArray.view(self, dtype=None, type=None, fill_value=None)
#   Return a view of the MaskedArray data.
#   
#   Parameters

# --- numpy.ndarray.copy(self, /, order='C')
#   a.copy(order='C')
#   
#   Return a copy of the array.

# --- numpy.ndarray.flatten(self, /, order='C')
#   a.flatten(order='C')
#   
#   Return a copy of the array collapsed into one dimension.

# --- numpy.ndarray.partition(self, kth, /, axis=-1, kind='introselect', order=None)
#   a.partition(kth, axis=-1, kind='introselect', order=None)
#   
#   Partially sorts the elements in the array in such a way that the value of

# --- numpy.ndarray.reshape(self, /, *shape, order='C', copy=None)
#   a.reshape(shape, /, *, order='C', copy=None)
#   a.reshape(*shape, order='C', copy=None)

# --- numpy.ndarray.sort(self, /, axis=-1, kind=None, order=None, *, stable=None, descending=None)
#   a.sort(axis=-1, kind=None, order=None, *, stable=None, descending=None)
#   
#   Sort an array in-place. Refer to `numpy.sort` for full documentation.

# --- numpy.ndarray.take(self, indices, /, axis=None, out=None, mode='raise')
#   a.take(indices, axis=None, out=None, mode='raise')
#   
#   Return an array formed from the elements of `a` at the given indices.

# --- numpy.ndarray.view(self, /, *args, **kwargs)
#   a.view([dtype][, type])
#   
#   New view of array with the same data.

# --- numpy.result_type(*arrays_and_dtypes)
#   result_type(*arrays_and_dtypes)
#   
#   Returns the type that results from applying the NumPy

# --- numpy.sign(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True, signature=None)
#   sign(x, /, out=None, *, where=True, casting='same_kind', order='K', dtype=None, subok=True[, signature])
#   
#   Returns an element-wise indication of the sign of a number.

# --- numpy.zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   zeros(shape, dtype=None, order='C', *, device=None, like=None)
#   
#   Return a new array of given shape and type, filled with zeros.
```

## Inputs (arguments of `run`, in order)

- `X`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 2], [10, 5], [100, 3]

## Outputs (the value `run` returns; a tuple gives several outputs)

- `out_0`: float64 (double), 2-d array, e.g. shapes [20, 3], [50, 4], [150, 2], [10, 5], [100, 3]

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