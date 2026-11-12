Translate the computation `run(X)` from the module `target` into one C++17 program.

Library functions that ran are included below the example's own code, pruned to the statements that executed for the intended inputs. A branch reading `raise NotImplementedError('pruned: not executed (<condition>)')` was removed: do not implement it, but if its condition can be checked from the inputs, check it and fail as described below, so that such inputs fail loudly instead of giving a wrong result. A block that starts with the string 'kept: not executed in discovery, ...' never ran for the inputs tried, but its condition depends on data values, so implement it. Functions listed as left out are configuration or input-validation helpers; do not translate them.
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
        raise NotImplementedError('pruned: not executed (X.ndim != 2 or X.shape[0] < 2)')
    if not np.all(np.isfinite(X)):
        'kept: not executed in discovery, condition depends on data (not np.all(np.isfinite(X)))'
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
        raise NotImplementedError('pruned: not executed (type(obj) is not mu.ndarray)')
    return ufunc.reduce(obj, axis, bool, out, **passkwargs)

def partition(a, kth, axis=-1, kind='introselect', order=None):
    if axis is None:
        a = asanyarray(a).flatten()
        axis = -1
    else:
        raise NotImplementedError('pruned: not executed (not (axis is None))')
    a.partition(kth, axis=axis, kind=kind, order=order)
    return a

def sort(a, axis=-1, kind=None, order=None, *, stable=None, descending=np._NoValue):
    if axis is None:
        raise NotImplementedError('pruned: not executed (axis is None)')
    else:
        a = asanyarray(a).copy(order='K')
    if descending is not np._NoValue:
        raise NotImplementedError('pruned: not executed (descending is not np._NoValue)')
    else:
        a.sort(axis=axis, kind=kind, order=order, stable=stable)
    return a

def all(a, axis=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    return _wrapreduction_any_all(a, np.logical_and, 'all', axis, out, keepdims=keepdims, where=where)

def mean(a, axis=None, dtype=None, out=None, keepdims=np._NoValue, *, where=np._NoValue):
    kwargs = {}
    if keepdims is not np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is not np._NoValue)')
    if where is not np._NoValue:
        raise NotImplementedError('pruned: not executed (where is not np._NoValue)')
    if type(a) is not mu.ndarray:
        raise NotImplementedError('pruned: not executed (type(a) is not mu.ndarray)')
    return _methods._mean(a, axis=axis, dtype=dtype, out=out, **kwargs)

# ===== module numpy.lib._function_base_impl
import numpy as np
from numpy._core.fromnumeric import mean, partition

def _ureduce(a, func, keepdims=False, **kwargs):
    a = np.asanyarray(a)
    axis = kwargs.get('axis')
    out = kwargs.get('out')
    if keepdims is np._NoValue:
        raise NotImplementedError('pruned: not executed (keepdims is np._NoValue)')
    nd = a.ndim
    if axis is not None:
        raise NotImplementedError('pruned: not executed (axis is not None)')
    elif keepdims and out is not None:
        raise NotImplementedError('pruned: not executed (keepdims and out is not None)')
    r = func(a, **kwargs)
    if out is not None:
        raise NotImplementedError('pruned: not executed (out is not None)')
    if keepdims:
        raise NotImplementedError('pruned: not executed (keepdims)')
    return r

def median(a, axis=None, out=None, overwrite_input=False, keepdims=False):
    return _ureduce(a, func=_median, keepdims=keepdims, axis=axis, out=out, overwrite_input=overwrite_input)

def _median(a, axis=None, out=None, overwrite_input=False):
    a = np.asanyarray(a)
    if axis is None:
        sz = a.size
    else:
        raise NotImplementedError('pruned: not executed (not (axis is None))')
    if sz % 2 == 0:
        szh = sz // 2
        kth = [szh - 1, szh]
    else:
        kth = [(sz - 1) // 2]
    supports_nans = np.issubdtype(a.dtype, np.inexact) or a.dtype.kind in 'Mm'
    if supports_nans:
        kth.append(-1)
    if overwrite_input:
        raise NotImplementedError('pruned: not executed (overwrite_input)')
    else:
        part = partition(a, kth, axis=axis)
    if part.shape == ():
        'kept: not executed in discovery, condition depends on data (part.shape == ())'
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
        raise NotImplementedError('pruned: not executed (not issubclass_(arg2, generic))')
    return issubclass(arg1, arg2)

# ===== module numpy._core._methods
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
        raise NotImplementedError('pruned: not executed (isinstance(ret, mu.ndarray))')
    elif hasattr(ret, 'dtype'):
        if is_float16_result:
            raise NotImplementedError('pruned: not executed (is_float16_result)')
        else:
            ret = ret.dtype.type(ret / rcount)
    else:
        raise NotImplementedError("pruned: not executed (not (hasattr(ret, 'dtype')))")
    return ret

# ===== module numpy.lib._utils_impl
import numpy as np

def _median_nancheck(data, result, axis):
    if data.size == 0:
        'kept: not executed in discovery, condition depends on data (data.size == 0)'
        return result
    potential_nans = data.take(-1, axis=axis)
    n = np.isnan(potential_nans)
    if np.ma.isMaskedArray(n):
        'kept: not executed in discovery, condition depends on data (np.ma.isMaskedArray(n))'
        n = n.filled(False)
    if not n.any():
        return result
    'kept: not executed in discovery, condition depends on data (not (not n.any()))'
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
        raise NotImplementedError('pruned: not executed (initialdoc is None)')
    if note is None:
        raise NotImplementedError('pruned: not executed (note is None)')
    notesplit = re.split('\\n\\s*?Notes\\n\\s*?-----', inspect.cleandoc(initialdoc))
    notedoc = f'\n\nNotes\n-----\n{inspect.cleandoc(note)}\n'
    return ''.join(notesplit[:1] + [notedoc] + notesplit[1:])
ufunc_domain = {}
ufunc_fills = {}

class _DomainCheckInterval:

    def __init__(self, a, b):
        if a > b:
            'kept: not executed in discovery, condition depends on data (a > b)'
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
        raise NotImplementedError('pruned: not executed (dtype.names is not None)')
    elif dtype.subdtype:
        raise NotImplementedError('pruned: not executed (dtype.subdtype)')
    else:
        new_dtype = primitive_dtype
    if new_dtype == dtype:
        'kept: not executed in discovery, condition depends on data (new_dtype == dtype)'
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
        raise NotImplementedError('pruned: not executed (nested definition never called)')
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
            raise NotImplementedError('pruned: not executed (isinstance(data, MaskedArray) and data.shape != _data.shape)')
        if isinstance(data, cls) and subok and (not isinstance(data, MaskedConstant)):
            raise NotImplementedError('pruned: not executed (isinstance(data, cls) and subok and (not isinstance(data, MaskedConstant)))')
        else:
            _data = ndarray.view(_data, cls)
        if hasattr(data, '_mask') and (not isinstance(data, ndarray)):
            raise NotImplementedError("pruned: not executed (hasattr(data, '_mask') and (not isinstance(data, ndarray)))")
        mdtype = make_mask_descr(_data.dtype)
        if mask is nomask:
            raise NotImplementedError('pruned: not executed (mask is nomask)')
        else:
            if mask is None:
                raise NotImplementedError('pruned: not executed (mask is None)')
            if mask is True and mdtype == MaskType:
                raise NotImplementedError('pruned: not executed (mask is True and mdtype == MaskType)')
            elif mask is False and mdtype == MaskType:
                raise NotImplementedError('pruned: not executed (mask is False and mdtype == MaskType)')
            else:
                try:
                    mask = np.array(mask, copy=copy, dtype=mdtype)
                except TypeError:
                    raise NotImplementedError('pruned: not executed (TypeError never raised)')
            if mask.shape != _data.shape:
                'kept: not executed in discovery, condition depends on data (mask.shape != _data.shape)'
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
            else:
                raise NotImplementedError('pruned: not executed (not (_data._mask is nomask))')
        if fill_value is not None:
            raise NotImplementedError('pruned: not executed (fill_value is not None)')
        else:
            fill_value = getattr(data, '_fill_value', None)
            if fill_value is not None:
                raise NotImplementedError('pruned: not executed (fill_value is not None)')
        if hard_mask is None:
            _data._hardmask = getattr(data, '_hardmask', False)
        else:
            raise NotImplementedError('pruned: not executed (not (hard_mask is None))')
        _data._baseclass = _baseclass
        return _data

    def _update_from(self, obj):
        if isinstance(obj, ndarray):
            _baseclass = type(obj)
        else:
            raise NotImplementedError('pruned: not executed (not (isinstance(obj, ndarray)))')
        _optinfo = {}
        _optinfo.update(getattr(obj, '_optinfo', {}))
        _optinfo.update(getattr(obj, '_basedict', {}))
        if not isinstance(obj, MaskedArray):
            _optinfo.update(getattr(obj, '__dict__', {}))
        _fill_value = getattr(obj, '_fill_value', None)
        if _fill_value is not None and getattr(obj, 'dtype', None) != self.dtype:
            raise NotImplementedError("pruned: not executed (_fill_value is not None and getattr(obj, 'dtype', None) != self.dtype)")
        _dict = {'_fill_value': _fill_value, '_hardmask': getattr(obj, '_hardmask', False), '_sharedmask': getattr(obj, '_sharedmask', False), '_isfield': getattr(obj, '_isfield', False), '_baseclass': getattr(obj, '_baseclass', _baseclass), '_optinfo': _optinfo, '_basedict': _optinfo}
        self.__dict__.update(_dict)
        self.__dict__.update(_optinfo)

    def __array_finalize__(self, obj):
        self._update_from(obj)
        if isinstance(obj, ndarray):
            if obj.dtype.names is not None:
                raise NotImplementedError('pruned: not executed (obj.dtype.names is not None)')
            else:
                _mask = getmask(obj)
            if _mask is not nomask and obj.__array_interface__['data'][0] != self.__array_interface__['data'][0]:
                raise NotImplementedError("pruned: not executed (_mask is not nomask and obj.__array_interface__['data'][0] != self.__array_interface__['data'][0])")
            else:
                _mask = _mask.view()
        else:
            raise NotImplementedError('pruned: not executed (not (isinstance(obj, ndarray)))')
        self._mask = _mask
        if self._mask is not nomask:
            try:
                self._mask = self._mask.reshape(self.shape)
            except ValueError:
                raise NotImplementedError('pruned: not executed (ValueError never raised)')
            except (TypeError, AttributeError):
                raise NotImplementedError('pruned: not executed ((TypeError, AttributeError) never raised)')
        if self._fill_value is not None:
            raise NotImplementedError('pruned: not executed (self._fill_value is not None)')
        elif self.dtype.names is not None:
            raise NotImplementedError('pruned: not executed (self.dtype.names is not None)')

    def view(self, dtype=None, type=None, fill_value=None):
        if type is None and (isinstance(dtype, builtins.type) and issubclass(dtype, ndarray)):
            type = dtype
            dtype = None
        output = super().view(*[a for a in (dtype, type) if a is not None])
        if getattr(output, '_fill_value', None) is not None:
            raise NotImplementedError("pruned: not executed (getattr(output, '_fill_value', None) is not None)")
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
        else:
            raise NotImplementedError('pruned: not executed (not (not self.__has_singleton()))')

    def __setattr__(self, attr, value):
        if not self.__has_singleton():
            return super().__setattr__(attr, value)
        else:
            raise NotImplementedError('pruned: not executed (not (not self.__has_singleton()))')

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
            raise NotImplementedError('pruned: not executed (nested definition never called)')
    else:

        def wrapper(a, *args, **params):
            raise NotImplementedError('pruned: not executed (nested definition never called)')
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
        raise NotImplementedError('pruned: not executed (nested definition never called)')
    del wrapper.__wrapped__
    try:
        signature = inspect.signature(func)
    except ValueError:
        raise NotImplementedError('pruned: not executed (ValueError never raised)')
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
from ._multiarray_umath import _populate_finfo_constants

class finfo:

    def __new__(cls, dtype):
        if dtype is None:
            raise NotImplementedError('pruned: not executed (dtype is None)')
        try:
            obj = cls._finfo_cache.get(dtype)
            if obj is not None:
                raise NotImplementedError('pruned: not executed (obj is not None)')
        except TypeError:
            raise NotImplementedError('pruned: not executed (TypeError never raised)')
        try:
            dtype = numeric.dtype(dtype)
        except TypeError:
            raise NotImplementedError('pruned: not executed (TypeError never raised)')
        obj = cls._finfo_cache.get(dtype)
        if obj is not None:
            return obj
        dtypes = [dtype]
        newdtype = numeric.result_type(dtype)
        if newdtype is not dtype:
            raise NotImplementedError('pruned: not executed (newdtype is not dtype)')
        obj = cls._finfo_cache.get(dtype)
        if obj is not None:
            raise NotImplementedError('pruned: not executed (obj is not None)')
        sctype = newdtype.type
        if sctype is not None and (not issubclass(sctype, numeric.floating)):
            raise NotImplementedError('pruned: not executed (sctype is not None and (not issubclass(sctype, numeric.floating)))')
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
            raise NotImplementedError('pruned: not executed (TypeError never raised)')
        self.kind = self.dtype.kind
        self.bits = self.dtype.itemsize * 8
        self.key = f'{self.kind}{self.bits}'
        if self.kind not in 'iu':
            raise NotImplementedError("pruned: not executed (self.kind not in 'iu')")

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
        'kept: not executed in discovery, condition depends on data (ufunc.nout == 0)'
        out_args = ', /, out=()'
    elif ufunc.nout == 1:
        out_args = ', /, out=None'
    else:
        'kept: not executed in discovery, condition depends on data (not (ufunc.nout == 1))'
        out_args = '[, {positional}], / [, out={default}]'.format(positional=', '.join((f'out{i + 1}' for i in range(ufunc.nout))), default=repr((None,) * ufunc.nout))
    kwargs = ", casting='same_kind', order='K', dtype=None, subok=True"
    if ufunc.signature is None:
        kwargs = f', where=True{kwargs}[, signature]'
    else:
        raise NotImplementedError('pruned: not executed (not (ufunc.signature is None))')
    return f'{ufunc.__name__}({in_args}{out_args}, *{kwargs})'

# ===== module numpy._utils
def set_module(module):

    def decorator(func):
        if module is not None:
            if isinstance(func, type):
                try:
                    func._module_source = func.__module__
                except AttributeError:
                    raise NotImplementedError('pruned: not executed (AttributeError never raised)')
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
            raise NotImplementedError('pruned: not executed (nested definition never called)')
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

# ===== Functions called only from kept branches (never ran in discovery; whole)
# numpy.ma.core.reshape
def reshape(a, new_shape, order='C'):
    try:
        return a.reshape(new_shape, order=order)
    except AttributeError:
        _tmp = np.asarray(a).reshape(new_shape, order=order)
        return _tmp.view(MaskedArray)

# numpy.ma.core.resize
def resize(x, new_shape):
    m = getmask(x)
    if m is not nomask:
        m = np.resize(m, new_shape)
    result = np.resize(x, new_shape).view(get_masked_subclass(x))
    if result.ndim:
        result._mask = m
    return result

# ===== Left out on purpose (configuration and validation helpers; inputs are already valid):
# numpy._core._ufunc_config.errstate.__call__, numpy._core._ufunc_config.errstate.__init__, numpy._core.fromnumeric._all_dispatcher, numpy._core.fromnumeric._mean_dispatcher, numpy._core.fromnumeric._partition_dispatcher, numpy._core.fromnumeric._sort_dispatcher, numpy._core.multiarray.empty_like, numpy._core.multiarray.result_type, numpy.lib._function_base_impl._median_dispatcher

# ===== Compiled functions called by the code above (C/Cython, no Python source)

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