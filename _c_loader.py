"""
Optional C-accelerated numerical kernels with automatic fallback.

The compiled extension (_mcff_core) is built from _mcff_core.c via setup.py.
When the shared library is not available (e.g. no C toolchain at install
time), the SciPy-based implementations below are used.
"""

import ctypes
import glob
import os
import sys

import numpy as np

HAVE_C_KERNEL = False
_lib = None

_here = os.path.dirname(os.path.abspath(__file__))
if sys.platform.startswith("win"):
    _candidates = glob.glob(os.path.join(_here, "_mcff_core*.pyd")) + \
                  glob.glob(os.path.join(_here, "_mcff_core*.dll"))
else:
    _candidates = glob.glob(os.path.join(_here, "_mcff_core*.so"))

_ext_path = _candidates[0] if _candidates else None

try:
    if _ext_path is not None:
        _lib = ctypes.CDLL(_ext_path)
        _ptr = np.ctypeslib.ndpointer

        _lib.resample_linear_extrap.restype = None
        _lib.resample_linear_extrap.argtypes = [
            _ptr(dtype=np.float64, flags="C_CONTIGUOUS"),
            _ptr(dtype=np.float64, flags="C_CONTIGUOUS"),
            ctypes.c_ssize_t,
            _ptr(dtype=np.float64, flags="C_CONTIGUOUS"),
            _ptr(dtype=np.float64, flags="C_CONTIGUOUS"),
            ctypes.c_ssize_t,
        ]

        _lib.pooled_sse_sst.restype = None
        _lib.pooled_sse_sst.argtypes = [
            _ptr(dtype=np.float64, flags="C_CONTIGUOUS"),
            _ptr(dtype=np.float64, flags="C_CONTIGUOUS"),
            ctypes.c_ssize_t,
            ctypes.c_double,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        HAVE_C_KERNEL = True
except (OSError, AttributeError):
    _lib = None
    HAVE_C_KERNEL = False


def _as_float64(a):
    return np.ascontiguousarray(a, dtype=np.float64)


def resample_linear_extrap(x, y, q):
    """Piecewise-linear interpolation of (x, y) at q with end-segment
    extrapolation; x must be strictly increasing."""
    x = _as_float64(x)
    y = _as_float64(y)
    q = _as_float64(q)
    out = np.empty(q.shape, dtype=np.float64)

    if HAVE_C_KERNEL:
        _lib.resample_linear_extrap(x, y, x.size, q, out, q.size)
        return out

    n = x.size
    if n < 2:
        out.fill(y[0] if n == 1 else 0.0)
        return out

    from scipy.interpolate import interp1d
    f = interp1d(x, y, kind="linear", bounds_error=False, fill_value="extrapolate")
    out[...] = f(q)
    return out


def pooled_sse_sst(y_true, y_pred):
    """Single-pass pooled SSE and SST (about the mean of y_true)."""
    y_true = _as_float64(y_true)
    y_pred = _as_float64(y_pred)
    mean_true = float(np.mean(y_true))

    if HAVE_C_KERNEL:
        sse = ctypes.c_double(0.0)
        sst = ctypes.c_double(0.0)
        _lib.pooled_sse_sst(y_true, y_pred, y_true.size, mean_true,
                            ctypes.byref(sse), ctypes.byref(sst))
        return sse.value, sst.value

    err = y_true - y_pred
    dev = y_true - mean_true
    return float(np.sum(err * err)), float(np.sum(dev * dev))
