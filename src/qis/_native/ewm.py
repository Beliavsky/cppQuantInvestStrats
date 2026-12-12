"""Native paths of qis.models.linear.ewm.compute_ewm and compute_ewm_vol.

The C++ core runs the EWM recursion (and for compute_ewm_vol the squaring, annualisation and
square root); validation, seeds that are means or variances (numpy summation order), mean
adjustment, the warm-up rule and the annualisation factor are computed by the qis functions the
Python path uses, so the results are those of the Python path. Each function returns None for an
input it does not cover, and the caller then runs its Python code.
"""
from typing import Optional, Tuple, Union

import numpy as np
import pandas as pd

from qis import _native

_SEED_GIVEN, _SEED_ZERO, _SEED_FIRST = 0, 1, 2


def _float64_2d(data) -> Optional[Tuple[np.ndarray, bool]]:
    """(values as a 2-d float64 array, is_1d) for a float64 DataFrame / Series / ndarray"""
    if isinstance(data, pd.DataFrame):
        if not all(dtype == np.float64 for dtype in data.dtypes):
            return None
        return data.to_numpy(), False
    if isinstance(data, pd.Series):
        if data.dtype != np.float64:
            return None
        return data.to_numpy().reshape(-1, 1), True
    if isinstance(data, np.ndarray) and data.dtype == np.float64 and data.ndim in (1, 2):
        return (data.reshape(-1, 1), True) if data.ndim == 1 else (data, False)
    return None


def _wrap(values: np.ndarray, data, is_1d: bool):
    """the result in the type of data (_wrap_like of qis)"""
    if isinstance(data, pd.DataFrame):
        return pd.DataFrame(values, index=data.index, columns=data.columns, copy=False)
    if isinstance(data, pd.Series):
        return pd.Series(values[:, 0], index=data.index, name=data.name, copy=False)
    return values[:, 0].copy() if is_1d else values


def _per_column(value, n: int, is_1d: bool) -> Optional[np.ndarray]:
    """a scalar or array decay / seed as one float64 per column (the broadcasting of
    _kernel_args); None when it does not broadcast (the Python path then raises)"""
    v = np.asarray(value, dtype=float)
    if is_1d:
        flat = v.reshape(-1)
        if flat.size < 1:
            return None
        return np.array([flat[0]], dtype=float)
    try:
        return np.ascontiguousarray(np.broadcast_to(v, (n,)), dtype=float)
    except ValueError:
        return None


def _nan_backfill_code(nan_backfill) -> Optional[int]:
    from qis.models.linear.ewm import NanBackfill
    codes = {NanBackfill.FFILL: 1, NanBackfill.DEFLATED_FFILL: 2, NanBackfill.ZERO_FILL: 3,
             NanBackfill.NAN_FILL: 4}
    return codes.get(nan_backfill)


def native_compute_ewm(data, span, ewm_lambda, init_value, init_type, is_unit_vol_scaling,
                       nan_backfill) -> Optional[Union[pd.DataFrame, pd.Series, np.ndarray]]:
    """compute_ewm on the native path.

    Args:
        data: as in ``compute_ewm``.
        span: as in ``compute_ewm``.
        ewm_lambda: as in ``compute_ewm``.
        init_value: as in ``compute_ewm``.
        init_type: as in ``compute_ewm``.
        is_unit_vol_scaling: as in ``compute_ewm``.
        nan_backfill: as in ``compute_ewm``.

    Returns:
        The EWM, equal to that of the Python path, or None when the input is not covered.
    """
    if not _native.enabled():
        return None
    arr = _float64_2d(data)
    if arr is None or arr[0].shape[0] == 0 or arr[0].shape[1] == 0:
        return None
    x, is_1d = arr
    import qis.models.linear.ewm as ewm
    nb = _nan_backfill_code(nan_backfill)
    if nb is None:
        return None
    decay = ewm._to_decay(span=span, ewm_lambda=ewm_lambda)  # validates as the Python path
    if is_1d and np.asarray(decay).size != 1:
        return None
    lambdas = _per_column(decay, x.shape[1], is_1d)
    if lambdas is None:
        return None
    seeds = np.zeros(1)
    if init_value is None:
        ewm._check_mean_init_type(init_type=init_type, name='compute_ewm')
        if init_type == ewm.InitType.ZERO:
            seed_type = _SEED_ZERO
        elif init_type == ewm.InitType.X0:
            seed_type = _SEED_FIRST
        else:  # the MEAN seed, with numpy's summation
            seed_type = _SEED_GIVEN
            finite = ewm.npo.to_finite_np(data=x[:, 0] if is_1d else x, fill_value=np.nan)
            seeds = _per_column(ewm.set_init_dim1(data=finite, init_type=init_type),
                                x.shape[1], is_1d)
    else:
        seed_type = _SEED_GIVEN
        seeds = _per_column(init_value, x.shape[1], is_1d)
    if seeds is None:
        return None
    try:
        out = _native.ext.ewm(x, lambdas, seeds, seed_type, nb, False, bool(is_unit_vol_scaling),
                              None, False)
    except _native.Unsupported:
        return None
    return _wrap(out, data, is_1d)


def native_compute_ewm_vol(data, span, ewm_lambda, mean_adj_type, init_type, init_value, apply_sqrt,
                           annualize, annualization_factor, vol_floor_quantile, warmup_period,
                           nan_backfill) -> Optional[Union[pd.DataFrame, pd.Series, np.ndarray]]:
    """compute_ewm_vol on the native path (vol_floor_quantile is left to the Python path).

    Args:
        data: as in ``compute_ewm_vol``.
        span: as in ``compute_ewm_vol``.
        ewm_lambda: as in ``compute_ewm_vol``.
        mean_adj_type: as in ``compute_ewm_vol``.
        init_type: as in ``compute_ewm_vol``.
        init_value: as in ``compute_ewm_vol``.
        apply_sqrt: as in ``compute_ewm_vol``.
        annualize: as in ``compute_ewm_vol``.
        annualization_factor: as in ``compute_ewm_vol``.
        vol_floor_quantile: as in ``compute_ewm_vol``; not None means not covered.
        warmup_period: as in ``compute_ewm_vol``.
        nan_backfill: as in ``compute_ewm_vol``.

    Returns:
        The EWM volatility (or variance), equal to that of the Python path, or None when the input
        is not covered.
    """
    if not _native.enabled() or vol_floor_quantile is not None:
        return None
    arr = _float64_2d(data)
    if arr is None or arr[0].shape[0] == 0 or arr[0].shape[1] == 0:
        return None
    x, is_1d = arr
    import qis.models.linear.ewm as ewm
    nb = _nan_backfill_code(nan_backfill)
    if nb is None:
        return None
    decay = ewm._to_decay(span=span, ewm_lambda=ewm_lambda)
    if is_1d and np.asarray(decay).size != 1:
        return None
    lambdas = _per_column(decay, x.shape[1], is_1d)
    if lambdas is None:
        return None
    a = None  # the finite (and mean-adjusted) input of the Python path, when it is needed
    if mean_adj_type != ewm.MeanAdjType.NONE:
        a = ewm.npo.to_finite_np(data=data, fill_value=np.nan)
        a = ewm.compute_rolling_mean_adj(data=a, mean_adj_type=mean_adj_type, ewm_lambda=decay,
                                         init_type=ewm._mean_init_type(init_type),
                                         nan_backfill=nan_backfill)
        a = np.asarray(a, dtype=float)
        x = a.reshape(-1, 1) if is_1d else a
    seeds = np.zeros(1)
    if init_value is None:
        if init_type == ewm.InitType.ZERO:
            seed_type = _SEED_ZERO
        elif init_type == ewm.InitType.X0:
            seed_type = _SEED_FIRST
        else:  # MEAN / VAR seeds of the squares, with numpy's summation
            if a is None:
                a = ewm.npo.to_finite_np(data=data, fill_value=np.nan)
            seed_type = _SEED_GIVEN
            seeds = _per_column(ewm._second_moment_init(x=a, y=a, init_type=init_type),
                                x.shape[1], is_1d)
    else:
        seed_type = _SEED_GIVEN
        seeds = _per_column(init_value, x.shape[1], is_1d)
    if seeds is None:
        return None
    scale = None
    if annualize or annualization_factor is not None:
        scale = annualization_factor
        if scale is None:
            if isinstance(data, (pd.DataFrame, pd.Series)):
                scale = ewm.infer_annualisation_factor_from_df(data=data)
            else:
                return None  # the Python path warns and uses 1.0
    in_kernel = warmup_period is None
    try:
        out = _native.ext.ewm(x, lambdas, seeds, seed_type, nb, True, False,
                              None if scale is None or not in_kernel else float(scale),
                              bool(apply_sqrt) and in_kernel)
    except _native.Unsupported:
        return None
    if not in_kernel:  # the warm-up rule, annualisation and root as on the Python path
        values = out[:, 0] if is_1d else out
        values = ewm.npo.set_nans_for_warmup_period(a=values, warmup_period=warmup_period)
        if scale is not None:
            values = scale * values
        if apply_sqrt:
            values = np.sqrt(values)
        out = np.asarray(values).reshape(-1, 1) if is_1d else np.asarray(values)
    return _wrap(out, data, is_1d)
