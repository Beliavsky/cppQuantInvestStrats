"""Native path of qis.perfstats.returns.to_returns.

``native_to_returns`` computes ``to_returns`` with the C++ core for float64 prices on a sorted
index and returns None for every other input, on which the caller runs its Python code. The
calendar logic stays in Python: the frequency check, validation and resampling schedule are those
of ``qis.utils.df_freq.df_asfreq`` (computed by the same functions), and the C++ core does the
forward fill, the reindex onto the schedule and the return arithmetic.
"""
from typing import Optional, Union

import numpy as np
import pandas as pd

from qis import _native


def _return_type_code(return_type, is_log_returns: bool) -> Optional[int]:
    """code of the C++ ReturnType (member order of ReturnTypes), None if not covered"""
    from qis.perfstats.config import ReturnTypes
    if return_type == ReturnTypes.LOG or is_log_returns:
        return 2
    codes = {ReturnTypes.RELATIVE: 1, ReturnTypes.DIFFERENCE: 3, ReturnTypes.LEVEL: 4,
             ReturnTypes.LEVEL0: 5}
    return codes.get(return_type)


def _float64_frame(prices) -> Optional[pd.DataFrame]:
    """the prices as a DataFrame when they are a float64 Series / DataFrame, else None"""
    if isinstance(prices, pd.Series):
        if prices.dtype != np.float64:
            return None
        return prices.to_frame()
    if isinstance(prices, pd.DataFrame):
        if not all(dtype == np.float64 for dtype in prices.dtypes):
            return None
        return prices
    return None


_TICKS_PER_DAY = {'s': 86_400, 'ms': 86_400_000, 'us': 86_400_000_000, 'ns': 86_400_000_000_000}


def _native_schedule(index: pd.DatetimeIndex, freq: str, include_start_date: bool,
                     include_end_date: bool) -> Optional[pd.DatetimeIndex]:
    """generate_dates_schedule over the span of a tz-naive index, computed by the C++ calendar.

    The index equals the one of qis.utils.dates.generate_dates_schedule (pandas.bdate_range over
    the normalised first and last dates): same dates and unit, and the offset as its freq when
    no date was added to the offset range. None when the native calendar does not cover the
    case (a tz-aware index, an unsupported alias), which the caller then computes with pandas.
    """
    # pandas keeps the unit of a 'us' or 'ns' index for every alias, but returns 'us' business-day
    # schedules for 's' and 'ms' indexes: those are left to pandas
    if index.tz is not None or index.unit not in ('us', 'ns'):
        return None
    ticks = _TICKS_PER_DAY[index.unit]
    i8 = index.asi8
    try:
        days, is_offset_range = _native.ext.dates_schedule(int(i8[0] // ticks),
                                                           int(i8[-1] // ticks), str(freq),
                                                           bool(include_start_date),
                                                           bool(include_end_date))
    except _native.Unsupported:
        return None
    if len(days) == 0:
        return None
    values = (days * ticks).view(f'M8[{index.unit}]')
    try:
        offset = pd.tseries.frequencies.to_offset(freq) if is_offset_range else None
        array = pd.arrays.DatetimeArray._simple_new(values, freq=offset, dtype=values.dtype)
        return pd.DatetimeIndex._simple_new(array, name=None)
    except Exception:  # private pandas constructors changed: use the pandas schedule
        return None


def native_to_returns(prices: Union[pd.Series, pd.DataFrame],
                      is_log_returns: bool,
                      return_type,
                      freq: Optional[str],
                      include_start_date: bool,
                      include_end_date: bool,
                      ffill_nans: bool,
                      drop_first: bool,
                      is_first_zero: bool
                      ) -> Optional[Union[pd.Series, pd.DataFrame]]:
    """to_returns on the native path.

    Args:
        prices: as in ``to_returns``.
        is_log_returns: as in ``to_returns``.
        return_type: as in ``to_returns``.
        freq: as in ``to_returns``.
        include_start_date: as in ``to_returns``.
        include_end_date: as in ``to_returns``.
        ffill_nans: as in ``to_returns``.
        drop_first: as in ``to_returns``.
        is_first_zero: as in ``to_returns``.

    Returns:
        The returns, equal to those of the Python implementation, or None when the input is not
        covered (the native extension missing or disabled, non-float64 data, an unsorted or
        empty panel, an unrecognised return type) so that the caller computes them in Python.
    """
    if not _native.enabled():
        return None
    df = _float64_frame(prices)
    if df is None or df.shape[0] == 0 or df.shape[1] == 0:
        return None
    if not df.index.is_monotonic_increasing:
        return None
    rt = _return_type_code(return_type, is_log_returns)
    if rt is None:
        return None
    x = df.to_numpy()
    ext = _native.ext
    try:
        if freq is None:
            out = ext.returns(x, rt, bool(ffill_nans), bool(is_first_zero))
            index = df.index
        else:
            if not isinstance(df.index, pd.DatetimeIndex) or not df.index.is_unique:
                # the Python path raises the calendar-index error, or pandas' reindex error on
                # duplicate dates
                return None
            import qis.utils.dates as da
            import qis.utils.df_freq as dff
            # the steps of df_asfreq, by its own functions
            dff.validate_calendar_index(df, argument_name="df")
            inferred = None
            if len(df.index) >= 3:
                try:
                    inferred = dff._infer_freq(df.index)
                except (TypeError, ValueError):
                    inferred = None
            if inferred is not None and inferred == freq:
                # df_asfreq returns the panel unchanged, without filling
                out = ext.returns(x, rt, False, bool(is_first_zero))
                index = df.index
            else:
                schedule = _native_schedule(df.index, freq, include_start_date, include_end_date)
                if schedule is None:
                    period = da.get_time_period(df=df, tz=None)
                    schedule = da.generate_dates_schedule(time_period=period,
                                                          freq=freq,
                                                          include_start_date=include_start_date,
                                                          include_end_date=include_end_date)
                if schedule.empty or schedule.tz != df.index.tz:
                    return None
                schedule = schedule.rename(df.index.name)
                dst = schedule.as_unit(df.index.unit).asi8
                out = ext.reindex_ffill_returns(df.index.asi8, x, dst, bool(ffill_nans), rt,
                                                bool(is_first_zero))
                index = schedule
    except _native.Unsupported:
        return None
    if drop_first and not is_first_zero:
        out = out[1:]
        index = index[1:]
    if isinstance(prices, pd.Series):
        return pd.Series(out[:, 0], index=index, name=prices.name, copy=False)
    return pd.DataFrame(out, index=index, columns=df.columns, copy=False)
