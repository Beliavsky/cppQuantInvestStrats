"""The native (C++) path of to_returns gives the results of the Python path.

Every case runs to_returns twice, with the native path switched off and on, on the frozen
synthetic panel (ragged starts, missing observations, stale prices, a delisted tail) and on
edited copies of it. Inputs the native path does not cover must reach the Python code.
"""
import numpy as np
import pandas as pd
import pytest

import qis._native as native
from qis.datasets.synthetic import generate_synthetic_universe
from qis.perfstats.config import ReturnTypes
from qis.perfstats.returns import to_returns

pytestmark = pytest.mark.skipif(not native.available(),
                                reason=f'native extension not built: {native.import_error()}')


@pytest.fixture(scope='module')
def prices() -> pd.DataFrame:
    return generate_synthetic_universe().prices


def both(func, *args, **kwargs):
    """func evaluated with the native path off and on"""
    native.set_enabled(False)
    try:
        ref = func(*args, **kwargs)
    finally:
        native.set_enabled(None)
    native.set_enabled(True)
    try:
        got = func(*args, **kwargs)
    finally:
        native.set_enabled(None)
    return ref, got


def assert_same(got, ref):
    """equal frames or series: index, columns, dtypes and values (a few ulps for log returns)"""
    if isinstance(ref, pd.Series):
        pd.testing.assert_series_equal(got, ref, check_exact=False, rtol=1e-14, atol=0.0)
    else:
        pd.testing.assert_frame_equal(got, ref, check_exact=False, rtol=1e-14, atol=0.0)


RETURN_CASES = [dict(),
                dict(is_log_returns=True),
                dict(return_type=ReturnTypes.LOG),
                dict(return_type=ReturnTypes.DIFFERENCE),
                dict(return_type=ReturnTypes.LEVEL),
                dict(return_type=ReturnTypes.LEVEL0),
                dict(ffill_nans=False),
                dict(drop_first=True),
                dict(is_first_zero=True),
                dict(is_first_zero=True, drop_first=True),
                dict(is_log_returns=True, ffill_nans=False, is_first_zero=True)]

FREQS = ['B', 'D', 'W-WED', 'W-FRI', 'ME', 'BME', 'MS', 'QE', 'QE-NOV', 'QS', 'YE', 'BYE', 'SE',
         'M-FRI', 'Q-FRI', 'Q-3FRI', '2W-FRI', 'WOM-3FRI']


@pytest.mark.parametrize('kwargs', RETURN_CASES)
def test_no_resampling(prices, kwargs):
    ref, got = both(to_returns, prices, **kwargs)
    assert_same(got, ref)


@pytest.mark.parametrize('freq', FREQS)
@pytest.mark.parametrize('kwargs', [dict(), dict(is_log_returns=True, ffill_nans=False),
                                    dict(include_start_date=True, include_end_date=True),
                                    dict(drop_first=True, return_type=ReturnTypes.DIFFERENCE)])
def test_resampling(prices, freq, kwargs):
    ref, got = both(to_returns, prices, freq=freq, **kwargs)
    assert_same(got, ref)


def test_frequency_equal_to_inferred_keeps_the_panel(prices):
    # df_asfreq returns a panel already at freq unchanged (no fill)
    monthly = prices.resample('ME').last()
    ref, got = both(to_returns, monthly, freq='ME', ffill_nans=True)
    assert_same(got, ref)


def test_series_and_names(prices):
    s = prices.iloc[:, 3].rename('asset')
    for kwargs in [dict(), dict(freq='ME'), dict(is_log_returns=True, drop_first=True)]:
        ref, got = both(to_returns, s, **kwargs)
        assert isinstance(got, pd.Series)
        assert_same(got, ref)
    named = prices.copy()
    named.index.name = 'date'
    named.columns.name = 'instrument'
    ref, got = both(to_returns, named, freq='QE')
    assert_same(got, ref)


def test_infinite_and_non_positive_prices(prices):
    edited = prices.copy()
    edited.iloc[100, 0] = np.inf
    edited.iloc[200, 1] = -np.inf
    edited.iloc[300, 2] = 0.0
    edited.iloc[400, 3] = -5.0
    for kwargs in RETURN_CASES:
        ref, got = both(to_returns, edited, **kwargs)
        assert_same(got, ref)


def test_timezone_and_integer_index(prices):
    tz = prices.tz_localize('UTC')
    for kwargs in [dict(), dict(freq='ME')]:
        ref, got = both(to_returns, tz, **kwargs)
        assert_same(got, ref)
    ranged = prices.reset_index(drop=True)  # no calendar: fine without resampling
    ref, got = both(to_returns, ranged)
    assert_same(got, ref)


def test_uncovered_inputs_use_python(prices):
    # unsorted index, integer dtype and an all-missing column take the Python path or agree
    cases = [prices.iloc[::-1], (prices.fillna(1.0) * 100).astype(np.int64),
             prices.assign(empty=np.nan), prices.iloc[:0]]
    for case in cases:
        ref, got = both(to_returns, case)
        assert_same(got, ref)


def test_duplicate_dates(prices):
    # without resampling duplicates are fine; with resampling both paths raise pandas' error
    dup = prices.iloc[[0] + list(range(60))]  # first date twice, two month ends
    ref, got = both(to_returns, dup)
    assert_same(got, ref)
    for flag in (False, True):
        native.set_enabled(flag)
        try:
            with pytest.raises(ValueError, match='duplicate labels'):
                to_returns(dup, freq='ME')
        finally:
            native.set_enabled(None)


def test_native_path_is_taken(prices, monkeypatch):
    # the native path must actually run for covered inputs (guards against a silent fallback)
    calls = []
    original = native.ext.reindex_ffill_returns

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(native.ext, 'reindex_ffill_returns', spy)
    native.set_enabled(True)
    try:
        to_returns(prices, freq='ME')
    finally:
        native.set_enabled(None)
    assert calls == [1]
