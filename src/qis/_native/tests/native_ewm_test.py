"""The native (C++) paths of compute_ewm and compute_ewm_vol give the results of the Python paths.

Each case runs the function with the native path switched off and on, on returns of the frozen
synthetic panel (ragged starts, gaps, a delisted tail) as a DataFrame, a Series and arrays.
"""
import numpy as np
import pandas as pd
import pytest

import qis._native as native
from qis.datasets.synthetic import generate_synthetic_universe
from qis.models.linear.ewm import (InitType, MeanAdjType, NanBackfill, compute_ewm,
                                   compute_ewm_vol)
from qis.perfstats.returns import to_returns

pytestmark = pytest.mark.skipif(not native.available(),
                                reason=f'native extension not built: {native.import_error()}')


@pytest.fixture(scope='module')
def returns() -> pd.DataFrame:
    native.set_enabled(False)
    try:
        # no forward fill: the gaps and the delisted tail stay missing, so the NanBackfill
        # policies are exercised
        return to_returns(generate_synthetic_universe().prices, ffill_nans=False)
    finally:
        native.set_enabled(None)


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
    """same container, index, columns and values (bit-identical expected; a few ulps allowed)"""
    assert type(got) is type(ref)
    if isinstance(ref, pd.DataFrame):
        pd.testing.assert_frame_equal(got, ref, check_exact=False, rtol=1e-14, atol=0.0)
    elif isinstance(ref, pd.Series):
        pd.testing.assert_series_equal(got, ref, check_exact=False, rtol=1e-14, atol=0.0)
    else:
        assert got.shape == ref.shape
        np.testing.assert_allclose(got, ref, rtol=1e-14, atol=0.0, equal_nan=True)


EWM_CASES = [dict(span=30), dict(ewm_lambda=0.95), dict(span=10, init_type=InitType.ZERO),
             dict(span=20, init_type=InitType.MEAN), dict(ewm_lambda=0.9, init_value=0.01),
             dict(span=np.arange(5.0, 15.0)), dict(ewm_lambda=np.linspace(0.8, 0.98, 10)),
             dict(span=10, is_unit_vol_scaling=True, init_type=InitType.ZERO),
             dict(ewm_lambda=0.95, nan_backfill=NanBackfill.DEFLATED_FFILL),
             dict(ewm_lambda=0.95, nan_backfill=NanBackfill.ZERO_FILL),
             dict(ewm_lambda=0.95, nan_backfill=NanBackfill.NAN_FILL),
             dict(span=25, init_value=np.linspace(-0.01, 0.01, 10))]

VOL_CASES = [dict(), dict(span=40), dict(span=40, mean_adj_type=MeanAdjType.EWMA),
             dict(span=40, mean_adj_type=MeanAdjType.INSAMPLE),
             dict(span=40, mean_adj_type=MeanAdjType.EXPANDING),
             dict(span=30, init_type=InitType.ZERO), dict(span=30, init_type=InitType.MEAN),
             dict(span=30, init_type=InitType.VAR), dict(span=30, init_value=1e-4),
             dict(span=20, annualize=True), dict(span=20, annualization_factor=52.0),
             dict(span=20, apply_sqrt=False), dict(span=20, warmup_period=30),
             dict(span=20, warmup_period=30, annualize=True),
             dict(span=20, vol_floor_quantile=0.16, vol_floor_quantile_roll_period=260),
             dict(ewm_lambda=0.97, nan_backfill=NanBackfill.NAN_FILL),
             dict(span=np.arange(10.0, 20.0))]


@pytest.mark.parametrize('kwargs', EWM_CASES)
def test_compute_ewm(returns, kwargs):
    ref, got = both(compute_ewm, returns, **kwargs)
    assert_same(got, ref)


@pytest.mark.parametrize('kwargs', VOL_CASES)
def test_compute_ewm_vol(returns, kwargs):
    ref, got = both(compute_ewm_vol, returns, **kwargs)
    assert_same(got, ref)


def test_series_and_arrays(returns):
    s = returns.iloc[:, 2]
    for func, kwargs in [(compute_ewm, dict(span=15)), (compute_ewm_vol, dict(span=15)),
                         (compute_ewm_vol, dict(span=15, mean_adj_type=MeanAdjType.EWMA))]:
        for data in (s, s.to_numpy(), returns.to_numpy(), np.ascontiguousarray(returns.to_numpy())):
            ref, got = both(func, data, **kwargs)
            assert_same(got, ref)


def test_errors_are_those_of_python(returns):
    for kwargs in [dict(span=0.5), dict(ewm_lambda=1.5), dict(init_type=InitType.VAR)]:
        for flag in (False, True):
            native.set_enabled(flag)
            try:
                with pytest.raises(ValueError):
                    compute_ewm(returns, **kwargs)
            finally:
                native.set_enabled(None)


def test_native_path_is_taken(returns, monkeypatch):
    calls = []
    original = native.ext.ewm

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(native.ext, 'ewm', spy)
    native.set_enabled(True)
    try:
        compute_ewm(returns, span=30)
        compute_ewm_vol(returns, span=30)
    finally:
        native.set_enabled(None)
    assert len(calls) == 2
