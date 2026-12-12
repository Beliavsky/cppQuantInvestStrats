"""The native (C++) calendar gives the schedules of qis.utils.dates.generate_dates_schedule.

The C++ schedule replaces the pandas one only on the native path of to_returns; it must agree
with it, date for date, with the same unit and index freq, for every alias it accepts, and it
must decline (Unsupported) the aliases it does not cover.
"""
import itertools

import numpy as np
import pandas as pd
import pytest

import qis._native as native
import qis.utils.dates as da
from qis._native.returns import _native_schedule

pytestmark = pytest.mark.skipif(not native.available(),
                                reason=f'native extension not built: {native.import_error()}')

COVERED = ['D', 'B', 'W', 'W-MON', 'W-WED', 'W-FRI', 'W-SUN', '2W-FRI', '3W-TUE', 'ME', '2ME',
           '3ME', 'BME', 'MS', 'BMS', 'QE', 'QE-NOV', 'QE-JAN', '2QE', 'BQE', 'BQE-MAR', 'QS',
           'QS-FEB', 'YE', 'YE-JUN', 'BYE', 'YS', 'YS-JUL', 'WOM-1MON', 'WOM-3FRI', 'WOM-4WED',
           'M-FRI', 'Q-FRI', 'Q-3FRI', '5D', '2B']
DECLINED = ['SE', 'h', 'H', 'M', 'Q', 'Y', 'A', 'BM', 'BQ', 'D_8H', 'C', 'min', 'W-XYZ', 'QE-FOO',
            'WOM-5FRI', 'WOM-3SAT', 'ME-JAN']

# start dates on every weekday, month and quarter ends, a leap day and a year end
STARTS = pd.to_datetime(['2019-12-30', '2019-12-31', '2020-01-01', '2020-01-03', '2020-01-04',
                         '2020-01-05', '2020-02-28', '2020-02-29', '2020-03-31', '2020-06-30',
                         '2020-09-25', '2021-01-15', '2021-05-01'])
SPANS = [0, 1, 3, 6, 13, 31, 45, 92, 400, 2000]


def pandas_schedule(start, end, freq, include_start_date, include_end_date):
    return da.generate_dates_schedule(time_period=da.TimePeriod(start, end), freq=freq,
                                      include_start_date=include_start_date,
                                      include_end_date=include_end_date)


@pytest.mark.parametrize('freq', COVERED)
def test_schedules_equal_pandas(freq):
    for start, span, (inc_start, inc_end) in itertools.product(
            STARTS, SPANS, [(False, False), (True, False), (False, True), (True, True)]):
        end = start + pd.Timedelta(days=span)
        index = pd.DatetimeIndex([start, end]).as_unit('us') if span > 0 \
            else pd.DatetimeIndex([start]).as_unit('us')
        got = _native_schedule(index, freq, inc_start, inc_end)
        ref = pandas_schedule(index[0], index[-1], freq, inc_start, inc_end)
        what = f'{freq} {start.date()} +{span}d start={inc_start} end={inc_end}'
        if ref.empty:
            assert got is None, what  # empty schedules are left to pandas
            continue
        assert got is not None, what
        assert np.array_equal(got.asi8, ref.as_unit('us').asi8), what
        assert got.dtype == ref.dtype, what
        assert got.freq == ref.freq, what


@pytest.mark.parametrize('unit', ['us', 'ns'])
def test_units(unit):
    index = pd.DatetimeIndex(['2020-01-03', '2023-07-14']).as_unit(unit)
    for freq in ['ME', 'W-WED', 'B', 'D']:
        got = _native_schedule(index, freq, False, False)
        ref = pandas_schedule(index[0], index[-1], freq, False, False)
        assert got.dtype == ref.dtype
        assert np.array_equal(got.asi8, ref.asi8)


@pytest.mark.parametrize('unit', ['s', 'ms'])
def test_coarse_units_are_declined(unit):
    # pandas returns 'us' business-day schedules for these units: the pandas schedule is used
    index = pd.DatetimeIndex(['2020-01-03', '2023-07-14']).as_unit(unit)
    assert _native_schedule(index, 'B', False, False) is None


@pytest.mark.parametrize('freq', DECLINED)
def test_uncovered_aliases_are_declined(freq):
    index = pd.DatetimeIndex(['2020-01-03', '2021-07-14'])
    assert _native_schedule(index, freq, False, False) is None


def test_tz_aware_index_is_declined():
    index = pd.DatetimeIndex(['2020-01-03', '2021-07-14']).tz_localize('UTC')
    assert _native_schedule(index, 'ME', False, False) is None
