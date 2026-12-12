// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
//
// Calendar of qis.utils.dates for daily and coarser frequencies. Dates are int32 days since
// 1970-01-01 (the pandas epoch); weekdays follow pandas, 0 = Monday ... 6 = Sunday.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "qis_native/common.hpp"

namespace qis_native {

using day_t = std::int32_t;

// civil calendar (H. Hinnant's days_from_civil / civil_from_days)
day_t ymd_to_day(int y, int m, int d);
void day_to_ymd(day_t day, int& y, int& m, int& d);
int weekday(day_t day);  // 0 = Monday
int days_in_month(int y, int m);

// a parsed pandas frequency alias
struct Freq {
    std::string base;  // D, B, W, ME, BME, MS, BMS, QE, BQE, QS, YE, BYE, YS, WOM, M-FRI, Q-FRI, Q-3FRI
    int mult = 1;      // multiplier, as in '2W-FRI'
    int wday = 6;      // weekday anchor of W ('W' = 'W-SUN') and WOM
    int month = 12;    // year-end month of QE/BQE/YE/BYE, first month of QS/YS
    int week = 1;      // week of month of WOM-3FRI
};

// Parse an alias of pandas 3 for daily or coarser data: 'D', 'B', 'W', 'W-FRI', 'ME', 'BME',
// 'MS', 'BMS', 'QE', 'QE-NOV', 'BQE', 'QS', 'YE', 'BYE', 'YS', 'WOM-3FRI', with an optional
// multiplier, and qis's 'M-FRI', 'Q-FRI', 'Q-3FRI'. Anything else (deprecated aliases such as
// 'M' or 'Q', intraday frequencies, qis's 'SE' and 'h') throws Unsupported.
Freq parse_freq(const std::string& alias);

bool is_on_offset(day_t day, const Freq& f);

// the first date strictly after day on the (unmultiplied) offset f
day_t next_on_offset(day_t day, const Freq& f);

// pandas.bdate_range(start, end, freq): the on-offset dates in [start, end], every f.mult-th
std::vector<day_t> offset_range(day_t start, day_t end, const Freq& f);

// qis.utils.dates.generate_dates_schedule for a tz-naive time period [start, end] of whole days
std::vector<day_t> generate_dates_schedule(day_t start, day_t end, const std::string& freq,
                                           bool include_start_date, bool include_end_date);

}  // namespace qis_native
