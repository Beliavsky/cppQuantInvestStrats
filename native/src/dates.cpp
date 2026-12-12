// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
#include "qis_native/dates.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <climits>

namespace qis_native {

namespace {

const std::array<const char*, 7> DAY_NAMES = {"MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"};
const std::array<const char*, 12> MONTH_NAMES = {"JAN", "FEB", "MAR", "APR", "MAY", "JUN",
                                                 "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"};

int floor_div(int a, int b) { return (a >= 0) ? a / b : -((-a + b - 1) / b); }
int floor_mod(int a, int b) { return a - b * floor_div(a, b); }

day_t month_end(int y, int m) { return ymd_to_day(y, m, days_in_month(y, m)); }

day_t last_bday_of_month(int y, int m) {
    day_t d = month_end(y, m);
    while (weekday(d) >= 5) --d;
    return d;
}

day_t first_bday_of_month(int y, int m) {
    day_t d = ymd_to_day(y, m, 1);
    while (weekday(d) >= 5) ++d;
    return d;
}

// the week-th weekday wday of month m (WOM-3FRI: the third Friday)
day_t week_of_month_day(int y, int m, int week, int wday) {
    day_t d = ymd_to_day(y, m, 1);
    d += floor_mod(wday - weekday(d), 7);
    return d + 7 * (week - 1);
}

bool is_quarter_month(int m, int anchor_month) { return floor_mod(m - anchor_month, 3) == 0; }

bool is_month_based(const std::string& b) {
    return b == "ME" || b == "BME" || b == "MS" || b == "BMS" || b == "WOM" || b == "QE" ||
           b == "BQE" || b == "QS" || b == "YE" || b == "BYE" || b == "YS";
}

// candidate date of offset f in the month (y, m) shifted by k months; INT_MIN if not eligible
day_t month_candidate(int y, int m, int k, const Freq& f) {
    const int kk = y * 12 + m - 1 + k;
    const int yy = floor_div(kk, 12);
    const int mm = floor_mod(kk, 12) + 1;
    const std::string& b = f.base;
    if (b == "ME") return month_end(yy, mm);
    if (b == "BME") return last_bday_of_month(yy, mm);
    if (b == "MS") return ymd_to_day(yy, mm, 1);
    if (b == "BMS") return first_bday_of_month(yy, mm);
    if (b == "WOM") return week_of_month_day(yy, mm, f.week, f.wday);
    if (b == "QE") return is_quarter_month(mm, f.month) ? month_end(yy, mm) : INT_MIN;
    if (b == "BQE") return is_quarter_month(mm, f.month) ? last_bday_of_month(yy, mm) : INT_MIN;
    if (b == "QS") return is_quarter_month(mm, f.month) ? ymd_to_day(yy, mm, 1) : INT_MIN;
    if (b == "YE") return mm == f.month ? month_end(yy, mm) : INT_MIN;
    if (b == "BYE") return mm == f.month ? last_bday_of_month(yy, mm) : INT_MIN;
    if (b == "YS") return mm == f.month ? ymd_to_day(yy, mm, 1) : INT_MIN;
    return INT_MIN;
}

int index_of(const std::string& s, const char* const* names, int n) {
    for (int k = 0; k < n; ++k)
        if (s == names[k]) return k;
    return -1;
}

day_t roll_forward(day_t day, const Freq& f) {
    while (!is_on_offset(day, f)) day = next_on_offset(day, f);
    return day;
}

// the last element of sorted a that is <= x, or nullptr
const day_t* last_at_or_before(const std::vector<day_t>& a, day_t x) {
    auto it = std::upper_bound(a.begin(), a.end(), x);
    return it == a.begin() ? nullptr : &*(it - 1);
}

}  // namespace

day_t ymd_to_day(int y, int m, int d) {
    y -= m <= 2;
    const int era = floor_div(y, 400);
    const int yoe = y - era * 400;
    const int mp = m > 2 ? m - 3 : m + 9;
    const int doy = (153 * mp + 2) / 5 + d - 1;
    const int doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + doe - 719468;
}

void day_to_ymd(day_t day, int& y, int& m, int& d) {
    const int z = day + 719468;
    const int era = floor_div(z, 146097);
    const int doe = z - era * 146097;
    const int yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    y = yoe + era * 400;
    const int doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const int mp = (5 * doy + 2) / 153;
    d = doy - (153 * mp + 2) / 5 + 1;
    m = mp < 10 ? mp + 3 : mp - 9;
    y += m <= 2;
}

int weekday(day_t day) { return floor_mod(day + 3, 7); }  // 1970-01-01 was a Thursday

int days_in_month(int y, int m) {
    static const int dim[12] = {31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = (y % 4 == 0 && y % 100 != 0) || y % 400 == 0;
    return (m == 2 && leap) ? 29 : dim[m - 1];
}

Freq parse_freq(const std::string& alias) {
    Freq f;
    if (alias == "M-FRI" || alias == "Q-FRI" || alias == "Q-3FRI") {
        f.base = alias;
        f.wday = 4;
        if (alias == "Q-3FRI") f.week = 3;
        return f;
    }
    std::size_t i = 0;
    while (i < alias.size() && std::isdigit(static_cast<unsigned char>(alias[i]))) ++i;
    if (i > 0) {
        if (i > 4) throw Unsupported("frequency multiplier in '" + alias + "'");
        f.mult = std::stoi(alias.substr(0, i));
        if (f.mult < 1) throw Unsupported("frequency multiplier in '" + alias + "'");
    }
    std::string rest = alias.substr(i);
    std::string base = rest, anchor;
    const std::size_t dash = rest.find('-');
    if (dash != std::string::npos) {
        base = rest.substr(0, dash);
        anchor = rest.substr(dash + 1);
    }
    if (base == "D" || base == "B") {
        if (!anchor.empty()) throw Unsupported("frequency '" + alias + "'");
    } else if (base == "W") {
        f.wday = 6;
    } else if (base == "ME" || base == "BME" || base == "MS" || base == "BMS") {
        if (!anchor.empty()) throw Unsupported("frequency '" + alias + "'");
    } else if (base == "QE" || base == "BQE" || base == "YE" || base == "BYE") {
        f.month = 12;
    } else if (base == "QS" || base == "YS") {
        f.month = 1;
    } else if (base == "WOM") {
        if (anchor.empty()) throw Unsupported("frequency '" + alias + "'");
    } else {
        throw Unsupported("frequency '" + alias + "'");
    }
    f.base = base;
    if (!anchor.empty()) {
        if (base == "W") {
            f.wday = index_of(anchor, DAY_NAMES.data(), 7);
            if (f.wday < 0) throw Unsupported("weekday anchor in '" + alias + "'");
        } else if (base == "WOM") {
            if (anchor.size() != 4 || anchor[0] < '1' || anchor[0] > '4')
                throw Unsupported("WOM anchor in '" + alias + "'");
            f.week = anchor[0] - '0';
            f.wday = index_of(anchor.substr(1), DAY_NAMES.data(), 5);  // Monday to Friday
            if (f.wday < 0) throw Unsupported("WOM anchor in '" + alias + "'");
        } else {
            const int k = index_of(anchor, MONTH_NAMES.data(), 12);
            if (k < 0) throw Unsupported("month anchor in '" + alias + "'");
            f.month = k + 1;
        }
    }
    return f;
}

bool is_on_offset(day_t day, const Freq& f) {
    int y, m, d;
    day_to_ymd(day, y, m, d);
    const int wd = weekday(day);
    const std::string& b = f.base;
    if (b == "D") return true;
    if (b == "B") return wd < 5;
    if (b == "W") return wd == f.wday;
    if (b == "ME") return d == days_in_month(y, m);
    if (b == "BME") return day == last_bday_of_month(y, m);
    if (b == "MS") return d == 1;
    if (b == "BMS") return day == first_bday_of_month(y, m);
    if (b == "QE") return d == days_in_month(y, m) && is_quarter_month(m, f.month);
    if (b == "BQE") return day == last_bday_of_month(y, m) && is_quarter_month(m, f.month);
    if (b == "QS") return d == 1 && is_quarter_month(m, f.month);
    if (b == "YE") return d == days_in_month(y, m) && m == f.month;
    if (b == "BYE") return day == last_bday_of_month(y, m) && m == f.month;
    if (b == "YS") return d == 1 && m == f.month;
    if (b == "WOM") return day == week_of_month_day(y, m, f.week, f.wday);
    return false;
}

day_t next_on_offset(day_t day, const Freq& f) {
    const std::string& b = f.base;
    if (b == "D") return day + 1;
    if (b == "B") {
        day_t r = day + 1;
        while (weekday(r) >= 5) ++r;
        return r;
    }
    if (b == "W") return day + 1 + floor_mod(f.wday - weekday(day + 1), 7);
    if (is_month_based(b)) {
        int y, m, d;
        day_to_ymd(day, y, m, d);
        for (int k = 0; k <= 14; ++k) {
            const day_t cand = month_candidate(y, m, k, f);
            if (cand != INT_MIN && cand > day) return cand;
        }
    }
    throw Unsupported("offset '" + f.base + "'");
}

std::vector<day_t> offset_range(day_t start, day_t end, const Freq& f) {
    std::vector<day_t> out;
    if (end < start) return out;
    day_t d = roll_forward(start, f);
    while (d <= end) {
        out.push_back(d);
        for (int k = 0; k < f.mult; ++k) d = next_on_offset(d, f);
    }
    return out;
}

std::vector<day_t> generate_dates_schedule(day_t start, day_t end, const std::string& freq,
                                           bool include_start_date, bool include_end_date) {
    const Freq f = parse_freq(freq);
    std::vector<day_t> dates;
    if (f.base == "M-FRI" || f.base == "Q-FRI" || f.base == "Q-3FRI") {
        // the last weekly date on or before each period end (reindex ffill, dropna)
        const std::vector<day_t> weekly =
            offset_range(start, end, parse_freq(f.base == "Q-3FRI" ? "WOM-3FRI" : "W-FRI"));
        const std::vector<day_t> periods =
            offset_range(start, end, parse_freq(f.base == "M-FRI" ? "ME" : "QE"));
        for (day_t p : periods) {
            const day_t* w = last_at_or_before(weekly, p);
            if (w != nullptr) dates.push_back(*w);
        }
        if (!include_end_date && !dates.empty()) dates.pop_back();
    } else {
        dates = offset_range(start, end, f);
    }
    if (dates.empty()) {
        if (include_start_date) dates.push_back(start);
        if (include_end_date) dates.push_back(end);
        return dates;
    }
    if (include_start_date && dates.front() > start) dates.insert(dates.begin(), start);
    if (include_end_date && dates.back() < end) dates.push_back(end);
    return dates;
}

}  // namespace qis_native
