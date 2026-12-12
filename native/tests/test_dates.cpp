// Tests of the calendar of the native core, with known dates. (Equality with the pandas
// schedules of qis is tested in src/qis/_native/tests/native_dates_test.py.)
#include <vector>

#include "check.hpp"
#include "qis_native/dates.hpp"

using namespace qis_native;

namespace {

day_t day(int y, int m, int d) { return ymd_to_day(y, m, d); }

void test_civil() {
    CHECK(day(1970, 1, 1) == 0);
    CHECK(day(2000, 3, 1) == 11017);
    CHECK(day(1969, 12, 31) == -1);
    CHECK(weekday(0) == 3);                 // a Thursday
    CHECK(weekday(day(2024, 2, 29)) == 3);  // a Thursday
    int y, m, d;
    for (day_t k = -800000; k <= 800000; k += 997) {
        day_to_ymd(k, y, m, d);
        CHECK(ymd_to_day(y, m, d) == k);
    }
    CHECK(days_in_month(2024, 2) == 29);
    CHECK(days_in_month(2100, 2) == 28);
    CHECK(days_in_month(2000, 2) == 29);
}

void test_parse() {
    CHECK(parse_freq("W-FRI").wday == 4);
    CHECK(parse_freq("W").wday == 6);
    CHECK(parse_freq("2W-WED").mult == 2);
    CHECK(parse_freq("QE-NOV").month == 11);
    CHECK(parse_freq("QS").month == 1);
    CHECK(parse_freq("WOM-3FRI").week == 3);
    for (const char* bad : {"M", "Q", "SE", "h", "ME-JAN", "W-XYZ", "WOM-5FRI", "", "0D"}) {
        bool raised = false;
        try {
            parse_freq(bad);
        } catch (const Unsupported&) {
            raised = true;
        }
        CHECK(raised);
    }
}

void test_schedules() {
    // month ends of 2023, quarter ends, business days of a week, Fridays
    auto me = generate_dates_schedule(day(2023, 1, 15), day(2023, 12, 31), "ME", false, false);
    CHECK(me.size() == 12 && me.front() == day(2023, 1, 31) && me.back() == day(2023, 12, 31));
    auto qe = generate_dates_schedule(day(2023, 1, 1), day(2023, 12, 30), "QE", false, true);
    CHECK(qe.size() == 4 && qe.back() == day(2023, 12, 30));  // end date appended
    auto b = generate_dates_schedule(day(2024, 3, 2), day(2024, 3, 10), "B", false, false);
    CHECK(b.size() == 5 && b.front() == day(2024, 3, 4));
    auto fri = generate_dates_schedule(day(2024, 1, 1), day(2024, 1, 31), "W-FRI", true, false);
    CHECK(fri.size() == 5 && fri.front() == day(2024, 1, 1) && fri[1] == day(2024, 1, 5));
    auto bme = generate_dates_schedule(day(2024, 8, 1), day(2024, 9, 30), "BME", false, false);
    CHECK(bme.size() == 2 && bme[0] == day(2024, 8, 30));  // 31 Aug 2024 was a Saturday
    auto wom = generate_dates_schedule(day(2024, 1, 1), day(2024, 3, 31), "WOM-3FRI", false, false);
    CHECK(wom.size() == 3 && wom[0] == day(2024, 1, 19));
    auto mfri = generate_dates_schedule(day(2024, 1, 1), day(2024, 4, 30), "M-FRI", false, false);
    CHECK(mfri.size() == 3 && mfri[0] == day(2024, 1, 26));  // last one dropped without end date
    auto none = generate_dates_schedule(day(2024, 1, 2), day(2024, 1, 20), "ME", true, true);
    CHECK(none.size() == 2 && none[0] == day(2024, 1, 2) && none[1] == day(2024, 1, 20));
}

}  // namespace

int main() {
    test_civil();
    test_parse();
    test_schedules();
    return qis_native_test::report("test_dates");
}
