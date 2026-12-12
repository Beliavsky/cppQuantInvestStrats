// Tests of the returns and resampling kernels of the native core, with hand-computed values.
// (Equality with the Python implementation of qis is tested in src/qis/_native/tests.)
#include <cmath>
#include <vector>

#include "check.hpp"
#include "qis_native/returns.hpp"

using namespace qis_native;

namespace {

const double NaN = nan();

std::vector<double> returns_of(const std::vector<double>& x, ReturnType rt, bool ffill,
                               bool first_zero = false) {
    std::vector<double> r(x.size());
    returns_column(x.data(), r.data(), static_cast<index_t>(x.size()), rt, ffill, first_zero);
    return r;
}

void test_relative_and_log() {
    const std::vector<double> x = {NaN, 100.0, 110.0, NaN, 121.0, 0.0, 50.0};
    auto r = returns_of(x, ReturnType::Relative, false);
    CHECK_SAME(r[0], NaN);
    CHECK_SAME(r[1], NaN);  // previous price missing
    CHECK_SAME(r[2], 110.0 / 100.0 - 1.0);
    CHECK_SAME(r[3], NaN);
    CHECK_SAME(r[4], NaN);  // previous price missing (no fill)
    CHECK_SAME(r[5], NaN);  // zero price: outside the positive domain
    CHECK_SAME(r[6], NaN);
    r = returns_of(x, ReturnType::Relative, true);  // forward fill bridges the gap
    CHECK_SAME(r[3], 0.0);
    CHECK_SAME(r[4], 121.0 / 110.0 - 1.0);
    r = returns_of(x, ReturnType::Log, true);
    CHECK_SAME(r[2], std::log(110.0) - std::log(100.0));
    CHECK_SAME(r[4], std::log(121.0) - std::log(110.0));
    CHECK_SAME(r[5], NaN);
    CHECK_SAME(r[6], NaN);
}

void test_difference_levels_and_infinity() {
    const double inf = INFINITY;
    const std::vector<double> x = {1.0, -2.0, inf, 4.0, NaN};
    auto r = returns_of(x, ReturnType::Difference, false);
    CHECK_SAME(r[1], -3.0);  // signed values allowed
    CHECK_SAME(r[2], NaN);
    CHECK_SAME(r[3], NaN);
    r = returns_of(x, ReturnType::Difference, true);
    CHECK_SAME(r[4], 0.0);  // NaN filled from 4.0; infinities are not filled
    r = returns_of(x, ReturnType::Level, false);
    CHECK_SAME(r[0], 1.0);
    CHECK_SAME(r[2], NaN);
    r = returns_of(x, ReturnType::Level0, false);
    CHECK_SAME(r[0], NaN);
    CHECK_SAME(r[1], 1.0);
    CHECK_SAME(r[3], NaN);
}

void test_first_zero() {
    const std::vector<double> x = {NaN, NaN, 10.0, 11.0};
    auto r = returns_of(x, ReturnType::Relative, false, true);
    CHECK_SAME(r[1], NaN);
    CHECK_SAME(r[2], 0.0);  // the row before the first valid return
    CHECK_SAME(r[3], 11.0 / 10.0 - 1.0);
    const std::vector<double> none = {NaN, NaN};
    r = returns_of(none, ReturnType::Relative, false, true);
    CHECK_SAME(r[0], NaN);
    CHECK_SAME(r[1], NaN);
}

void test_reindex_ffill() {
    // two columns at timestamps 10, 20, 30, 40
    const std::vector<std::int64_t> src = {10, 20, 30, 40};
    const std::vector<double> x = {1.0, NaN, 3.0, 4.0,   // column 0
                                   NaN, 2.0, NaN, 8.0};  // column 1
    const std::vector<std::int64_t> dst = {5, 20, 25, 35, 50};
    std::vector<double> out(dst.size() * 2);
    const ConstMatrix xm{x.data(), 4, 2};
    Matrix om{out.data(), static_cast<index_t>(dst.size()), 2};
    reindex_ffill(src.data(), xm, dst.data(), om, false);
    CHECK_SAME(out[0], NaN);  // before the first timestamp
    CHECK_SAME(out[1], NaN);  // raw value at 20
    CHECK_SAME(out[2], NaN);
    CHECK_SAME(out[3], 3.0);
    CHECK_SAME(out[4], 4.0);
    CHECK_SAME(out[5 + 2], 2.0);
    reindex_ffill(src.data(), xm, dst.data(), om, true);
    CHECK_SAME(out[1], 1.0);  // filled before reindexing
    CHECK_SAME(out[2], 1.0);
    CHECK_SAME(out[5 + 3], 2.0);
    CHECK_SAME(out[5 + 4], 8.0);
}

}  // namespace

int main() {
    test_relative_and_log();
    test_difference_levels_and_infinity();
    test_first_zero();
    test_reindex_ffill();
    return qis_native_test::report("test_returns");
}
