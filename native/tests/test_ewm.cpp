// Tests of the EWM recursion of the native core, with hand-computed values. (Equality with the
// Python implementation of qis is tested in src/qis/_native/tests/native_ewm_test.py.)
#include <cmath>
#include <vector>

#include "check.hpp"
#include "qis_native/ewm.hpp"

using namespace qis_native;

namespace {

const double NaN = nan();

std::vector<double> run(const std::vector<double>& x, double lambda, EwmOptions opt,
                        double seed = 0.0) {
    std::vector<double> out(x.size());
    ewm_recursion({x.data(), static_cast<index_t>(x.size()), 1}, &lambda, &seed, opt,
                  {out.data(), static_cast<index_t>(x.size()), 1});
    return out;
}

void test_policies() {
    const std::vector<double> x = {NaN, 1.0, 2.0, NaN, 4.0};
    const double l = 0.5;
    EwmOptions opt;
    opt.seed_type = EwmSeed::First;  // seed 1.0
    auto r = run(x, l, opt);
    CHECK_SAME(r[0], NaN);                       // before the first observation
    CHECK_SAME(r[1], 0.5 * 1.0 + 0.5 * 1.0);
    CHECK_SAME(r[2], 0.5 * 1.0 + 0.5 * 2.0);     // 1.5
    CHECK_SAME(r[3], 1.5);                       // FFILL holds the state
    CHECK_SAME(r[4], 0.5 * 1.5 + 0.5 * 4.0);
    opt.nan_backfill = NanBackfill::DeflatedFfill;
    r = run(x, l, opt);
    CHECK_SAME(r[3], 0.75);
    CHECK_SAME(r[4], 0.5 * 0.75 + 0.5 * 4.0);
    opt.nan_backfill = NanBackfill::ZeroFill;
    r = run(x, l, opt);
    CHECK_SAME(r[3], 0.0);
    CHECK_SAME(r[4], 2.0);
    opt.nan_backfill = NanBackfill::NanFill;
    r = run(x, l, opt);
    CHECK_SAME(r[3], NaN);
    CHECK_SAME(r[4], 2.0);
}

void test_seeds_square_and_scaling() {
    const std::vector<double> x = {2.0, -1.0, INFINITY, 3.0};
    const double l = 0.9;
    EwmOptions opt;
    opt.seed_type = EwmSeed::Zero;
    auto r = run(x, l, opt);
    CHECK_SAME(r[0], 0.9 * 0.0 + (1.0 - 0.9) * 2.0);
    CHECK_SAME(r[2], r[1]);  // an infinite input is missing
    opt.seed_type = EwmSeed::Given;
    r = run(x, l, opt, 5.0);
    CHECK_SAME(r[0], 0.9 * 5.0 + (1.0 - 0.9) * 2.0);
    opt.seed_type = EwmSeed::First;
    opt.square = true;
    opt.apply_scale = true;
    opt.scale = 252.0;
    opt.apply_sqrt = true;
    r = run(x, l, opt);  // seed 4.0 = first square
    const double s0 = 0.9 * 4.0 + (1.0 - 0.9) * 4.0;
    CHECK_SAME(r[0], std::sqrt(252.0 * s0));
    const double s1 = 0.9 * s0 + (1.0 - 0.9) * 1.0;
    CHECK_SAME(r[1], std::sqrt(252.0 * s1));
    EwmOptions uv;
    uv.seed_type = EwmSeed::Zero;
    uv.unit_vol_scaling = true;
    r = run({1.0}, 0.5, uv);
    CHECK_SAME(r[0], std::sqrt(1.5 / 0.5) * 0.5);
    bool raised = false;
    try {
        run({1.0}, 1.0, uv);
    } catch (const Unsupported&) {
        raised = true;
    }
    CHECK(raised);
}

void test_columns_independent() {
    const std::vector<double> x = {1.0, 2.0, NaN, 10.0, 20.0, 30.0};  // 3 x 2
    const std::vector<double> lam = {0.5, 0.25};
    std::vector<double> out(6);
    EwmOptions opt;
    opt.seed_type = EwmSeed::First;
    ewm_recursion({x.data(), 3, 2}, lam.data(), nullptr, opt, {out.data(), 3, 2});
    CHECK_SAME(out[1], 0.5 * 1.0 + 0.5 * 2.0);
    CHECK_SAME(out[3], 0.25 * 10.0 + 0.75 * 10.0);
    CHECK_SAME(out[4], 0.25 * 10.0 + 0.75 * 20.0);
}

}  // namespace

int main() {
    test_policies();
    test_seeds_square_and_scaling();
    test_columns_independent();
    return qis_native_test::report("test_ewm");
}
