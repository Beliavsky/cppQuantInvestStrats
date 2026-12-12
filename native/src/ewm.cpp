// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
#include "qis_native/ewm.hpp"

#include <cmath>

namespace qis_native {

NanBackfill nan_backfill_from_int(int code) {
    if (code < 1 || code > 4) throw Unsupported("nan_backfill code " + std::to_string(code));
    return static_cast<NanBackfill>(code);
}

void ewm_recursion(ConstMatrix a, const double* lambda, const double* seed,
                   const EwmOptions& opt, Matrix out) {
    const double qnan = nan();
    const bool nan_fill = opt.nan_backfill == NanBackfill::NanFill;
    if (opt.unit_vol_scaling) {
        for (index_t j = 0; j < a.cols; ++j)
            if (lambda[j] >= 1.0) throw Unsupported("ewm_lambda must be < 1 for unit-variance scaling");
    }
    for (index_t j = 0; j < a.cols; ++j) {
        const double* x = a.col(j);
        double* o = out.col(j);
        const double l = lambda[j];
        const double l1 = 1.0 - l;
        double state = 0.0;
        if (opt.seed_type == EwmSeed::Given) {
            state = seed[j];
        } else if (opt.seed_type == EwmSeed::First) {
            for (index_t t = 0; t < a.rows; ++t) {
                const double v = opt.square ? x[t] * x[t] : x[t];
                if (finite(v)) {
                    state = v;
                    break;
                }
            }
        }
        bool started = false;
        for (index_t t = 0; t < a.rows; ++t) {
            const double v = opt.square ? x[t] * x[t] : x[t];
            if (!started) {
                if (!finite(v)) {
                    o[t] = qnan;  // before the first observation the output stays NaN
                    continue;
                }
                started = true;
            }
            const double current = l * state + l1 * v;
            if (finite(current)) {
                state = current;
                o[t] = state;
            } else {
                switch (opt.nan_backfill) {
                    case NanBackfill::Ffill:
                        break;
                    case NanBackfill::DeflatedFfill:
                        state = l * state;
                        break;
                    default:  // ZeroFill and NanFill reset the state
                        state = 0.0;
                        break;
                }
                o[t] = nan_fill ? qnan : state;
            }
        }
        if (opt.unit_vol_scaling) {
            const double ratio = std::sqrt((1.0 + l) / (1.0 - l));
            for (index_t t = 0; t < a.rows; ++t) o[t] = ratio * o[t];
        }
        if (opt.apply_scale) {
            for (index_t t = 0; t < a.rows; ++t) o[t] = opt.scale * o[t];
        }
        if (opt.apply_sqrt) {
            for (index_t t = 0; t < a.rows; ++t) o[t] = std::sqrt(o[t]);
        }
    }
}

}  // namespace qis_native
