// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
//
// The EWM recursion of qis.models.linear.ewm (ewm_recursion / _ewm_recursion_kernel) as used by
// compute_ewm and compute_ewm_vol: s_t = lambda s_{t-1} + (1 - lambda) x_t per column, starting
// at each column's first finite observation, with the missing-value policies of NanBackfill.
#pragma once

#include "qis_native/common.hpp"

namespace qis_native {

// qis.models.linear.ewm.NanBackfill, numbered in member order
enum class NanBackfill : int { Ffill = 1, DeflatedFfill = 2, ZeroFill = 3, NanFill = 4 };

NanBackfill nan_backfill_from_int(int code);

// how the state before each column's first observation is seeded
enum class EwmSeed : int {
    Given = 0,  // seed[j] supplied by the caller (init_value, or a MEAN / VAR seed from qis)
    Zero = 1,   // InitType.ZERO
    First = 2   // InitType.X0: the column's first finite input (0 when there is none)
};

struct EwmOptions {
    NanBackfill nan_backfill = NanBackfill::Ffill;
    EwmSeed seed_type = EwmSeed::Given;
    bool square = false;          // recursion on x^2 (compute_ewm_vol)
    bool unit_vol_scaling = false;  // multiply by sqrt((1 + lambda) / (1 - lambda))
    double scale = 1.0;           // multiply by scale (an annualisation factor) when apply_scale
    bool apply_scale = false;
    bool apply_sqrt = false;      // then take the square root
};

// EWM of every column of a (t x n) into out (t x n). lambda[j] and seed[j] are per column
// (seed is read only for EwmSeed::Given). Non-finite inputs are missing. Throws Unsupported for
// unit_vol_scaling with a decay >= 1.
void ewm_recursion(ConstMatrix a, const double* lambda, const double* seed,
                   const EwmOptions& options, Matrix out);

}  // namespace qis_native
