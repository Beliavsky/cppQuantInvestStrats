// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
//
// Returns of price panels (qis.perfstats.returns.to_returns) and forward-filled resampling onto a
// given schedule (the reindex / fill steps of qis.utils.df_freq.df_asfreq).
#pragma once

#include "qis_native/common.hpp"

namespace qis_native {

// qis.perfstats.config.ReturnTypes, numbered in member order
enum class ReturnType : int { Relative = 1, Log = 2, Difference = 3, Level = 4, Level0 = 5 };

ReturnType return_type_from_int(int code);

// Returns of one price column x[0..nt) into r[0..nt), with the endpoint rules of to_returns:
//   Log, Relative: both endpoints finite and positive, else NaN
//   Difference:    both endpoints finite, else NaN
//   Level:         the current value when finite; Level0: the previous value when finite
// With ffill, missing (NaN) prices are first forward filled (prices.ffill()); infinities are
// not filled. With is_first_zero, the NaN before the column's first valid return becomes 0
// (to_zero_first_nonnan_returns with init_period=0).
void returns_column(const double* x, double* r, index_t nt, ReturnType rt, bool ffill,
                    bool is_first_zero);

// returns_column applied to every column of x (t x n) into out (t x n)
void returns_matrix(ConstMatrix x, Matrix out, ReturnType rt, bool ffill, bool is_first_zero);

// Values of x (rows at the sorted timestamps src[0..x.rows)) at the sorted timestamps
// dst[0..out.rows): the last row at or before each timestamp (DataFrame.reindex(method='ffill')),
// NaN when there is none. With ffill, missing values of x are first forward filled, as df_asfreq
// does with fill_na_method='ffill'.
void reindex_ffill(const std::int64_t* src, ConstMatrix x, const std::int64_t* dst, Matrix out,
                   bool ffill);

}  // namespace qis_native
