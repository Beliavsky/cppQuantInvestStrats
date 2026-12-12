// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
//
// Shared definitions. The core has no Python dependency: matrices are column-major arrays of
// double (column j of a t x n matrix starts at data + j*t, the layout of a pandas float block
// seen from numpy), missing values are quiet NaN, and timestamps are int64 ticks of one
// resolution (pandas DatetimeIndex.asi8).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace qis_native {

using index_t = std::ptrdiff_t;

// raised for an input the native code does not cover: the Python layer then runs the original
// qis implementation, so an Unsupported is never an error seen by users
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

inline double nan() { return std::numeric_limits<double>::quiet_NaN(); }

// finite test usable in tight loops (false for NaN and +-inf)
inline bool finite(double x) { return std::fabs(x) <= std::numeric_limits<double>::max(); }

// read-only view of a column-major matrix
struct ConstMatrix {
    const double* data = nullptr;
    index_t rows = 0;
    index_t cols = 0;
    const double* col(index_t j) const { return data + j * rows; }
};

// writable view of a column-major matrix
struct Matrix {
    double* data = nullptr;
    index_t rows = 0;
    index_t cols = 0;
    double* col(index_t j) const { return data + j * rows; }
};

}  // namespace qis_native
