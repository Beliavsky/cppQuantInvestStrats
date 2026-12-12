// Minimal test harness for the native core (no test-framework dependency).
#pragma once

#include <cmath>
#include <cstdio>
#include <string>

namespace qis_native_test {

inline int& failures() {
    static int n = 0;
    return n;
}

inline int& checks() {
    static int n = 0;
    return n;
}

inline void check(bool ok, const std::string& what, const char* file, int line) {
    ++checks();
    if (!ok) {
        ++failures();
        std::printf("FAIL %s:%d %s\n", file, line, what.c_str());
    }
}

// equal values, NaN equal to NaN
inline bool same(double a, double b, double tol = 0.0) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return std::fabs(a - b) <= tol * std::fmax(1.0, std::fabs(b));
}

inline int report(const char* name) {
    std::printf("%s: %d checks, %d failed\n", name, checks(), failures());
    return failures() == 0 ? 0 : 1;
}

}  // namespace qis_native_test

#define CHECK(cond) ::qis_native_test::check((cond), #cond, __FILE__, __LINE__)
#define CHECK_SAME(a, b) ::qis_native_test::check(::qis_native_test::same((a), (b)), #a " == " #b, __FILE__, __LINE__)
