// Native (C++) core of qis, the QuantInvestStrats package by Artur Sepp. MIT License.
#include "qis_native/returns.hpp"

#include <algorithm>
#include <vector>

namespace qis_native {

ReturnType return_type_from_int(int code) {
    if (code < 1 || code > 5) throw Unsupported("return type code " + std::to_string(code));
    return static_cast<ReturnType>(code);
}

void returns_column(const double* x, double* r, index_t nt, ReturnType rt, bool ffill,
                    bool is_first_zero) {
    if (nt <= 0) return;
    const double qnan = nan();
    double p0 = x[0];
    r[0] = (rt == ReturnType::Level && finite(p0)) ? p0 : qnan;
    if (rt == ReturnType::Log) {
        // log(p1) is carried over as the next log(p0): one log per observation, the same values
        // as np.log(prices).diff()
        bool have_l0 = false;
        double l0 = 0.0;
        for (index_t i = 1; i < nt; ++i) {
            double p1 = x[i];
            if (ffill && p1 != p1) p1 = p0;
            const bool ok = finite(p0) && finite(p1) && p0 > 0.0 && p1 > 0.0;
            if (ok) {
                if (!have_l0) l0 = std::log(p0);
                const double l1 = std::log(p1);
                r[i] = l1 - l0;
                l0 = l1;
            } else {
                r[i] = qnan;
            }
            have_l0 = ok;
            p0 = p1;
        }
    } else {
        for (index_t i = 1; i < nt; ++i) {
            double p1 = x[i];
            if (ffill && p1 != p1) p1 = p0;
            switch (rt) {
                case ReturnType::Relative:
                    r[i] = (finite(p0) && finite(p1) && p0 > 0.0 && p1 > 0.0) ? p1 / p0 - 1.0 : qnan;
                    break;
                case ReturnType::Difference:
                    r[i] = (finite(p0) && finite(p1)) ? p1 - p0 : qnan;
                    break;
                case ReturnType::Level:
                    r[i] = finite(p1) ? p1 : qnan;
                    break;
                case ReturnType::Level0:
                    r[i] = finite(p0) ? p0 : qnan;
                    break;
                default:
                    break;
            }
            p0 = p1;
        }
    }
    if (is_first_zero) {
        // the row before the first valid return (which is NaN by construction) becomes zero
        for (index_t i = 0; i < nt; ++i) {
            if (r[i] == r[i]) {
                if (i > 0) r[i - 1] = 0.0;
                break;
            }
        }
    }
}

void returns_matrix(ConstMatrix x, Matrix out, ReturnType rt, bool ffill, bool is_first_zero) {
    for (index_t j = 0; j < x.cols; ++j)
        returns_column(x.col(j), out.col(j), x.rows, rt, ffill, is_first_zero);
}

void reindex_ffill(const std::int64_t* src, ConstMatrix x, const std::int64_t* dst, Matrix out,
                   bool ffill) {
    // source row of each target timestamp: the last src <= dst (-1 when none)
    std::vector<index_t> k(static_cast<std::size_t>(out.rows));
    for (index_t i = 0; i < out.rows; ++i)
        k[i] = static_cast<index_t>(std::upper_bound(src, src + x.rows, dst[i]) - src) - 1;
    const double qnan = nan();
    std::vector<double> filled;
    if (ffill) filled.resize(static_cast<std::size_t>(x.rows));
    for (index_t j = 0; j < x.cols; ++j) {
        const double* xc = x.col(j);
        if (ffill) {
            // forward fill of the source column (the fill df_asfreq applies before reindexing;
            // its fill after reindexing then has nothing left to fill, the targets being sorted)
            double last = qnan;
            for (index_t i = 0; i < x.rows; ++i) {
                if (xc[i] == xc[i]) last = xc[i];
                filled[i] = (xc[i] == xc[i]) ? xc[i] : last;
            }
            xc = filled.data();
        }
        double* oc = out.col(j);
        for (index_t i = 0; i < out.rows; ++i) oc[i] = k[i] >= 0 ? xc[k[i]] : qnan;
    }
}

}  // namespace qis_native
