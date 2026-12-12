// Python bindings (pybind11) of the native C++ core of qis (native/), the QuantInvestStrats
// package by Artur Sepp. MIT License.
//
// Arrays are float64 / int64 numpy arrays; matrices are passed and returned column-major
// (order='F'), which is how pandas holds a float block, so DataFrame.to_numpy() and
// pd.DataFrame(result) need no copy. qis_native::Unsupported becomes qis._native.Unsupported,
// on which the Python layer runs the original qis code.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include "qis_native/dates.hpp"
#include "qis_native/ewm.hpp"
#include "qis_native/returns.hpp"

namespace py = pybind11;
namespace qn = qis_native;

using FArray = py::array_t<double, py::array::f_style | py::array::forcecast>;
using I64Array = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;

namespace {

qn::ConstMatrix as_matrix(const FArray& a) {
    if (a.ndim() != 2) throw std::invalid_argument("expected a two-dimensional array");
    return {a.data(), static_cast<qn::index_t>(a.shape(0)), static_cast<qn::index_t>(a.shape(1))};
}

FArray new_matrix(qn::index_t rows, qn::index_t cols) {
    return FArray({static_cast<py::ssize_t>(rows), static_cast<py::ssize_t>(cols)});
}

qn::Matrix as_out(FArray& a) {
    return {a.mutable_data(), static_cast<qn::index_t>(a.shape(0)),
            static_cast<qn::index_t>(a.shape(1))};
}

FArray returns(const FArray& prices, int return_type, bool ffill, bool is_first_zero) {
    const qn::ConstMatrix x = as_matrix(prices);
    const qn::ReturnType rt = qn::return_type_from_int(return_type);
    FArray out = new_matrix(x.rows, x.cols);
    qn::Matrix o = as_out(out);
    {
        py::gil_scoped_release release;
        qn::returns_matrix(x, o, rt, ffill, is_first_zero);
    }
    return out;
}

FArray reindex_ffill(const I64Array& src, const FArray& values, const I64Array& dst, bool ffill) {
    const qn::ConstMatrix x = as_matrix(values);
    if (src.ndim() != 1 || src.shape(0) != x.rows)
        throw std::invalid_argument("src must have one timestamp per row of values");
    if (dst.ndim() != 1) throw std::invalid_argument("dst must be one-dimensional");
    FArray out = new_matrix(static_cast<qn::index_t>(dst.shape(0)), x.cols);
    qn::Matrix o = as_out(out);
    {
        py::gil_scoped_release release;
        qn::reindex_ffill(src.data(), x, dst.data(), o, ffill);
    }
    return out;
}

FArray reindex_ffill_returns(const I64Array& src, const FArray& values, const I64Array& dst,
                             bool ffill, int return_type, bool is_first_zero) {
    const qn::ConstMatrix x = as_matrix(values);
    if (src.ndim() != 1 || src.shape(0) != x.rows)
        throw std::invalid_argument("src must have one timestamp per row of values");
    if (dst.ndim() != 1) throw std::invalid_argument("dst must be one-dimensional");
    const qn::ReturnType rt = qn::return_type_from_int(return_type);
    const auto m = static_cast<qn::index_t>(dst.shape(0));
    FArray sampled = new_matrix(m, x.cols);
    FArray out = new_matrix(m, x.cols);
    qn::Matrix s = as_out(sampled);
    qn::Matrix o = as_out(out);
    {
        py::gil_scoped_release release;
        qn::reindex_ffill(src.data(), x, dst.data(), s, ffill);
        qn::returns_matrix({s.data, s.rows, s.cols}, o, rt, false, is_first_zero);
    }
    return out;
}

// qis generate_dates_schedule for a tz-naive period of whole days: (days, is_offset_range), the
// days as int64 and is_offset_range true when no date was added to the pure offset range (the
// schedule then carries the offset as its index freq, as the pandas one does)
py::tuple dates_schedule(std::int32_t start, std::int32_t end, const std::string& freq,
                         bool include_start_date, bool include_end_date) {
    const qn::Freq f = qn::parse_freq(freq);
    std::vector<qn::day_t> days = qn::generate_dates_schedule(start, end, freq, include_start_date,
                                                              include_end_date);
    bool pure = f.base != "M-FRI" && f.base != "Q-FRI" && f.base != "Q-3FRI";
    if (pure) pure = days == qn::offset_range(start, end, f) && !days.empty();
    py::array_t<std::int64_t> out(static_cast<py::ssize_t>(days.size()));
    auto* o = out.mutable_data();
    for (std::size_t i = 0; i < days.size(); ++i) o[i] = days[i];
    return py::make_tuple(out, pure);
}

// the EWM recursion of compute_ewm / compute_ewm_vol on a column-major matrix
FArray ewm(const FArray& values, const FArray& lambdas, const FArray& seeds, int seed_type,
           int nan_backfill, bool square, bool unit_vol_scaling, py::object scale, bool apply_sqrt) {
    const qn::ConstMatrix x = as_matrix(values);
    if (lambdas.ndim() != 1 || lambdas.shape(0) != x.cols)
        throw std::invalid_argument("one decay per column expected");
    if (seed_type == static_cast<int>(qn::EwmSeed::Given) &&
        (seeds.ndim() != 1 || seeds.shape(0) != x.cols))
        throw std::invalid_argument("one seed per column expected");
    if (seed_type < 0 || seed_type > 2) throw qn::Unsupported("seed type");
    qn::EwmOptions opt;
    opt.nan_backfill = qn::nan_backfill_from_int(nan_backfill);
    opt.seed_type = static_cast<qn::EwmSeed>(seed_type);
    opt.square = square;
    opt.unit_vol_scaling = unit_vol_scaling;
    if (!scale.is_none()) {
        opt.apply_scale = true;
        opt.scale = scale.cast<double>();
    }
    opt.apply_sqrt = apply_sqrt;
    FArray out = new_matrix(x.rows, x.cols);
    qn::Matrix o = as_out(out);
    {
        py::gil_scoped_release release;
        qn::ewm_recursion(x, lambdas.data(), seeds.data(), opt, o);
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(_qis_native, m) {
    m.doc() = "native (C++) core of qis";
    static py::exception<qn::Unsupported> unsupported(m, "Unsupported", PyExc_NotImplementedError);
    py::register_exception_translator([](std::exception_ptr p) {
        try {
            if (p) std::rethrow_exception(p);
        } catch (const qn::Unsupported& e) {
            py::set_error(unsupported, e.what());
        }
    });
    m.attr("__version__") = "0.1.0";
    m.def("returns", &returns, py::arg("prices"), py::arg("return_type"), py::arg("ffill"),
          py::arg("is_first_zero"),
          "returns of a price matrix (column-major float64): to_returns without resampling");
    m.def("reindex_ffill", &reindex_ffill, py::arg("src"), py::arg("values"), py::arg("dst"),
          py::arg("ffill"),
          "values at the timestamps dst from the last row at or before each (reindex ffill)");
    m.def("reindex_ffill_returns", &reindex_ffill_returns, py::arg("src"), py::arg("values"),
          py::arg("dst"), py::arg("ffill"), py::arg("return_type"), py::arg("is_first_zero"),
          "reindex_ffill followed by returns: to_returns with resampling onto dst");
    m.def("dates_schedule", &dates_schedule, py::arg("start"), py::arg("end"), py::arg("freq"),
          py::arg("include_start_date"), py::arg("include_end_date"),
          "generate_dates_schedule on days since 1970-01-01: (days, is_offset_range)");
    m.def("ewm", &ewm, py::arg("values"), py::arg("lambdas"), py::arg("seeds"),
          py::arg("seed_type"), py::arg("nan_backfill"), py::arg("square"),
          py::arg("unit_vol_scaling"), py::arg("scale"), py::arg("apply_sqrt"),
          "EWM recursion per column (seed_type 0 given, 1 zero, 2 first finite input)");
}
