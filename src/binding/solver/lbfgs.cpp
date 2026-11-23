#include "litepgo/solver/lbfgs.hpp"
#include "bindings.hpp"
#include "litepgo/linalg/sparse_solver/auto_sparse_solver.hpp"
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;
namespace litepgo::solver::binding {
void bind_lbfgs(nb::module_& m) {
    nb::enum_<LBFGSStatus>(m, "LBFGSStatus")
        .value("Converged", LBFGSStatus::Converged)
        .value("MaxIterations", LBFGSStatus::MaxIterations)
        .value("PreconditionerFailed", LBFGSStatus::PreconditionerFailed)
        .value("NoDescentDirection", LBFGSStatus::NoDescentDirection)
        .value("StepTooSmall", LBFGSStatus::StepTooSmall);
    nb::class_<LBFGSOptions>(m, "LBFGSOptions")
        .def(nb::init<int, int, int, double, double, std::shared_ptr<LineSearchPolicy>>(), nb::kw_only(),
             "max_iterations"_a = 300, "history_size"_a = 12, "refresh_interval"_a = 50, "diagonal_shift"_a = .01,
             "max_coordinate_step"_a = .02, "line_search"_a.none() = nb::none())
        .def_rw("max_iterations", &LBFGSOptions::max_iterations)
        .def_rw("history_size", &LBFGSOptions::history_size)
        .def_rw("refresh_interval", &LBFGSOptions::refresh_interval)
        .def_rw("diagonal_shift", &LBFGSOptions::diagonal_shift)
        .def_rw("max_coordinate_step", &LBFGSOptions::max_coordinate_step)
        .def_rw("line_search", &LBFGSOptions::line_search);
    nb::class_<LBFGSResult>(m, "LBFGSResult")
        .def_ro("x", &LBFGSResult::x)
        .def_ro("status", &LBFGSResult::status)
        .def_ro("iterations", &LBFGSResult::iterations)
        .def_ro("energy", &LBFGSResult::energy)
        .def_ro("gradient_norm", &LBFGSResult::gradient_norm)
        .def_ro("preconditioner_seconds", &LBFGSResult::preconditioner_seconds)
        .def_ro("direction_seconds", &LBFGSResult::direction_seconds)
        .def_ro("ccd_seconds", &LBFGSResult::ccd_seconds)
        .def_ro("line_search_seconds", &LBFGSResult::line_search_seconds);
    m.def(
        "lbfgs_solve",
        [](const energy::Energy& energy, const dof::DofReduction& fixed, const ConstVecRef& x0,
           LBFGSOptions options, double tolerance, const LBFGSCallback& callback) {
            nb::gil_scoped_release release;
            linalg::AutoSparseSolver solver;
            return lbfgs_solve(energy, fixed, x0, options, tolerance, solver, callback);
        },
        "energy"_a, "fixed"_a, "x0"_a, nb::kw_only(), "options"_a, "tolerance"_a, "on_iteration"_a.none() = nb::none());
}
} // namespace litepgo::solver::binding
