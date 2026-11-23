#include "litepgo/solver/newton.hpp"
#include "litepgo/solver/line_search/armijo_line_search.hpp"
#include "litepgo/solver/line_search/monotone_line_search.hpp"
#include "bindings.hpp"
#include "convergence.hpp"
#include "litepgo/dof/dof_reduction.hpp"
#include "litepgo/energy/scalar/energy.hpp"
#include "litepgo/linalg/sparse_solver/auto_sparse_solver.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/shared_ptr.h>

#include <functional>
#include <limits>
#include <optional>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::solver::binding {
void bind_newton(nb::module_& m) {
    nb::enum_<NewtonStatus>(m, "NewtonStatus")
        .value("Converged", NewtonStatus::Converged)
        .value("MaxIterations", NewtonStatus::MaxIterations)
        .value("StepTooSmall", NewtonStatus::StepTooSmall)
        .value("NoDescentDirection", NewtonStatus::NoDescentDirection)
        .value("PrecisionStagnation", NewtonStatus::PrecisionStagnation);

    nb::class_<NewtonConvergenceState>(m, "ConvergenceState")
        .def_ro("iteration", &NewtonConvergenceState::iteration)
        .def_ro("energy", &NewtonConvergenceState::energy)
        .def_ro("gradient_norm", &NewtonConvergenceState::gradient_norm)
        .def_ro("project_hessian", &NewtonConvergenceState::project_hessian)
        .def_ro("newton_correction_norm", &NewtonConvergenceState::newton_correction_norm)
        .def_ro("diagonal_shifts", &NewtonConvergenceState::diagonal_shifts)
        .def_ro("linear_backward_error", &NewtonConvergenceState::linear_backward_error);
    nb::class_<AbsoluteConvergence>(m, "AbsoluteConvergence")
        .def(nb::init<double>(), "tolerance"_a)
        .def_prop_ro("tolerance", &AbsoluteConvergence::tolerance)
        .def("__call__", &AbsoluteConvergence::operator());

    nb::class_<CombinedConvergence>(m, "CombinedConvergence")
        .def(nb::init<double, double, double, double, double, double>(), "absolute_tolerance"_a, "relative_tolerance"_a,
             "force_scale"_a, "correction_tolerance"_a, "coordinate_scale"_a, "backward_error_tolerance"_a)
        .def_ro("absolute_tolerance", &CombinedConvergence::absolute_tolerance)
        .def_ro("relative_tolerance", &CombinedConvergence::relative_tolerance)
        .def_ro("force_scale", &CombinedConvergence::force_scale)
        .def_ro("correction_tolerance", &CombinedConvergence::correction_tolerance)
        .def_ro("coordinate_scale", &CombinedConvergence::coordinate_scale)
        .def_ro("backward_error_tolerance", &CombinedConvergence::backward_error_tolerance)
        .def("__call__", &CombinedConvergence::operator());

    nb::class_<LineSearchPolicy>(m, "LineSearchPolicy")
        .def_prop_ro("max_trials", &LineSearchPolicy::max_trials)
        .def_prop_ro("shrink_factor", &LineSearchPolicy::shrink_factor);
    nb::class_<MonotoneLineSearch, LineSearchPolicy>(m, "MonotoneLineSearch")
        .def(nb::init<int, double, double>(), "max_trials"_a = 30, "shrink_factor"_a = 0.5,
             "gradient_fallback_direction_limit"_a = MonotoneLineSearch{}.gradient_fallback_direction_limit())
        .def_prop_ro("gradient_fallback_direction_limit", &MonotoneLineSearch::gradient_fallback_direction_limit);
    nb::class_<ArmijoLineSearch, LineSearchPolicy>(m, "ArmijoLineSearch")
        .def(nb::init<double, int, int, double>(), "c1"_a = 1e-4, "energy_noise_ulps"_a = 8,
             "max_trials"_a = 30, "shrink_factor"_a = 0.5)
        .def_prop_ro("c1", &ArmijoLineSearch::c1)
        .def_prop_ro("energy_noise_ulps", &ArmijoLineSearch::energy_noise_ulps)
        .def("energy_noise", &ArmijoLineSearch::energy_noise, "current_energy"_a);

    nb::class_<NewtonOptions>(m, "NewtonOptions")
        .def(
            "__init__",
            [](NewtonOptions* self, int max_iterations, bool project_hessian, double max_coordinate_step,
               bool detect_precision_stagnation, double precision_coordinate_scale,
               std::shared_ptr<LineSearchPolicy> line_search) {
                new (self) NewtonOptions{max_iterations,
                                         project_hessian,
                                         max_coordinate_step,
                                         detect_precision_stagnation,
                                         precision_coordinate_scale,
                                         std::move(line_search)};
            },
            "max_iterations"_a = 50, "project_hessian"_a = true, nb::kw_only(),
            "max_coordinate_step"_a = std::numeric_limits<double>::infinity(),
            "detect_precision_stagnation"_a = false, "precision_coordinate_scale"_a = 1.0,
            "line_search"_a.none() = nb::none())
        .def_rw("max_iterations", &NewtonOptions::max_iterations)
        .def_rw("project_hessian", &NewtonOptions::project_hessian)
        .def_rw("max_coordinate_step", &NewtonOptions::max_coordinate_step)
        .def_rw("detect_precision_stagnation", &NewtonOptions::detect_precision_stagnation)
        .def_rw("precision_coordinate_scale", &NewtonOptions::precision_coordinate_scale)
        .def_rw("line_search", &NewtonOptions::line_search, nb::for_setter(nb::arg().none()));

    nb::class_<LineSearchTrial>(m, "LineSearchTrial")
        .def_ro("alpha", &LineSearchTrial::alpha)
        .def_ro("energy_change", &LineSearchTrial::energy_change)
        .def_ro("change_bound", &LineSearchTrial::change_bound)
        .def_ro("simpson_change", &LineSearchTrial::simpson_change)
        .def_prop_ro("decision", [](const LineSearchTrial& trial) { return trial.decision; });

    nb::class_<NewtonStep>(m, "NewtonStep")
        .def_ro("iteration", &NewtonStep::iteration)
        .def_ro("energy", &NewtonStep::energy)
        .def_ro("gradient_norm", &NewtonStep::gradient_norm)
        .def_ro("pattern_changed", &NewtonStep::pattern_changed)
        .def_ro("diagonal_shifts", &NewtonStep::diagonal_shifts)
        .def_ro("feasible_step", &NewtonStep::feasible_step)
        .def_ro("step", &NewtonStep::step)
        .def_ro("line_search_trials", &NewtonStep::line_search_trials)
        .def_ro("fallback_eligible", &NewtonStep::fallback_eligible)
        .def_ro("initial_slope", &NewtonStep::initial_slope)
        .def_ro("line_search_evaluations", &NewtonStep::line_search_evaluations)
        .def_ro("scaled_direction_norm", &NewtonStep::scaled_direction_norm)
        .def_ro("linear_backward_error", &NewtonStep::linear_backward_error)
        .def_ro("precision_stagnation_steps", &NewtonStep::precision_stagnation_steps)
        .def_ro("used_gradient_fallback", &NewtonStep::used_gradient_fallback);

    nb::class_<NewtonResult>(m, "NewtonResult")
        .def_ro("status", &NewtonResult::status)
        .def_ro("x", &NewtonResult::x)
        .def_ro("energy", &NewtonResult::energy)
        .def_ro("gradient_norm", &NewtonResult::gradient_norm)
        .def_ro("iterations", &NewtonResult::iterations)
        .def_ro("scaled_direction_norm", &NewtonResult::scaled_direction_norm)
        .def_ro("linear_backward_error", &NewtonResult::linear_backward_error)
        .def_ro("precision_stagnation_steps", &NewtonResult::precision_stagnation_steps);

    // Mirrors the C++ signature; solver defaults to AutoSparseSolver(). The solve runs
    // without the GIL; the Python callback takes it back per call. It receives each
    // NewtonStep by value, so Python may keep it after the call.
    m.def(
        "newton_solve",
        [](energy::Energy& energy, const dof::DofReduction& fixed, const ConstVecRef& x0, const NewtonOptions& options,
           linalg::SparseSolver* solver, std::optional<std::function<void(NewtonStep)>> on_iteration,
           nb::object convergence) {
            const auto check = convergence_check(convergence);
            std::function<void(const NewtonStep&)> callback;
            if (on_iteration) {
                callback = [&on_iteration](const NewtonStep& step) {
                    nb::gil_scoped_acquire acquire;
                    (*on_iteration)(step);
                };
            }
            nb::gil_scoped_release release;
            if (solver != nullptr) {
                return newton_solve(energy, fixed, x0, options, *solver, check, callback);
            }
            linalg::AutoSparseSolver default_solver;
            return newton_solve(energy, fixed, x0, options, default_solver, check, callback);
        },
        "energy"_a, "fixed"_a, "x0"_a, "options"_a, "solver"_a = nb::none(), "on_iteration"_a = nb::none(),
        nb::kw_only(), "convergence"_a,
        "Minimize energy from x0 with Newton's method; fixed DOFs keep their x0 values. Pass "
        "AutoIndefiniteSparseSolver() with project_hessian=False.");
}
} // namespace litepgo::solver::binding
