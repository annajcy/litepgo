#include "litepgo/solver/implicit_euler.hpp"
#include "bindings.hpp"
#include "convergence.hpp"
#include "detail/sparse_matrix.hpp"
#include "litepgo/linalg/sparse_solver/auto_sparse_solver.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::solver::binding {

void bind_implicit_euler(nb::module_& m) {
    nb::class_<DynamicState>(m, "DynamicState")
        .def(nb::init<Vec, Vec>(), "u"_a, "v"_a)
        .def_prop_ro("u", [](const DynamicState& s) { return s.u; })
        .def_prop_ro("v", [](const DynamicState& s) { return s.v; });
    nb::class_<ImplicitEulerStepResult>(m, "ImplicitEulerStepResult")
        .def_ro("next", &ImplicitEulerStepResult::next)
        .def_ro("newton", &ImplicitEulerStepResult::newton);
    nb::class_<ImplicitEuler>(m, "ImplicitEuler")
        .def(
            "__init__",
            [](ImplicitEuler* self, linalg::binding::SparseArgument mass) {
                new (self) ImplicitEuler(std::move(mass.matrix));
            },
            "mass"_a)
        .def(
            "step",
            [](const ImplicitEuler& integrator, std::shared_ptr<energy::Energy> potential,
               const dof::DofReduction& fixed, const DynamicState& state, double dt, const NewtonOptions& options,
               linalg::SparseSolver* solver, std::optional<std::function<void(NewtonStep)>> on_iteration,
               nb::object convergence) {
                const auto check = convergence_check(convergence);
                const std::function<void(const NewtonStep&)> callback =
                    on_iteration ? *on_iteration : std::function<void(NewtonStep)>{};
                nb::gil_scoped_release release;
                if (solver)
                    return integrator.step(potential, fixed, state, dt, options, *solver, check, callback);
                linalg::AutoSparseSolver default_solver;
                return integrator.step(potential, fixed, state, dt, options, default_solver, check, callback);
            },
            "potential"_a, "fixed"_a, "state"_a, "dt"_a, nb::kw_only(), "options"_a, "solver"_a = nb::none(),
            "on_iteration"_a = nb::none(), "convergence"_a,
            "Advance an undamped displacement step using the end-of-step potential. next is None unless Newton "
            "converges.");
}

} // namespace litepgo::solver::binding
