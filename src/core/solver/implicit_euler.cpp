#include "litepgo/solver/implicit_euler.hpp"

#include "litepgo/energy/scalar/weighted_sum_energy.hpp"
#include "litepgo/solver/detail/inertia_energy.hpp"

namespace litepgo::solver {

ImplicitEuler::ImplicitEuler(SpMat mass) : mass_(detail::checked_inertia_mass(std::move(mass))) {}

ImplicitEulerStepResult ImplicitEuler::step(std::shared_ptr<energy::Energy> potential, const dof::DofReduction& fixed,
                                            const DynamicState& state, double dt, const NewtonOptions& options,
                                            linalg::SparseSolver& solver, const ConvergenceCheck& convergence,
                                            const std::function<void(const NewtonStep&)>& on_iteration) const {
    if (!potential || potential->num_dofs() != mass_.rows() || fixed.num_dofs() != mass_.rows())
        throw std::invalid_argument("ImplicitEuler requires potential, constraints and mass on the same full DOFs");

    std::shared_ptr<const SpMat> scaled;
    {
        std::lock_guard lock(cache_mutex_);
        if (!scaled_mass_ || cached_dt_ != dt) {
            scaled_mass_ = detail::scaled_inertia_mass(mass_, dt);
            cached_dt_ = dt;
        }
        scaled = scaled_mass_;
    }
    auto inertia = std::make_shared<detail::InertiaEnergy>(std::move(scaled), state.u, state.v, dt);
    energy::WeightedSumEnergy objective({{std::move(inertia), 1.}, {std::move(potential), 1.}});
    ImplicitEulerStepResult result;
    result.newton = newton_solve(objective, fixed, state.u, options, solver, convergence, on_iteration);
    if (result.newton.status == NewtonStatus::Converged) {
        Vec velocity = (result.newton.x - state.u) / dt;
        if (!velocity.allFinite())
            throw std::overflow_error("ImplicitEuler next velocity exceeds representable range");
        result.next = DynamicState{result.newton.x, std::move(velocity)};
    }
    return result;
}

} // namespace litepgo::solver
