#pragma once

#include "litepgo/solver/newton.hpp"

#include <mutex>

namespace litepgo::solver {

struct DynamicState {
    Vec u, v; // Full generalized displacement and its time derivative, in mass-matrix order.
};

struct ImplicitEulerStepResult {
    std::optional<DynamicState> next;
    NewtonResult newton;
};

class ImplicitEuler final {
  public:
    // Full, symmetric positive-semidefinite mass matrix with both triangles stored.
    explicit ImplicitEuler(SpMat mass);

    // Evaluate the supplied end-of-step potential in displacement coordinates.
    // Fixed DOFs retain state.u. Only a converged solve produces a next state.
    ImplicitEulerStepResult step(std::shared_ptr<energy::Energy> potential, const dof::DofReduction& fixed,
                                 const DynamicState& state, double dt, const NewtonOptions& options,
                                 linalg::SparseSolver& solver, const ConvergenceCheck& convergence,
                                 const std::function<void(const NewtonStep&)>& on_iteration = {}) const;

  private:
    SpMat mass_;
    mutable std::mutex cache_mutex_;
    mutable double cached_dt_ = 0.;
    mutable std::shared_ptr<const SpMat> scaled_mass_;
};

} // namespace litepgo::solver
