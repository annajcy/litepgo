#pragma once
#include "litepgo/energy/response/response.hpp"
#include "litepgo/solver/newton.hpp"
#include <functional>
#include <memory>

namespace litepgo::solver {
// p -> equilibrium displacement, starting from the same initial state for each evaluation.
// Fixed indices AND values are independent of p. Callbacks must be deterministic.
// make_energy(p) supplies the total potential. At fixed u, make_response(u) supplies the
// parameter derivative of its state gradient, including all parameter-dependent loads.
// JVP/VJP use one directional/adjoint solve without forming the state Jacobian.
// Each evaluation retains its equilibrium and prepares exact stiffness on first derivative use.
// Derivatives require an isolated equilibrium and use the exact, unshifted Hessian.
class StaticEquilibriumResponse : public energy::Response {
  public:
    using MakeEnergy = std::function<std::shared_ptr<energy::Energy>(const Vec&)>;
    using MakeResponse = std::function<std::shared_ptr<energy::Response>(const Vec&)>;
    StaticEquilibriumResponse(int num_parameters, dof::DofReduction fixed, Vec initial, NewtonOptions options,
                              MakeEnergy make_energy, MakeResponse make_response, ConvergenceCheck convergence);

    int num_inputs() const noexcept override {
        return setup_->num_parameters;
    }
    int num_outputs() const noexcept override {
        return setup_->fixed.num_dofs();
    }

  private:
    std::shared_ptr<energy::ResponseEvaluation> make_evaluation(const ConstVecRef& p) const override;
    class Evaluation;
    struct Setup {
        int num_parameters;
        dof::DofReduction fixed;
        Vec initial;
        NewtonOptions options;
    };
    struct Callbacks {
        MakeEnergy make_energy;
        MakeResponse make_response;
        ConvergenceCheck converged;
    };
    std::shared_ptr<const Setup> setup_;
    Callbacks callbacks_;
};
} // namespace litepgo::solver
