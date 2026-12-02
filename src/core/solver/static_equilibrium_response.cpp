#include "litepgo/solver/static_equilibrium_response.hpp"

#include "litepgo/energy/response/detail/evaluation_access.hpp"
#include "litepgo/energy/scalar/detail/evaluation_access.hpp"
#include "litepgo/linalg/sparse_solver/auto_sparse_solver.hpp"

#include <algorithm>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace litepgo::solver {

StaticEquilibriumResponse::StaticEquilibriumResponse(int num_parameters, dof::DofReduction fixed, Vec initial,
                                                     NewtonOptions options, MakeEnergy make_energy,
                                                     MakeResponse make_response, ConvergenceCheck convergence)
    : setup_(std::make_shared<Setup>(num_parameters, std::move(fixed), std::move(initial), std::move(options))),
      callbacks_{std::move(make_energy), std::move(make_response), std::move(convergence)} {
    if (num_parameters <= 0 || setup_->initial.size() != num_outputs() || !setup_->initial.allFinite() ||
        !callbacks_.make_energy || !callbacks_.make_response || !callbacks_.converged)
        throw std::invalid_argument("StaticEquilibriumResponse: invalid dimensions, initial state or callbacks");
    setup_->options.validate();
}

namespace {

// At one converged state, B is the fixed-pose force derivative and K_ff is the exact free stiffness.
// Direct and adjoint products reuse the same factorization because K_ff is symmetric.
class EquilibriumLinearization {
  public:
    EquilibriumLinearization(SpMat stiffness, std::shared_ptr<energy::Response> force, const Vec& parameters)
        : stiffness_(std::move(stiffness)), force_model_(std::move(force)) {
        if (!solver_.compute(stiffness_))
            throw std::domain_error("StaticEquilibriumResponse: singular equilibrium stiffness");
        force_ = force_model_->evaluate(parameters);
    }

    energy::ResponseEvaluation& force() const {
        return *force_;
    }

    Vec solve(const Vec& rhs) const {
        if (!rhs.allFinite())
            throw std::domain_error("StaticEquilibriumResponse: nonfinite sensitivity right-hand side");
        Vec solution = solver_.solve(rhs);
        // Scale both sides before checking ||K_ff x - rhs|| <= 1e-8 (1 + ||rhs||).
        const double scale = std::max(1., rhs.lpNorm<Eigen::Infinity>());
        const Vec scaled_rhs = rhs / scale;
        const Vec residual = stiffness_ * (solution / scale) - scaled_rhs;
        if (!solution.allFinite() || !(residual.norm() <= 1e-8 * (1. / scale + scaled_rhs.norm())))
            throw std::domain_error("StaticEquilibriumResponse: inaccurate sensitivity solve");
        return solution;
    }

  private:
    SpMat stiffness_;
    linalg::AutoIndefiniteSparseSolver solver_;
    std::shared_ptr<energy::Response> force_model_;
    std::shared_ptr<energy::ResponseEvaluation> force_;
};

} // namespace

class StaticEquilibriumResponse::Evaluation final : public energy::ResponseEvaluation {
  public:
    Evaluation(std::shared_ptr<const Setup> setup, Callbacks callbacks, const ConstVecRef& parameters)
        : ResponseEvaluation(setup->num_parameters, setup->fixed.num_dofs()), setup_(std::move(setup)),
          callbacks_(std::move(callbacks)), parameters_(parameters) {}

  private:
    Vec value_impl() override {
        auto potential = callbacks_.make_energy(parameters_);
        if (!potential || potential->num_dofs() != num_outputs())
            throw std::invalid_argument("StaticEquilibriumResponse: incompatible energy");
        linalg::AutoIndefiniteSparseSolver forward_solver;
        std::shared_ptr<energy::EnergyEvaluation> final_state;
        auto result = newton_solve(*potential, setup_->fixed, setup_->initial, setup_->options, forward_solver,
                                   callbacks_.converged, {}, &final_state);
        if (result.status != NewtonStatus::Converged)
            throw std::domain_error("StaticEquilibriumResponse: equilibrium did not converge");
        potential_ = std::move(potential);
        potential_state_ = std::move(final_state);
        return std::move(result.x);
    }

    // An all-fixed state must still converge before returning its zero derivative.
    EquilibriumLinearization* linearization() {
        const Vec& u = energy::detail::ResponseEvaluationAccess::value(*this);
        if (!setup_->fixed.num_free())
            return nullptr;
        if (!linearization_) {
            auto force = callbacks_.make_response(u);
            if (!force || force->num_inputs() != num_inputs() || force->num_outputs() != num_outputs())
                throw std::invalid_argument("StaticEquilibriumResponse: incompatible force response");
            const SpMat& exact = energy::detail::EvaluationAccess::hessian(*potential_state_);
            linearization_.emplace(setup_->fixed.reduce(exact), std::move(force), parameters_);
        }
        return &*linearization_;
    }

    Vec jvp_impl(const ConstVecRef& v) override {
        Vec du = Vec::Zero(num_outputs());
        if (auto* tangent = linearization())
            setup_->fixed.expand(tangent->solve(-setup_->fixed.reduce(tangent->force().jvp(v))), du);
        return du;
    }

    Vec vjp_impl(const ConstVecRef& w) override {
        auto* tangent = linearization();
        if (!tangent)
            return Vec::Zero(num_inputs());
        Vec adjoint = Vec::Zero(num_outputs());
        setup_->fixed.expand(tangent->solve(setup_->fixed.reduce(w)), adjoint);
        return -tangent->force().vjp(adjoint);
    }

    SpMat jacobian_impl() override {
        const auto& fixed = setup_->fixed;
        const int nfree = fixed.num_free();
        if (nfree > std::numeric_limits<SpMat::StorageIndex>::max() / num_inputs())
            throw std::overflow_error(
                "StaticEquilibriumResponse: explicit Jacobian exceeds sparse index range; use JVP or VJP");
        SpMat J(num_outputs(), num_inputs());
        auto* tangent = linearization();
        if (!tangent)
            return J;

        const SpMat B = tangent->force().jacobian();
        Vec rhs(nfree);
        J.reserve(nfree * num_inputs());
        for (int c = 0; c < num_inputs(); ++c) {
            rhs.setZero();
            for (SpMat::InnerIterator entry(B, c); entry; ++entry) {
                const int i = fixed.free_index(static_cast<int>(entry.row()));
                if (i >= 0)
                    rhs[i] = -entry.value();
            }
            const Vec du = tangent->solve(rhs);
            J.startVec(c);
            for (int i = 0; i < nfree; ++i)
                J.insertBack(fixed.free_dofs()[i], c) = du[i];
        }
        J.finalize();
        return J;
    }

    std::shared_ptr<const Setup> setup_;
    Callbacks callbacks_;
    Vec parameters_;
    std::shared_ptr<energy::Energy> potential_;
    std::shared_ptr<energy::EnergyEvaluation> potential_state_;
    std::optional<EquilibriumLinearization> linearization_;
};

std::shared_ptr<energy::ResponseEvaluation> StaticEquilibriumResponse::make_evaluation(const ConstVecRef& p) const {
    return std::make_shared<Evaluation>(setup_, callbacks_, p);
}

} // namespace litepgo::solver
