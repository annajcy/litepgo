#include "../testing/element_formula_energy.hpp"
#include "litepgo/fem/response/interpolated_response.hpp"
#include "litepgo/solver/lbfgs.hpp"
#include "litepgo/solver/line_search/armijo_line_search.hpp"
#include "litepgo/solver/line_search/monotone_line_search.hpp"
#include "litepgo/solver/newton.hpp"

#include "litepgo/dof/constant_dof_map.hpp"
#include "litepgo/energy/response/affine_response.hpp"
#include "litepgo/energy/scalar/mesh_energy.hpp"
#include "litepgo/energy/scalar/quadratic_energy.hpp"
#include "litepgo/energy/scalar/weighted_sum_energy.hpp"
#include "litepgo/fem/material/volumetric/neo_hookean.hpp"
#include "litepgo/linalg/sparse_solver/auto_sparse_solver.hpp"
#include "litepgo/linalg/sparse_solver/eigen_ldlt.hpp"

#include "../testing/test_energies.hpp"

#include <Eigen/Dense>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

namespace litepgo::solver::test {

namespace {

using energy::test::DoubleWellChain;
using energy::test::HalfSpaceBarrier;
using energy::test::SwitchingEnergy;
using litepgo::dof::DofReduction;

SpMat spd_matrix(int n) {
    std::vector<litepgo::Triplet> entries;
    for (int i = 0; i < n; ++i) {
        entries.emplace_back(i, i, 4.0 + i);
        if (i + 1 < n) {
            entries.emplace_back(i, i + 1, -1.0);
            entries.emplace_back(i + 1, i, -1.0);
        }
    }
    SpMat A(n, n);
    A.setFromTriplets(entries.begin(), entries.end());
    return A;
}

NewtonOptions options() {
    NewtonOptions result;

    return result;
}

NewtonResult solve(litepgo::energy::Energy& energy, const Vec& x0, std::vector<int> fixed = {},
                   const NewtonOptions& opts = options(), std::vector<NewtonStep>* steps = nullptr) {
    litepgo::linalg::AutoIndefiniteSparseSolver solver;
    return litepgo::solver::newton_solve(energy, dof::DofReduction(energy.num_dofs(), std::move(fixed)), x0, opts,
                                         solver, litepgo::solver::AbsoluteConvergence(1e-10),
                                         [&](const NewtonStep& step) {
                                             if (steps != nullptr) {
                                                 steps->push_back(step);
                                             }
                                         });
}

// Value x^2 / 2 per DOF, but a gradient of the wrong sign: every Newton direction
// raises the energy, so the line search must give up.
class WrongGradientEnergy final : public litepgo::energy::FixedPatternEnergy {
  public:
    explicit WrongGradientEnergy(int n) : energy::FixedPatternEnergy(energy::test::chain_pattern(n, {})) {}

  private:
    double eval_values(const litepgo::ConstVecRef& x, Vec* gradient, SpMat* hessian) const override {
        if (gradient != nullptr) {
            *gradient = -x;
        }
        if (hessian != nullptr) {
            std::fill(hessian->valuePtr(), hessian->valuePtr() + hessian->nonZeros(), 1.0);
        }
        return 0.5 * x.squaredNorm();
    }
};

// A broken energy must be rejected before the linear solve.
class BrokenHessianEnergy final : public litepgo::energy::FixedPatternEnergy {
  public:
    explicit BrokenHessianEnergy(int n) : energy::FixedPatternEnergy(energy::test::chain_pattern(n, {})) {}

  private:
    double eval_values(const litepgo::ConstVecRef& x, Vec* gradient, SpMat* hessian) const override {
        if (gradient != nullptr) {
            *gradient = x;
        }
        if (hessian != nullptr) {
            std::fill(hessian->valuePtr(), hessian->valuePtr() + hessian->nonZeros(), std::nan(""));
        }
        return 0.5 * x.squaredNorm();
    }
};

} // namespace

TEST(Newton, RejectsPolicyResultOutsideFeasibleBound) {
    class InvalidPolicy final : public LineSearchPolicy {
      public:
        LineSearchResult search(const LineSearchContext& context) const override {
            // Return a valid evaluation with a step length that exceeds the cap.
            return {2.0 * context.max_alpha, context.energy.evaluate(context.x), 1};
        }
    };
    litepgo::energy::QuadraticEnergy energy(spd_matrix(1), Vec::Zero(1));
    NewtonOptions opts;
    opts.line_search = std::make_shared<InvalidPolicy>();
    EXPECT_THROW(solve(energy, Vec::Ones(1), {}, opts), std::logic_error);
}

TEST(LineSearch, BothSolversRejectEvaluationsFromAnotherPointOrModel) {
    struct WrongEvaluation final : LineSearchPolicy {
        explicit WrongEvaluation(const energy::Energy* other) : other(other) {}
        LineSearchResult search(const LineSearchContext& ctx) const override {
            auto state = other ? other->evaluate(ctx.x + ctx.max_alpha * ctx.d) : ctx.energy.evaluate(ctx.x);
            return {ctx.max_alpha, std::move(state), 1};
        }
        const energy::Energy* other;
    };
    energy::QuadraticEnergy model(spd_matrix(1)), other(spd_matrix(1));
    const Vec x = Vec::Ones(1);
    for (const energy::Energy* wrong_model : std::array<const energy::Energy*, 2>{nullptr, &other}) {
        auto policy = std::make_shared<WrongEvaluation>(wrong_model);
        NewtonOptions newton;
        newton.line_search = policy;
        EXPECT_THROW(solve(model, x, {}, newton), std::logic_error);
        LBFGSOptions lbfgs;
        lbfgs.line_search = policy;
        linalg::EigenLDLT linear;
        EXPECT_THROW(lbfgs_solve(model, DofReduction(1, {}), x, lbfgs, 0., linear), std::logic_error);
    }
}

TEST(LineSearch, BacktracksOnOverflowingCoordinatesBeforeEvaluatingEnergy) {
    const double max = std::numeric_limits<double>::max();
    const Vec x = Vec::Constant(1, .75 * max), direction = Vec::Constant(1, .5 * max);
    energy::QuadraticEnergy energy(SpMat(1, 1), Vec::Constant(1, -1. / max));
    const auto current = energy.evaluate(x);
    const MonotoneLineSearch monotone;
    const ArmijoLineSearch armijo;
    for (const LineSearchPolicy* policy : std::array<const LineSearchPolicy*, 2>{&monotone, &armijo}) {
        std::vector<LineSearchTrial> trials;
        const auto result = policy->search({energy, *current, x, direction, 1., -.5, &trials});
        ASSERT_EQ(result.alpha, .5);
        EXPECT_EQ(result.evaluations, 1);
        ASSERT_EQ(trials.size(), 2);
        EXPECT_STREQ(trials.front().decision, "nonfinite_trial");
        EXPECT_STREQ(trials.back().decision, "accepted");
    }
}

TEST(Newton, PublishesOnlyTheCurrentSuccessfullyReturnedEquilibrium) {
    energy::QuadraticEnergy energy(spd_matrix(1), Vec::Zero(1));
    linalg::EigenLDLT linear;
    const AbsoluteConvergence convergence(0.);
    NewtonOptions opts;
    opts.max_iterations = 0;
    std::shared_ptr<energy::EnergyEvaluation> state;
    for (const DofReduction& fixed : {DofReduction(1, {}), DofReduction(1, {0})}) {
        ASSERT_EQ(newton_solve(energy, fixed, Vec::Zero(1), opts, linear, convergence, {}, &state).status,
                  NewtonStatus::Converged);
        ASSERT_TRUE(state);
        const auto reject = [](NewtonConvergenceState) { return false; };
        EXPECT_NE(newton_solve(energy, fixed, Vec::Ones(1), opts, linear, reject, {}, &state).status,
                  NewtonStatus::Converged);
        EXPECT_FALSE(state);
    }
    const auto fail = [](const NewtonStep&) { throw std::runtime_error("iteration callback failed"); };
    EXPECT_THROW(newton_solve(energy, DofReduction(1, {}), Vec::Zero(1), opts, linear, convergence, fail, &state),
                 std::runtime_error);
    EXPECT_FALSE(state);
}

TEST(Newton, SolvesAQuadraticInOneStep) {
    const SpMat A = spd_matrix(6);
    const Vec b = Vec::LinSpaced(6, -1.0, 2.0);
    litepgo::energy::QuadraticEnergy energy(A, b);
    const NewtonResult result = solve(energy, Vec::Zero(6));
    EXPECT_EQ(result.status, NewtonStatus::Converged);
    EXPECT_EQ(result.iterations, 1);
    const Vec expected = Eigen::MatrixXd(A).ldlt().solve(-b);
    EXPECT_LT((result.x - expected).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LE(result.gradient_norm, 1e-10);
}

TEST(Newton, PropagatesNeoHookeanTrialOverflowWithoutRetrying) {
    const dof::ConstantDofMap map(mesh::TetTopology(4, {{0, 1, 2, 3}}), 9);
    auto Fp =
        std::make_shared<litepgo::energy::AffineResponse>(litepgo::SpMat(9, 3), Eigen::Matrix3d::Identity().reshaped());
    // A tiny stiffness gives a finite Newton direction whose initial trial overflows ||F||^2.
    auto theta = std::make_shared<litepgo::energy::AffineResponse>(litepgo::SpMat(2, 3), Eigen::Vector2d(0, 1e-155));
    int trial_evaluations = 0;
    auto elastic = std::make_shared<litepgo::testing::ElementFormulaEnergy>(
        map,
        [Fp, theta, &trial_evaluations](int, const Vec& x, Vec* g, Eigen::MatrixXd* H) {
            if (!g && !H)
                ++trial_evaluations;
            const fem::VolumetricMaterialInputs inputs{x.reshaped(3, 3), Eigen::Matrix3d::Identity(),
                                                       Eigen::Vector2d(0, 1e-155)};
            if (g) {
                const Eigen::Matrix3d P = fem::NeoHookean::eval_dW_dF(inputs);
                *g = P.reshaped();
            }
            if (H)
                *H = fem::NeoHookean::eval_d2W_dF2(inputs);
            return fem::NeoHookean::eval_W(inputs);
        },
        [](int, const Vec& x, const Vec& dx) {
            const fem::VolumetricMaterialInputs input{x.reshaped(3, 3), Eigen::Matrix3d::Identity(),
                                                      Eigen::Vector2d(0, 1e-155)};
            const fem::VolumetricMaterialInputs delta{dx.reshaped(3, 3), Eigen::Matrix3d::Zero(),
                                                      Eigen::Vector2d::Zero()};
            return fem::NeoHookean::eval_feasible_step(input, delta);
        });
    const Vec x0 = Eigen::Matrix3d::Identity().reshaped();
    Vec direction = Vec::Zero(9);
    direction[0] = 5e154;
    EXPECT_DOUBLE_EQ(elastic->evaluate(x0)->max_feasible_step(direction), 1);
    const Vec trial = x0 + direction;
    ASSERT_TRUE(trial.allFinite());
    EXPECT_THROW(elastic->evaluate(trial)->value(), std::domain_error);

    Vec load = Vec::Zero(9);
    load[0] = -1;
    auto loading = std::make_shared<energy::QuadraticEnergy>(SpMat(9, 9), load);
    energy::WeightedSumEnergy energy({{elastic, 1}, {loading, 1}});
    ASSERT_TRUE(std::isfinite(energy.evaluate(x0)->value()));
    NewtonOptions opts = options();
    opts.max_iterations = 1;
    opts.project_hessian = false;
    linalg::EigenLDLT solver;
    std::vector<NewtonStep> steps;
    trial_evaluations = 0;
    EXPECT_THROW(newton_solve(energy, dof::DofReduction(9, {1, 2, 3, 4, 5, 6, 7, 8}), x0, opts, solver,
                              litepgo::solver::AbsoluteConvergence(1e-10),
                              [&](const NewtonStep& step) { steps.push_back(step); }),
                 std::domain_error);
    EXPECT_EQ(trial_evaluations, 1);
    EXPECT_TRUE(steps.empty());
}

TEST(Newton, StillBacktracksWhenFiniteTrialEnergyIncreases) {
    DoubleWellChain energy(3);
    const Vec x0 = Vec::Constant(3, 0.6);
    const double initial_energy = energy.evaluate(x0)->value();
    NewtonOptions opts = options();
    opts.max_iterations = 1;
    opts.project_hessian = false;
    std::vector<NewtonStep> steps;
    const auto result = solve(energy, x0, {}, opts, &steps);
    EXPECT_EQ(result.status, NewtonStatus::MaxIterations);
    EXPECT_EQ(result.iterations, 1);
    EXPECT_LT(result.energy, initial_energy);
    ASSERT_FALSE(steps.empty());
    EXPECT_DOUBLE_EQ(steps.front().feasible_step, 1);
    EXPECT_GT(steps.front().step, 0);
    EXPECT_LT(steps.front().step, 1);
    EXPECT_GT(steps.front().line_search_evaluations, 1);
}

TEST(Newton, StopsAtOnceWhenAlreadyConverged) {
    litepgo::energy::QuadraticEnergy energy(spd_matrix(4));
    std::vector<NewtonStep> steps;
    const NewtonResult result = solve(energy, Vec::Zero(4), {}, options(), &steps);
    EXPECT_EQ(result.status, NewtonStatus::Converged);
    EXPECT_EQ(result.iterations, 0);
    ASSERT_EQ(steps.size(), 1U);
    EXPECT_EQ(steps.front().iteration, 0);
}

TEST(Newton, KeepsFixedDofsAtTheirInitialValues) {
    const SpMat A = spd_matrix(6);
    const Vec b = Vec::LinSpaced(6, -1.0, 2.0);
    litepgo::energy::QuadraticEnergy energy(A, b);
    Vec x0 = Vec::Zero(6);
    x0[1] = 0.75;
    x0[4] = -1.5;
    const NewtonResult result = solve(energy, x0, {4, 1});
    ASSERT_EQ(result.status, NewtonStatus::Converged);
    EXPECT_EQ(result.x[1], 0.75);
    EXPECT_EQ(result.x[4], -1.5);

    // The free block solves A_ff x_f = -(b_f + A_fc x_c).
    const std::vector<int> free = {0, 2, 3, 5};
    const Eigen::MatrixXd dense = Eigen::MatrixXd(A);
    Eigen::MatrixXd A_ff(4, 4);
    Vec rhs(4);
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            A_ff(i, j) = dense(free[i], free[j]);
        }
        rhs[i] = -(b[free[i]] + dense(free[i], 1) * 0.75 + dense(free[i], 4) * -1.5);
    }
    const Vec expected = A_ff.ldlt().solve(rhs);
    for (int i = 0; i < 4; ++i) {
        EXPECT_NEAR(result.x[free[i]], expected[i], 1e-12);
    }
}

TEST(Newton, ConvergesOnANonlinearEnergyFromFarAway) {
    for (const bool kind : {true, false}) {
        DoubleWellChain energy(6);
        NewtonOptions opts = options();
        opts.project_hessian = kind;
        const NewtonResult result = solve(energy, Vec::LinSpaced(6, 3.0, 4.0), {}, opts);
        EXPECT_EQ(result.status, NewtonStatus::Converged);
        EXPECT_LE(energy.evaluate(result.x)->gradient().cwiseAbs().maxCoeff(), 1e-9);
    }
}

TEST(Newton, ShiftsTheDiagonalForAnIndefiniteExactHessian) {
    // At x = 0.1 the double wells are concave: the exact Hessian is indefinite.
    DoubleWellChain energy(4);
    NewtonOptions opts = options();
    opts.project_hessian = false;
    std::vector<NewtonStep> steps;
    const NewtonResult result = solve(energy, Vec::Constant(4, 0.1), {}, opts, &steps);
    EXPECT_EQ(result.status, NewtonStatus::Converged);
    ASSERT_FALSE(steps.empty());
    EXPECT_GT(steps.front().diagonal_shifts, 0);
}

TEST(Newton, StaysFeasibleAgainstABarrier) {
    // A quadratic pulls x_0 towards 3; the barrier keeps it below 1.
    SpMat A(3, 3);
    A.setIdentity();
    const Vec b = (Vec(3) << -3.0, 0.0, 0.0).finished();
    auto energy = litepgo::energy::WeightedSumEnergy({{std::make_shared<litepgo::energy::QuadraticEnergy>(A, b), 1.0},
                                                      {std::make_shared<HalfSpaceBarrier>(3, 0), 1.0}});
    std::vector<NewtonStep> steps;
    const NewtonResult result = solve(energy, Vec::Zero(3), {}, options(), &steps);
    ASSERT_EQ(result.status, NewtonStatus::Converged);
    EXPECT_LT(result.x[0], 1.0);
    // Minimizer of x^2/2 - 3x - log(1 - x): x^2 - 4x + 2 = 0, x = 2 - sqrt(2).
    EXPECT_NEAR(result.x[0], 2.0 - std::sqrt(2.0), 1e-9);
    ASSERT_FALSE(steps.empty());
    EXPECT_LT(steps.front().feasible_step, 1.0);
}

TEST(Newton, RejectsAnInfeasibleStart) {
    HalfSpaceBarrier energy(2, 0);
    EXPECT_THROW(solve(energy, Vec::Constant(2, 2.0)), std::domain_error);
}

TEST(Newton, FollowsAChangingPattern) {
    SwitchingEnergy energy(5);
    std::vector<NewtonStep> steps;
    const NewtonResult result = solve(energy, (Vec(5) << 1.0, 1.0, -2.0, 3.0, 0.5).finished(), {}, options(), &steps);
    EXPECT_EQ(result.status, NewtonStatus::Converged);
    EXPECT_LE(result.x.cwiseAbs().maxCoeff(), 1e-9);
    ASSERT_FALSE(steps.empty());
    EXPECT_TRUE(steps.front().pattern_changed);
}

TEST(Newton, ReportsTheIterationLimit) {
    DoubleWellChain energy(3);
    NewtonOptions opts = options();
    opts.max_iterations = 0;
    const NewtonResult result = solve(energy, Vec::Constant(3, 3.0), {}, opts);
    EXPECT_EQ(result.status, NewtonStatus::MaxIterations);
    EXPECT_EQ(result.iterations, 0);
    EXPECT_EQ(result.x, Vec::Constant(3, 3.0));
}

TEST(Newton, ReportsAFailedLineSearch) {
    WrongGradientEnergy energy(3);
    const NewtonResult result = solve(energy, Vec::Ones(3));
    EXPECT_EQ(result.status, NewtonStatus::StepTooSmall);
    EXPECT_EQ(result.x, Vec::Ones(3)); // no step was taken
}

TEST(Newton, RejectsAnInvalidHessian) {
    BrokenHessianEnergy energy(3);
    EXPECT_THROW(solve(energy, Vec::Ones(3), {}, options()), std::logic_error);
}

TEST(Newton, WithEveryDofFixedJustEvaluates) {
    litepgo::energy::QuadraticEnergy energy(spd_matrix(3));
    const Vec x0 = Vec::Ones(3);
    const NewtonResult result = solve(energy, x0, {0, 1, 2});
    EXPECT_EQ(result.status, NewtonStatus::Converged);
    EXPECT_EQ(result.x, x0);
    EXPECT_EQ(result.energy, energy.evaluate(x0)->value());
}

TEST(Newton, ChecksItsArguments) {
    litepgo::energy::QuadraticEnergy energy(spd_matrix(3));
    litepgo::linalg::AutoSparseSolver solver;
    EXPECT_THROW(
        litepgo::solver::newton_solve(energy, dof::DofReduction(3, {}), Vec::Zero(3), NewtonOptions(), solver, {}),
        std::invalid_argument); // no convergence policy
    EXPECT_THROW(litepgo::solver::newton_solve(energy, dof::DofReduction(4, {}), Vec::Zero(3), options(), solver,
                                               litepgo::solver::AbsoluteConvergence(1e-10)),
                 std::invalid_argument);
    EXPECT_THROW(MonotoneLineSearch(30, 1.0), std::invalid_argument);
}

} // namespace litepgo::solver::test

TEST(Newton, ReusesSymbolicAnalysisForUnchangedReturnedStructure) {
    using namespace litepgo;
    struct CountingSolver final : linalg::SparseSolver {
        int analyses = 0;
        linalg::EigenLDLT solver;
        bool analyze_pattern(const SpMat& A) override {
            ++analyses;
            return solver.analyze(A);
        }
        bool factor_values(const SpMat& A) override {
            return solver.factorize(A);
        }
        void solve_factored(const ConstVecRef& rhs, VecRef x) const override {
            solver.solve(rhs, x);
        }
    } linear;
    energy::test::DoubleWellChain energy(3);
    solver::NewtonOptions options;

    std::vector<solver::NewtonStep> steps;
    const auto result = solver::newton_solve(energy, dof::DofReduction(3, {}), Vec::Constant(3, 2.), options, linear,
                                             litepgo::solver::AbsoluteConvergence(1e-8),
                                             [&](const auto& step) { steps.push_back(step); });
    EXPECT_EQ(result.status, solver::NewtonStatus::Converged);
    ASSERT_GT(steps.size(), 2);
    EXPECT_EQ(linear.analyses, 1);
    EXPECT_TRUE(steps.front().pattern_changed);
    for (size_t i = 1; i < steps.size(); ++i)
        EXPECT_FALSE(steps[i].pattern_changed);
}

TEST(Newton, LimitsCoordinateMovementBeforeFeasibilityQuery) {
    using namespace litepgo;
    class BoundedQuadratic final : public energy::FixedPatternEnergy {
      public:
        mutable std::vector<Vec> directions;
        mutable int hessians = 0;
        BoundedQuadratic() : FixedPatternEnergy(energy::test::chain_pattern(2, {})) {}

      private:
        double eval_values(const ConstVecRef& x, Vec* gradient, SpMat* hessian) const override {
            const Vec residual = x - Eigen::Vector2d(1.0, -0.4);
            if (gradient)
                *gradient = residual;
            if (hessian) {
                ++hessians;
                hessian->valuePtr()[0] = hessian->valuePtr()[1] = 1.0;
            }
            return 0.5 * residual.squaredNorm();
        }
        double feasible_step(const ConstVecRef&, const ConstVecRef& direction) const override {
            directions.emplace_back(direction);
            return 0.5;
        }
    } energy;
    solver::NewtonOptions options;

    options.max_iterations = 1;
    options.max_coordinate_step = 0.1;
    linalg::AutoSparseSolver linear_solver;
    std::vector<solver::NewtonStep> steps;
    const auto result = solver::newton_solve(energy, dof::DofReduction(2, {}), Vec::Zero(2), options, linear_solver,
                                             litepgo::solver::AbsoluteConvergence(1e-10),
                                             [&](const auto& step) { steps.push_back(step); });
    ASSERT_EQ(energy.directions.size(), 2);
    EXPECT_EQ(energy.directions[0], Vec::Zero(2));
    EXPECT_NEAR(energy.directions[1].cwiseAbs().maxCoeff(), 0.1, 1e-15);
    EXPECT_LT((result.x - Eigen::Vector2d(0.05, -0.02)).norm(), 1e-15);
    EXPECT_DOUBLE_EQ(steps.front().step, 0.05);
    EXPECT_EQ(energy.hessians, result.iterations);
}

TEST(Newton, ChecksInitialFeasibilityBeforeStationaryOrFixedReturn) {
    using namespace litepgo;
    class Infeasible final : public energy::FixedPatternEnergy {
      public:
        Infeasible() : FixedPatternEnergy(energy::test::chain_pattern(2, {})) {}

      private:
        double eval_values(const ConstVecRef&, Vec*, SpMat*) const override {
            throw std::logic_error("initial feasibility must be checked before evaluation");
        }
        double feasible_step(const ConstVecRef&, const ConstVecRef& direction) const override {
            EXPECT_EQ(direction, Vec::Zero(2));
            throw std::domain_error("invalid initial geometry");
        }
    } energy;
    solver::NewtonOptions options;

    linalg::AutoSparseSolver linear_solver;
    for (const auto& fixed : {std::vector<int>{}, std::vector<int>{0, 1}}) {
        EXPECT_THROW(solver::newton_solve(energy, dof::DofReduction(2, fixed), Vec::Zero(2), options, linear_solver,
                                          litepgo::solver::AbsoluteConvergence(1e-10)),
                     std::domain_error);
    }
}

TEST(Newton, RejectsInvalidCoordinateStepLimits) {
    using namespace litepgo;
    SpMat identity(2, 2);
    identity.setIdentity();
    energy::QuadraticEnergy energy(identity);
    solver::NewtonOptions options;

    linalg::AutoSparseSolver linear_solver;
    for (double limit : {0.0, -1.0, -std::numeric_limits<double>::infinity(), std::nan("")}) {
        options.max_coordinate_step = limit;
        EXPECT_THROW(solver::newton_solve(energy, dof::DofReduction(2, {}), Vec::Ones(2), options, linear_solver,
                                          litepgo::solver::AbsoluteConvergence(1e-10)),
                     std::invalid_argument);
    }
}

TEST(CombinedConvergence, TwoPhasesRequireReliableFullCorrection) {
    using namespace litepgo::solver;
    const CombinedConvergence policy(1e-5, 1e-8, 2e6, 1e-12, 1., 1e-12);
    NewtonConvergenceState s;
    s.gradient_norm = 1e-3;
    s.project_hessian = false;
    EXPECT_FALSE(policy(s)); // No direction in the first phase.
    s.newton_correction_norm = 1e-13;
    s.diagonal_shifts = 0;
    s.linear_backward_error = 1e-14;
    EXPECT_TRUE(policy(s));
    s.project_hessian = true;
    EXPECT_FALSE(policy(s));
    s.project_hessian = false;
    s.diagonal_shifts = 1;
    EXPECT_FALSE(policy(s));
    s.diagonal_shifts = 0;
    s.linear_backward_error = 1e-10;
    EXPECT_FALSE(policy(s));
    s.linear_backward_error = 1e-14;
    s.newton_correction_norm = .1; // A CCD-shrunken step cannot substitute for this direction.
    EXPECT_FALSE(policy(s));
    s.newton_correction_norm = 1e-13;
    s.gradient_norm = 1.;
    EXPECT_FALSE(policy(s));
    s.gradient_norm = 1e-6;
    s.newton_correction_norm.reset();
    EXPECT_TRUE(policy(s)); // Ordinary absolute convergence needs no direction.
    s.gradient_norm = std::nan("");
    EXPECT_FALSE(policy(s));
}

TEST(CombinedConvergence, RejectsInvalidParameters) {
    using litepgo::solver::CombinedConvergence;
    EXPECT_THROW(CombinedConvergence(-1., 1e-8, 1., 1e-12, 1., 1e-12), std::invalid_argument);
    EXPECT_THROW(CombinedConvergence(1e-5, 1e-8, 0., 1e-12, 1., 1e-12), std::invalid_argument);
    EXPECT_THROW(CombinedConvergence(1e-5, 1e-8, 1., 1e-12, std::nan(""), 1e-12), std::invalid_argument);
}
