#include "litepgo/solver/lbfgs.hpp"
#include "litepgo/dof/reduced_matrix.hpp"
#include "litepgo/energy/scalar/detail/evaluation_access.hpp"
#include "litepgo/solver/line_search/armijo_line_search.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <optional>

namespace litepgo::solver {
namespace {
using Clock = std::chrono::steady_clock;
double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

struct Pair {
    Vec dx, dg;
    double inv_curvature, coefficient;
};
} // namespace

LBFGSResult lbfgs_solve(const energy::Energy& energy, const dof::DofReduction& fixed, const ConstVecRef& x0,
                        const LBFGSOptions& options, double tolerance, linalg::SparseSolver& solver,
                        const LBFGSCallback& on_iteration) {
    if (fixed.num_dofs() != energy.num_dofs() || x0.size() != fixed.num_dofs() || !x0.allFinite())
        throw std::invalid_argument("lbfgs_solve: invalid initial state or reduction");
    if (options.max_iterations < 0 || options.history_size < 1 || options.refresh_interval < 1 ||
        !std::isfinite(options.diagonal_shift) || options.diagonal_shift < 0 || !(options.max_coordinate_step > 0) ||
        !std::isfinite(tolerance) || tolerance < 0)
        throw std::invalid_argument("lbfgs_solve: invalid options or tolerance");

    LBFGSResult result;
    result.x = x0;
    auto evaluation = energy.evaluate(result.x);
    Vec full = Vec::Zero(x0.size());
    evaluation->max_feasible_step(full);
    if (!fixed.num_free()) {
        result.energy = evaluation->value();
        result.status = LBFGSStatus::Converged;
        return result;
    }
    using energy::detail::EvaluationAccess;
    Vec gradient = fixed.reduce(EvaluationAccess::gradient(*evaluation));
    result.energy = evaluation->value();
    std::optional<dof::ReducedMatrix> matrix;
    std::deque<Pair> history;
    const ArmijoLineSearch default_policy;
    const LineSearchPolicy* policy = options.line_search ? options.line_search.get() : &default_policy;
    while (true) {
        result.gradient_norm = gradient.lpNorm<Eigen::Infinity>();
        if (result.gradient_norm <= tolerance) {
            result.status = LBFGSStatus::Converged;
            break;
        }
        if (result.iterations == options.max_iterations)
            break;
        if (result.iterations % options.refresh_interval == 0) {
            auto start = Clock::now();
            const auto& H = EvaluationAccess::projected_hessian(*evaluation);
            bool analyze = !matrix || !matrix->has_pattern(H);
            if (analyze)
                matrix.emplace(fixed, H);
            else
                matrix->assign(H);
            matrix->add_to_diagonal(options.diagonal_shift);
            bool ok = (!analyze || solver.analyze(matrix->matrix())) && solver.factorize(matrix->matrix());
            result.preconditioner_seconds += seconds_since(start);
            if (!ok) {
                result.status = LBFGSStatus::PreconditionerFailed;
                break;
            }
        }
        auto start = Clock::now();
        Vec q = gradient;
        for (auto it = history.rbegin(); it != history.rend(); ++it) {
            it->coefficient = it->inv_curvature * it->dx.dot(q);
            q -= it->coefficient * it->dg;
        }
        Vec direction = solver.solve(q);
        for (const auto& pair : history)
            direction += (pair.coefficient - pair.inv_curvature * pair.dg.dot(direction)) * pair.dx;
        direction = -direction;
        double slope = gradient.dot(direction);
        if (slope >= 0) {
            history.clear();
            direction = solver.solve(-gradient);
            slope = gradient.dot(direction);
        }
        result.direction_seconds += seconds_since(start);
        if (!std::isfinite(slope) || slope >= 0) {
            result.status = LBFGSStatus::NoDescentDirection;
            break;
        }

        start = Clock::now();
        fixed.expand(direction, full);
        const double cap = std::min(1., options.max_coordinate_step / direction.lpNorm<Eigen::Infinity>());
        const double feasible = evaluation->max_feasible_step(cap * full);
        result.ccd_seconds += seconds_since(start);
        if (!(feasible > 0 && feasible <= 1)) {
            result.status = LBFGSStatus::StepTooSmall;
            break;
        }
        start = Clock::now();
        std::vector<LineSearchTrial> trials;
        const auto search = policy->search({energy, *evaluation, result.x, full, cap * feasible, fixed, slope,
                                            result.gradient_norm, false, 0., on_iteration ? &trials : nullptr});
        result.line_search_seconds += seconds_since(start);
        if (on_iteration)
            on_iteration(result.iterations, result.gradient_norm, trials);
        if (!search.evaluation) {
            if (search.alpha != 0.)
                throw std::logic_error("line search returned a step without an evaluation");
            result.status = LBFGSStatus::StepTooSmall;
            break;
        }
        if (!(search.alpha > 0 && search.alpha <= cap * feasible))
            throw std::logic_error("line search returned a step outside the feasible bound");
        Vec next = result.x + search.alpha * full;
        if (next == result.x)
            throw std::logic_error("line search returned a step that does not move the iterate");
        start = Clock::now();
        Vec next_gradient = fixed.reduce(EvaluationAccess::gradient(*search.evaluation));
        result.line_search_seconds += seconds_since(start);
        Vec dx = fixed.reduce(next - result.x);
        Vec dg = next_gradient - gradient;
        const double curvature = dx.dot(dg);
        if (curvature > 1e-12 * dx.norm() * dg.norm()) {
            if (history.size() == static_cast<size_t>(options.history_size))
                history.pop_front();
            history.push_back({std::move(dx), std::move(dg), 1. / curvature, 0.});
        }
        result.x.swap(next);
        gradient.swap(next_gradient);
        evaluation = search.evaluation;
        result.energy = evaluation->value();
        ++result.iterations;
    }
    return result;
}
} // namespace litepgo::solver
