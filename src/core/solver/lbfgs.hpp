#pragma once

#include "litepgo/dof/dof_reduction.hpp"
#include "litepgo/energy/scalar/energy.hpp"
#include "litepgo/linalg/sparse_solver/sparse_solver.hpp"
#include "litepgo/solver/line_search/line_search_policy.hpp"

#include <functional>

namespace litepgo::solver {

struct LBFGSOptions {
    int max_iterations = 300;
    int history_size = 12;
    int refresh_interval = 50;
    double diagonal_shift = 0.01;
    double max_coordinate_step = 0.02;
    std::shared_ptr<LineSearchPolicy> line_search; // null selects Armijo
};

enum class LBFGSStatus { Converged, MaxIterations, PreconditionerFailed, NoDescentDirection, StepTooSmall };

struct LBFGSResult {
    Vec x; // last accepted state, with fixed coordinates preserved
    LBFGSStatus status = LBFGSStatus::MaxIterations;
    int iterations = 0; // accepted updates
    double energy = 0, gradient_norm = 0;
    double preconditioner_seconds = 0, direction_seconds = 0, ccd_seconds = 0, line_search_seconds = 0;
};

// Callback receives the number of accepted updates before this search, its starting residual and trials.
using LBFGSCallback = std::function<void(int, double, const std::vector<LineSearchTrial>&)>;

LBFGSResult lbfgs_solve(const energy::Energy& energy, const dof::DofReduction& fixed, const ConstVecRef& x0,
                        const LBFGSOptions& options, double tolerance, linalg::SparseSolver& solver,
                        const LBFGSCallback& on_iteration = {});

} // namespace litepgo::solver
