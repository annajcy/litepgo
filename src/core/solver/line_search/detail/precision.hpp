#pragma once

#include "litepgo/solver/line_search/line_search_policy.hpp"
#include "litepgo/dof/dof_reduction.hpp"
#include "litepgo/energy/scalar/energy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

namespace litepgo::solver::detail {

inline double energy_resolution(double energy) {
    return 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(energy));
}

inline std::optional<double> simpson_energy_change(const LineSearchContext& ctx, energy::EnergyEvaluation& trial, double alpha) {
    const Vec gradient = trial.gradient();
    if (!(ctx.fixed.reduce(gradient).cwiseAbs().maxCoeff() < ctx.gradient_norm))
        return std::nullopt;

    const auto midpoint = ctx.energy.evaluate(ctx.x + (0.5 * alpha) * ctx.d);
    const double midpoint_slope = midpoint->gradient().dot(ctx.d);
    const double final_slope = gradient.dot(ctx.d);
    // Simpson quadrature avoids subtracting two nearly identical total energies.
    const double change = alpha * (ctx.initial_slope + 4.0 * midpoint_slope + final_slope) / 6.0;
    if (!std::isfinite(change))
        return std::nullopt;
    return change;
}

} // namespace litepgo::solver::detail
