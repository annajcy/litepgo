#include "litepgo/solver/line_search/monotone_line_search.hpp"
#include "litepgo/energy/scalar/nonfinite_energy.hpp"

#include "litepgo/solver/line_search/detail/precision.hpp"

#include <utility>

namespace litepgo::solver {

MonotoneLineSearch::MonotoneLineSearch(int max_trials, double shrink_factor, double gradient_fallback_direction_limit)
    : LineSearchPolicy(max_trials, shrink_factor), gradient_fallback_direction_limit_(gradient_fallback_direction_limit) {
    if (!std::isfinite(gradient_fallback_direction_limit) || gradient_fallback_direction_limit < 0.0)
        throw std::invalid_argument("MonotoneLineSearch: gradient_fallback_direction_limit must be finite and nonnegative");
}

LineSearchResult MonotoneLineSearch::search(const LineSearchContext& ctx) const {
    const double current_energy = ctx.current.value();
    const double energy_bound = current_energy + detail::energy_resolution(current_energy);
    double alpha = ctx.max_alpha;
    Vec trial(ctx.x.size());
    LineSearchResult result;
    for (int j = 0; j < max_trials() && alpha > 0.0; ++j, alpha *= shrink_factor()) {
        trial = ctx.x + alpha * ctx.d;
        if (trial == ctx.x)
            break;
        ++result.evaluations;
        try {
            auto evaluation = ctx.energy.evaluate(trial);
            if (evaluation->value() <= energy_bound)
                return {alpha, std::move(evaluation), result.evaluations, false, result.checked_gradient_fallback};
            if (j == 0 && alpha == 1.0 && ctx.reliable_direction &&
                ctx.scaled_direction_norm <= gradient_fallback_direction_limit_ && ctx.initial_slope < 0.0 &&
                -0.5 * ctx.initial_slope <= detail::energy_resolution(current_energy)) {
                result.checked_gradient_fallback = true;
                const Vec gradient = evaluation->gradient();
                if (ctx.fixed.reduce(gradient).cwiseAbs().maxCoeff() < ctx.gradient_norm) {
                    const auto change = detail::simpson_energy_change(ctx, gradient, alpha);
                    if (change && *change < 0.0)
                        return {alpha, std::move(evaluation), result.evaluations, true, true};
                }
            }
        } catch (const energy::NonfiniteEnergy&) {
            if (ctx.trials)
                ctx.trials->push_back({alpha, std::numeric_limits<double>::quiet_NaN(), energy_bound - current_energy, "nonfinite_trial"});
        }
    }
    return result;
}

} // namespace litepgo::solver
