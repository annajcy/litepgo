#include "litepgo/solver/line_search/monotone_line_search.hpp"

#include "litepgo/solver/line_search/detail/precision.hpp"

#include <utility>

namespace litepgo::solver {

LineSearchResult MonotoneLineSearch::search(const LineSearchContext& ctx) const {
    const double current_energy = ctx.current.value();
    const double energy_bound = current_energy + detail::energy_resolution(current_energy);
    double alpha = ctx.max_alpha;
    Vec trial(ctx.x.size());
    LineSearchResult result;
    for (int j = 0; j < ctx.max_steps && alpha > 0.0; ++j, alpha *= ctx.shrink) {
        trial = ctx.x + alpha * ctx.d;
        if (trial == ctx.x)
            break;
        ++result.evaluations;
        auto evaluation = ctx.energy.evaluate(trial);
        if (evaluation->value() <= energy_bound)
            return {alpha, std::move(evaluation), result.evaluations, false};
        if (j == 0 && alpha == 1.0 && ctx.allow_gradient_fallback) {
            const auto change = detail::full_step_energy_change(ctx, *evaluation);
            if (change && *change < 0.0)
                return {alpha, std::move(evaluation), result.evaluations, true};
        }
    }
    return result;
}

} // namespace litepgo::solver
