#include "litepgo/solver/line_search/armijo_line_search.hpp"

#include "litepgo/solver/line_search/detail/precision.hpp"

#include <stdexcept>
#include <utility>

namespace litepgo::solver {

ArmijoLineSearch::ArmijoLineSearch(double c1) : c1_(c1) {
    if (!(0.0 < c1 && c1 < 1.0))
        throw std::invalid_argument("ArmijoLineSearch: c1 must lie in (0, 1)");
}

LineSearchResult ArmijoLineSearch::search(const LineSearchContext& ctx) const {
    const double current_energy = ctx.current.value();
    double alpha = ctx.max_alpha;
    Vec trial(ctx.x.size());
    LineSearchResult result;
    for (int j = 0; j < ctx.max_steps && alpha > 0.0; ++j, alpha *= ctx.shrink) {
        trial = ctx.x + alpha * ctx.d;
        if (trial == ctx.x)
            break;
        ++result.evaluations;
        auto evaluation = ctx.energy.evaluate(trial);
        const double change_bound = c1_ * alpha * ctx.initial_slope;
        if (evaluation->value() - current_energy <= change_bound)
            return {alpha, std::move(evaluation), result.evaluations, false};
        if (j == 0 && alpha == 1.0 && ctx.allow_gradient_fallback) {
            const auto change = detail::full_step_energy_change(ctx, *evaluation);
            if (change && *change < 0.0 && *change <= change_bound)
                return {alpha, std::move(evaluation), result.evaluations, true};
        }
    }
    return result;
}

} // namespace litepgo::solver
