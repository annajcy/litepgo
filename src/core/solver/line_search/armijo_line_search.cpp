#include "litepgo/solver/line_search/armijo_line_search.hpp"
#include "litepgo/energy/scalar/energy.hpp"
#include "litepgo/energy/scalar/nonfinite_energy.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace litepgo::solver {

ArmijoLineSearch::ArmijoLineSearch(double c1, int max_trials, double shrink_factor)
    : LineSearchPolicy(max_trials, shrink_factor), c1_(c1) {
    if (!(0.0 < c1 && c1 < 1.0))
        throw std::invalid_argument("ArmijoLineSearch: c1 must lie in (0, 1)");
}

LineSearchResult ArmijoLineSearch::search(const LineSearchContext& ctx) const {
    ctx.current.value(); // Invalid base energy must propagate before trying smaller steps.
    double alpha = ctx.max_alpha;
    Vec trial(ctx.x.size());
    LineSearchResult result;
    for (int j = 0; j < max_trials() && alpha > 0.0; ++j, alpha *= shrink_factor()) {
        trial = ctx.x + alpha * ctx.d;
        const double change_bound = c1_ * alpha * ctx.initial_slope;
        if (trial == ctx.x) {
            if (ctx.trials)
                ctx.trials->push_back({alpha, 0., change_bound, "unchanged_coordinates"});
            break;
        }
        ++result.evaluations;
        if (ctx.trials)
            ctx.trials->push_back({alpha, std::numeric_limits<double>::quiet_NaN(), change_bound, "nonfinite_trial"});
        try {
            auto evaluation = ctx.energy.evaluate(trial);
            const double delta = ctx.current.energy_change_to(*evaluation);
            const bool sufficient = delta <= change_bound;
            if (ctx.trials) {
                ctx.trials->back().energy_change = delta;
                ctx.trials->back().decision = sufficient ? "accepted" : "insufficient_decrease";
            }
            if (sufficient)
                return {alpha, std::move(evaluation), result.evaluations};
        } catch (const energy::NonfiniteEnergy&) {
            if (ctx.trials)
                ctx.trials->back().decision = "nonfinite_trial";
        }
    }
    return result;
}

} // namespace litepgo::solver
