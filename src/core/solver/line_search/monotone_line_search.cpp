#include "litepgo/solver/line_search/monotone_line_search.hpp"
#include "litepgo/energy/scalar/energy.hpp"
#include "litepgo/energy/scalar/nonfinite_energy.hpp"

#include "litepgo/solver/line_search/detail/precision.hpp"

#include <limits>
#include <utility>

namespace litepgo::solver {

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
                return {alpha, std::move(evaluation), result.evaluations};
        } catch (const energy::NonfiniteEnergy&) {
            if (ctx.trials)
                ctx.trials->push_back({alpha, std::numeric_limits<double>::quiet_NaN(), energy_bound - current_energy, "nonfinite_trial"});
        }
    }
    return result;
}

} // namespace litepgo::solver
