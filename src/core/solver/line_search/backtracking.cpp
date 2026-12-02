#include "litepgo/solver/line_search/armijo_line_search.hpp"
#include "litepgo/solver/line_search/monotone_line_search.hpp"

#include "litepgo/energy/scalar/energy.hpp"
#include "litepgo/energy/scalar/nonfinite_energy.hpp"
#include "litepgo/solver/line_search/detail/precision.hpp"

#include <limits>
#include <utility>

namespace litepgo::solver {
namespace {

struct Decrease {
    double change;
    bool accepted;
};

template <class Bound, class Compare>
LineSearchResult backtrack(const LineSearchContext& ctx, const LineSearchPolicy& policy, Bound bound, Compare compare) {
    LineSearchResult result;
    Vec trial(ctx.x.size());
    double alpha = ctx.max_alpha;
    for (int j = 0; j < policy.max_trials() && alpha > 0.; ++j, alpha *= policy.shrink_factor()) {
        trial = ctx.x + alpha * ctx.d;
        const double limit = bound(alpha);
        if (trial == ctx.x) {
            if (ctx.trials)
                ctx.trials->push_back({alpha, 0., limit, "unchanged_coordinates"});
            break;
        }
        if (!trial.allFinite()) {
            if (ctx.trials)
                ctx.trials->push_back({alpha, std::numeric_limits<double>::quiet_NaN(), limit, "nonfinite_trial"});
            continue;
        }
        ++result.evaluations;
        try {
            auto evaluation = ctx.energy.evaluate(trial);
            const auto [change, accepted] = compare(*evaluation, limit);
            if (ctx.trials)
                ctx.trials->push_back({alpha, change, limit, accepted ? "accepted" : "insufficient_decrease"});
            if (accepted)
                return {alpha, std::move(evaluation), result.evaluations};
        } catch (const energy::NonfiniteEnergy&) {
            if (ctx.trials)
                ctx.trials->push_back({alpha, std::numeric_limits<double>::quiet_NaN(), limit, "nonfinite_trial"});
        }
    }
    return result;
}

} // namespace

ArmijoLineSearch::ArmijoLineSearch(double c1, int max_trials, double shrink_factor)
    : LineSearchPolicy(max_trials, shrink_factor), c1_(c1) {
    if (!(0.0 < c1 && c1 < 1.0))
        throw std::invalid_argument("ArmijoLineSearch: c1 must lie in (0, 1)");
}

LineSearchResult ArmijoLineSearch::search(const LineSearchContext& ctx) const {
    ctx.current.value(); // A nonfinite base must propagate outside the trial loop.
    return backtrack(
        ctx, *this, [&](double alpha) { return c1_ * alpha * ctx.initial_slope; },
        [&](energy::EnergyEvaluation& trial, double limit) {
            const double change = ctx.current.energy_change_to(trial);
            return Decrease{change, change <= limit};
        });
}

LineSearchResult MonotoneLineSearch::search(const LineSearchContext& ctx) const {
    const double base = ctx.current.value();
    const double ceiling = base + detail::energy_resolution(base);
    return backtrack(
        ctx, *this, [&](double) { return ceiling - base; },
        [&](energy::EnergyEvaluation& trial, double) {
            const double value = trial.value();
            return Decrease{value - base, value <= ceiling};
        });
}

} // namespace litepgo::solver
