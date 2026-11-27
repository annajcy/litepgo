#include "litepgo/solver/line_search/armijo_line_search.hpp"
#include "litepgo/energy/scalar/nonfinite_energy.hpp"

#include "litepgo/solver/line_search/detail/precision.hpp"

#include <stdexcept>
#include <utility>

namespace litepgo::solver {

ArmijoLineSearch::ArmijoLineSearch(double c1, int energy_noise_ulps, int max_trials, double shrink_factor)
    : LineSearchPolicy(max_trials, shrink_factor), c1_(c1), energy_noise_ulps_(energy_noise_ulps) {
    if (!(0.0 < c1 && c1 < 1.0))
        throw std::invalid_argument("ArmijoLineSearch: c1 must lie in (0, 1)");
    if (energy_noise_ulps < 1)
        throw std::invalid_argument("ArmijoLineSearch: energy_noise_ulps must be positive");
}

double ArmijoLineSearch::energy_noise(double current_energy) const noexcept {
    const double magnitude = std::abs(current_energy);
    const double next = std::nextafter(magnitude, std::numeric_limits<double>::infinity());
    const double ulp = std::isfinite(next) ? next - magnitude : magnitude - std::nextafter(magnitude, 0.0);
    return energy_noise_ulps_ * ulp;
}

LineSearchResult ArmijoLineSearch::search(const LineSearchContext& ctx) const {
    const double current_energy = ctx.current.value();
    const double noise = energy_noise(current_energy);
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
            const double delta = evaluation->value() - current_energy;
            const double margin = delta - change_bound;
            const bool sufficient = margin < -noise;
            if (ctx.trials) {
                ctx.trials->back().energy_change = delta;
                ctx.trials->back().decision = sufficient ? "accepted" : "insufficient_decrease";
            }
            if (sufficient)
                return {alpha, std::move(evaluation), result.evaluations, false, result.checked_gradient_fallback};
            if (std::isfinite(margin) && std::abs(margin) <= noise) {
                result.checked_gradient_fallback = true;
                const auto change = detail::simpson_energy_change(ctx, evaluation->gradient(), alpha);
                if (ctx.trials) {
                    auto& trial_log = ctx.trials->back();
                    trial_log.decision = change ? "simpson_insufficient" : "fallback_unavailable";
                    if (change)
                        trial_log.simpson_change = *change;
                }
                if (change && *change < 0.0 && *change <= change_bound) {
                    if (ctx.trials)
                        ctx.trials->back().decision = "accepted_simpson";
                    return {alpha, std::move(evaluation), result.evaluations, true, true};
                }
            }
        } catch (const energy::NonfiniteEnergy&) {
            if (ctx.trials)
                ctx.trials->back().decision = "nonfinite_trial";
        }
    }
    return result;
}

} // namespace litepgo::solver
