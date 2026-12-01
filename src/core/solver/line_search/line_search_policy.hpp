#pragma once

#include "litepgo/common/types.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace litepgo::energy {
class Energy;
class EnergyEvaluation;
}

namespace litepgo::solver {

struct LineSearchTrial {
    double alpha;
    double energy_change;
    double change_bound;
    const char* decision;
};

// Borrowed for one search. Trial evaluations must lie on x + alpha*d,
// with 0 < alpha <= max_alpha.
struct LineSearchContext {
    const energy::Energy& energy;
    energy::EnergyEvaluation& current;
    const Vec& x;
    const Vec& d;
    double max_alpha;
    double initial_slope;
    std::vector<LineSearchTrial>* trials = nullptr;
};

struct LineSearchResult {
    double alpha = 0.0;
    // Null on failure. On success this must evaluate x + alpha*d.
    std::shared_ptr<energy::EnergyEvaluation> evaluation;
    int evaluations = 0;

    // Validate the policy result and return its full position, or nullopt on a failed search.
    std::optional<Vec> accepted_position(const LineSearchContext& context) const;
};

class LineSearchPolicy {
  public:
    explicit LineSearchPolicy(int max_trials = 30, double shrink_factor = 0.5)
        : max_trials_(max_trials), shrink_factor_(shrink_factor) {
        if (max_trials < 1)
            throw std::invalid_argument("line search: max_trials must be positive");
        if (!(shrink_factor > 0.0 && shrink_factor < 1.0))
            throw std::invalid_argument("line search: shrink_factor must lie in (0, 1)");
    }
    int max_trials() const noexcept { return max_trials_; }
    double shrink_factor() const noexcept { return shrink_factor_; }
    virtual ~LineSearchPolicy() = default;
    virtual LineSearchResult search(const LineSearchContext& context) const = 0;

  private:
    int max_trials_;
    double shrink_factor_;
};

} // namespace litepgo::solver
