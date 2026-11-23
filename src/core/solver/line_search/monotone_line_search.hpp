#pragma once

#include "litepgo/solver/line_search/line_search_policy.hpp"

#include <cmath>

namespace litepgo::solver {

class MonotoneLineSearch final : public LineSearchPolicy {
  public:
    explicit MonotoneLineSearch(int max_trials = 30, double shrink_factor = 0.5,
                                double gradient_fallback_direction_limit = std::sqrt(std::numeric_limits<double>::epsilon()));
    double gradient_fallback_direction_limit() const noexcept { return gradient_fallback_direction_limit_; }
    LineSearchResult search(const LineSearchContext& context) const override;

  private:
    double gradient_fallback_direction_limit_;
};

} // namespace litepgo::solver
