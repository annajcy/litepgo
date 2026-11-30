#pragma once

#include "litepgo/solver/line_search/line_search_policy.hpp"

namespace litepgo::solver {

class ArmijoLineSearch final : public LineSearchPolicy {
  public:
    explicit ArmijoLineSearch(double c1 = 1e-4, int max_trials = 30, double shrink_factor = 0.5);
    double c1() const noexcept { return c1_; }
    LineSearchResult search(const LineSearchContext& context) const override;

  private:
    double c1_;
};

} // namespace litepgo::solver
