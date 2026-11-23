#pragma once

#include "litepgo/solver/line_search/line_search_policy.hpp"

namespace litepgo::solver {

class ArmijoLineSearch final : public LineSearchPolicy {
  public:
    explicit ArmijoLineSearch(double c1 = 1e-4, int energy_noise_ulps = 8, int max_trials = 30, double shrink_factor = 0.5);
    double c1() const noexcept { return c1_; }
    int energy_noise_ulps() const noexcept { return energy_noise_ulps_; }
    double energy_noise(double current_energy) const noexcept;
    LineSearchResult search(const LineSearchContext& context) const override;

  private:
    double c1_;
    int energy_noise_ulps_;
};

} // namespace litepgo::solver
