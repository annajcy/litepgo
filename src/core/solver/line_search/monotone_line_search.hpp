#pragma once

#include "litepgo/solver/line_search/line_search_policy.hpp"

namespace litepgo::solver {

class MonotoneLineSearch final : public LineSearchPolicy {
  public:
    using LineSearchPolicy::LineSearchPolicy;
    LineSearchResult search(const LineSearchContext& context) const override;
};

} // namespace litepgo::solver
