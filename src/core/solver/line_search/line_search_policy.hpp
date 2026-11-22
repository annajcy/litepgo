#pragma once

#include "litepgo/common/types.hpp"

#include <memory>

namespace litepgo::dof {
class DofReduction;
}

namespace litepgo::energy {
class Energy;
class EnergyEvaluation;
}

namespace litepgo::solver {

// Borrowed for one search. Trial evaluations must lie on x + alpha*d,
// with 0 < alpha <= max_alpha.
struct LineSearchContext {
    const energy::Energy& energy;
    energy::EnergyEvaluation& current;
    const Vec& x;
    const Vec& d;
    double max_alpha;
    const dof::DofReduction& fixed;
    double initial_slope;
    double gradient_norm;
    int max_steps;
    double shrink;
    bool allow_gradient_fallback;
};

struct LineSearchResult {
    double alpha = 0.0;
    // Null on failure. On success this must evaluate x + alpha*d.
    std::shared_ptr<energy::EnergyEvaluation> evaluation;
    int evaluations = 0;
    bool used_gradient_fallback = false;
};

class LineSearchPolicy {
  public:
    virtual ~LineSearchPolicy() = default;
    virtual LineSearchResult search(const LineSearchContext& context) const = 0;
};

} // namespace litepgo::solver
