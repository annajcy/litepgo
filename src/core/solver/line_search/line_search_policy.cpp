#include "litepgo/solver/line_search/line_search_policy.hpp"

#include "litepgo/energy/scalar/detail/evaluation_access.hpp"

#include <cmath>

namespace litepgo::solver {

std::optional<Vec> LineSearchResult::accepted_position(const LineSearchContext& context) const {
    if (!evaluation) {
        if (alpha != 0.)
            throw std::logic_error("line search returned a step without an evaluation");
        return std::nullopt;
    }
    if (!(alpha > 0. && alpha <= context.max_alpha && std::isfinite(alpha)))
        throw std::logic_error("line search returned a step outside the feasible bound");
    Vec next = context.x + alpha * context.d;
    if (next == context.x)
        throw std::logic_error("line search returned a step that does not move the iterate");
    if (!energy::detail::EvaluationAccess::is_at(*evaluation, context.energy, next))
        throw std::logic_error("line search returned an evaluation for a different model or position");
    return next;
}

} // namespace litepgo::solver
