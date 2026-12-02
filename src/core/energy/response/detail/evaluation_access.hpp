#pragma once
#include "litepgo/energy/response/response.hpp"

namespace litepgo::energy::detail {
// Internal borrows remain valid until the evaluation is destroyed.
struct ResponseEvaluationAccess {
    static const Vec& value(ResponseEvaluation& e) {
        if (!e.value_)
            e.save_value(e.value_impl());
        return *e.value_;
    }
};
} // namespace litepgo::energy::detail
