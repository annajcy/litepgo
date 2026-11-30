#pragma once

#include <algorithm>
#include <cmath>
#include <limits>

namespace litepgo::solver::detail {

inline double energy_resolution(double energy) {
    return 16.0 * std::numeric_limits<double>::epsilon() * std::max(1.0, std::abs(energy));
}

} // namespace litepgo::solver::detail
