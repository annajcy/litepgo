#pragma once

#include <Eigen/Core>
#include <functional>

namespace litepgo::fem {

// Returns finite, positive density per unit rest volume at an integration point.
// The arguments are the zero-based cell index and the physical rest position.
using VolumeDensity = std::function<double(int, const Eigen::Vector3d&)>;

} // namespace litepgo::fem
