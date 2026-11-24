#include "litepgo/solver/detail/inertia_energy.hpp"
#include "litepgo/linalg/sparse_pattern.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace litepgo::solver::detail {

InertiaEnergy::InertiaEnergy(SpMat mass, const ConstVecRef& u_n, const ConstVecRef& v_n, double dt)
    : Energy(static_cast<int>(mass.rows())), hessian_(std::move(mass)), u_n_(u_n) {
    if (!std::isfinite(dt) || dt <= 0.)
        throw std::invalid_argument("InertiaEnergy requires a positive finite time step");
    if (hessian_.cols() != num_dofs() || u_n.size() != num_dofs() || v_n.size() != num_dofs())
        throw std::invalid_argument("InertiaEnergy requires M, u_n and v_n to share the same DOFs");
    if (!u_n.allFinite() || !v_n.allFinite())
        throw std::invalid_argument("InertiaEnergy requires a finite previous state");
    dt_v_n_ = dt * v_n;
    if (!dt_v_n_.allFinite())
        throw std::overflow_error("InertiaEnergy velocity increment exceeds representable range");

    hessian_.makeCompressed();
    if (!linalg::is_canonical(hessian_) || !hessian_.coeffs().allFinite())
        throw std::invalid_argument("InertiaEnergy requires a canonical finite mass matrix");
    const SpMat transpose = hessian_.transpose();
    if (!linalg::same_pattern(hessian_, transpose))
        throw std::invalid_argument("InertiaEnergy requires both triangles of the mass matrix");
    for (Eigen::Index i = 0; i < hessian_.nonZeros(); ++i) {
        const double a = hessian_.valuePtr()[i], b = transpose.valuePtr()[i];
        if (std::abs(a - b) > 1e-12 * std::max(std::abs(a), std::abs(b)))
            throw std::invalid_argument("InertiaEnergy requires a symmetric mass matrix");
        // Remove assembly roundoff and avoid forming dt^2 outside floating-point range.
        const double mass_entry = std::midpoint(a, b);
        const double scaled = mass_entry / dt / dt;
        if (!std::isfinite(scaled) || (scaled == 0. && mass_entry != 0.))
            throw std::overflow_error("InertiaEnergy scaled mass exceeds representable range");
        hessian_.valuePtr()[i] = scaled;
    }
}

energy::EnergyValues InertiaEnergy::eval_impl(const ConstVecRef& u, bool gradient, bool hessian) const {
    // Subtract displacement coordinates first so a large common offset does not swallow dt*v_n.
    const Vec residual = (u - u_n_) - dt_v_n_;
    Vec force = hessian_ * residual;
    energy::EnergyValues result{0.5 * residual.dot(force), std::nullopt, std::nullopt};
    if (gradient)
        result.gradient = std::move(force);
    if (hessian)
        result.hessian = hessian_;
    return result;
}

energy::EnergyValues InertiaEnergy::eval_projected_values(const ConstVecRef& u, energy::EnergyEvaluation&) const {
    // Positive scaling preserves the positive semidefiniteness of the assembled mass.
    return eval_impl(u, true, true);
}

} // namespace litepgo::solver::detail
