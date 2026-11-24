#include "litepgo/solver/detail/inertia_energy.hpp"
#include "litepgo/linalg/sparse_pattern.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace litepgo::solver::detail {

SpMat checked_inertia_mass(SpMat mass) {
    if (mass.rows() != mass.cols())
        throw std::invalid_argument("inertia requires a square mass matrix");
    mass.makeCompressed();
    if (!linalg::is_canonical(mass) || !mass.coeffs().allFinite())
        throw std::invalid_argument("InertiaEnergy requires a canonical finite mass matrix");
    const SpMat transpose = mass.transpose();
    if (!linalg::same_pattern(mass, transpose))
        throw std::invalid_argument("InertiaEnergy requires both triangles of the mass matrix");
    for (Eigen::Index i = 0; i < mass.nonZeros(); ++i) {
        const double a = mass.valuePtr()[i], b = transpose.valuePtr()[i];
        if (std::abs(a - b) > 1e-12 * std::max(std::abs(a), std::abs(b)))
            throw std::invalid_argument("InertiaEnergy requires a symmetric mass matrix");
        mass.valuePtr()[i] = std::midpoint(a, b);
    }
    return mass;
}

std::shared_ptr<const SpMat> scaled_inertia_mass(const SpMat& mass, double dt) {
    if (!std::isfinite(dt) || dt <= 0.)
        throw std::invalid_argument("inertia requires a positive finite time step");
    auto scaled = std::make_shared<SpMat>(mass);
    for (auto& value : scaled->coeffs()) {
        const double entry = value / dt / dt;
        if (!std::isfinite(entry) || (entry == 0. && value != 0.))
            throw std::overflow_error("scaled mass exceeds representable range");
        value = entry;
    }
    return scaled;
}

InertiaEnergy::InertiaEnergy(SpMat mass, const ConstVecRef& u_n, const ConstVecRef& v_n, double dt)
    : InertiaEnergy(scaled_inertia_mass(checked_inertia_mass(std::move(mass)), dt), u_n, v_n, dt) {}

InertiaEnergy::InertiaEnergy(std::shared_ptr<const SpMat> scaled_mass, const ConstVecRef& u_n, const ConstVecRef& v_n,
                             double dt)
    : Energy(static_cast<int>(scaled_mass->rows())), hessian_(std::move(scaled_mass)), u_n_(u_n) {
    if (u_n.size() != num_dofs() || v_n.size() != num_dofs())
        throw std::invalid_argument("InertiaEnergy requires M, u_n and v_n to share the same DOFs");
    if (!u_n.allFinite() || !v_n.allFinite())
        throw std::invalid_argument("InertiaEnergy requires a finite previous state");
    dt_v_n_ = dt * v_n;
    if (!dt_v_n_.allFinite())
        throw std::overflow_error("InertiaEnergy velocity increment exceeds representable range");
}

energy::EnergyValues InertiaEnergy::eval_impl(const ConstVecRef& u, bool gradient, bool hessian) const {
    // Subtract displacement coordinates first so a large common offset does not swallow dt*v_n.
    const Vec residual = (u - u_n_) - dt_v_n_;
    Vec force = *hessian_ * residual;
    energy::EnergyValues result{0.5 * residual.dot(force), std::nullopt, std::nullopt};
    if (gradient)
        result.gradient = std::move(force);
    if (hessian)
        result.hessian = *hessian_;
    return result;
}

energy::EnergyValues InertiaEnergy::eval_projected_values(const ConstVecRef& u, energy::EnergyEvaluation&) const {
    // Positive scaling preserves the positive semidefiniteness of the assembled mass.
    return eval_impl(u, true, true);
}

} // namespace litepgo::solver::detail
