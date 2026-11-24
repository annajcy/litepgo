#include "litepgo/fem/assembly/detail/mass_assembly.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"
#include "litepgo/fem/quadrature/3d/gauss_legendre_3d.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <string>

namespace litepgo::fem {
namespace {

using HexBlock = Eigen::Matrix<double, 8, 8>;
using HexGradients = Eigen::Matrix<double, 8, 3>;
using HexRule = GaussLegendre3D<4>;

struct HexMassPoint {
    Eigen::Matrix<double, 8, 1> values;
    HexGradients gradients;
    HexBlock weighted_products;
};

const auto& hex_mass_points() {
    static const auto points = [] {
        std::array<HexMassPoint, HexRule::num_points> result;
        for (int q = 0; q < HexRule::num_points; ++q) {
            const Eigen::Vector3d xi = HexRule::points().row(q).transpose();
            const auto N = HexQ1Basis::eval_N(xi);
            result[q] = {N, HexQ1Basis::eval_dN_dxi(xi), (N * N.transpose()) * HexRule::weights()[q]};
        }
        return result;
    }();
    return points;
}

HexBlock element_mass(const Eigen::Matrix<double, 3, 8>& X, const Eigen::Vector3d& origin, const VolumeDensity& density,
                      int cell) {
    HexBlock block = HexBlock::Zero();
    for (const auto& point : hex_mass_points()) {
        const double det = (X * point.gradients).determinant();
        if (!std::isfinite(det) || det <= 0)
            throw std::invalid_argument("hex mass matrix requires a positive finite rest Jacobian at cell " +
                                        std::to_string(cell));
        const double rho = detail::sample_density(density, cell, origin + X * point.values);
        // The reference weights are below one. Scale the larger factor first
        // so rho * det need not fit and a tiny factor is not rounded away early.
        const auto [smaller, larger] = std::minmax(rho, det);
        block += (point.weighted_products * larger) * smaller;
    }
    return block;
}

} // namespace

SpMat assemble_volume_mass_matrix(const mesh::HexMesh& mesh, HexQ1Basis, const VolumeDensity& density) {
    return detail::expand_xyz(detail::assemble_scalar_mass<HexQ1Basis>(mesh, density, element_mass));
}

} // namespace litepgo::fem
