#include "litepgo/fem/assembly/detail/mass_assembly.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"
#include "litepgo/fem/quadrature/1d/gauss_legendre_1d.hpp"

#include <Eigen/Geometry>
#include <string>

namespace litepgo::fem {
namespace {

double tet_volume(const Eigen::Matrix<double, 3, 4>& X, int cell) {
    const double volume = X.col(1).dot(X.col(2).cross(X.col(3))) / 6.0;
    if (!std::isfinite(volume) || volume <= 0)
        throw std::invalid_argument("tet mass matrix requires positive finite rest volume at cell " +
                                    std::to_string(cell));
    return volume;
}

struct TetMassPoint {
    Eigen::Vector4d values;
    Eigen::Matrix4d weighted_products;
};

const auto& tet_mass_points() {
    static const auto points = [] {
        using Rule = GaussLegendre1D<4>;
        using LastAxisRule = GaussLegendre1D<2>;
        std::array<TetMassPoint, Rule::num_points * Rule::num_points * LastAxisRule::num_points> result;
        int q = 0;
        for (int i = 0; i < Rule::num_points; ++i) {
            const double r = Rule::points()[i];
            for (int j = 0; j < Rule::num_points; ++j) {
                const double b = Rule::points()[j];
                for (int k = 0; k < LastAxisRule::num_points; ++k) {
                    // Map the unit cube to the reference tetrahedron. A cubic integrand with the
                    // map's Jacobian has degrees at most 5, 4 and 3 along the cube axes.
                    const double s = (1.0 - r) * b;
                    const double t = (1.0 - r) * (1.0 - b) * LastAxisRule::points()[k];
                    const double weight = Rule::weights()[i] * Rule::weights()[j] * LastAxisRule::weights()[k] *
                                          (1.0 - r) * (1.0 - r) * (1.0 - b);
                    const auto N = TetP1Basis::eval_N(Eigen::Vector3d(r, s, t));
                    result[q++] = {N, weight * (N * N.transpose())};
                }
            }
        }
        return result;
    }();
    return points;
}

Eigen::Matrix4d element_mass(const Eigen::Matrix<double, 3, 4>& X, const Eigen::Vector3d& origin,
                             const VolumeDensity& density, int cell) {
    const double volume = tet_volume(X, cell);
    Eigen::Matrix4d block = Eigen::Matrix4d::Zero();
    for (const auto& point : tet_mass_points()) {
        const double rho = detail::sample_density(density, cell, origin + X * point.values);
        block += rho * point.weighted_products;
    }
    return (6.0 * block) * volume;
}

} // namespace

SpMat assemble_volume_mass_matrix(const mesh::TetMesh& mesh, TetP1Basis, const VolumeDensity& density) {
    return detail::expand_xyz(detail::assemble_scalar_mass<TetP1Basis>(mesh, density, element_mass));
}

} // namespace litepgo::fem
