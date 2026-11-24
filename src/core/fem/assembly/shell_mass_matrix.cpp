#include "litepgo/fem/assembly/shell_mass_matrix.hpp"
#include "litepgo/fem/assembly/detail/mass_assembly.hpp"
#include "litepgo/fem/basis/2d/triangle_p1_basis.hpp"

#include <Eigen/Geometry>
#include <string>

namespace litepgo::fem {
namespace {

struct TriangleMassPoint {
    Eigen::Vector3d barycentric;
    Eigen::Matrix3d weighted_products;
};

const auto& triangle_mass_points() {
    // Symmetric six-point Dunavant rule, exact through degree four.
    // Weights sum to one on the triangle and are multiplied by its rest area below.
    static const auto points = [] {
        std::array<TriangleMassPoint, 6> result;
        int q = 0;
        auto orbit = [&](double repeated, double weight) {
            for (int i = 0; i < 3; ++i) {
                Eigen::Vector3d N = Eigen::Vector3d::Constant(repeated);
                N[i] = 1.0 - 2.0 * repeated;
                result[q++] = {N, weight * (N * N.transpose())};
            }
        };
        orbit(0.4459484909159649, 0.2233815896780115);
        orbit(0.09157621350977074, 0.1099517436553219);
        return result;
    }();
    return points;
}

} // namespace

SpMat assemble_shell_mass_matrix(const mesh::TriangleMesh& mesh, double thickness, const VolumeDensity& density) {
    if (!std::isfinite(thickness) || thickness <= 0)
        throw std::invalid_argument("shell thickness must be finite and positive");
    const auto element_mass = [thickness](const Eigen::Matrix3d& X, const Eigen::Vector3d& origin,
                                          const VolumeDensity& rho, int face) {
        const double area = 0.5 * X.col(1).cross(X.col(2)).stableNorm();
        if (!std::isfinite(area) || area <= 0)
            throw std::invalid_argument("shell mass matrix requires positive finite rest area at face " +
                                        std::to_string(face));
        // Combine powers of two separately: rho * thickness can overflow even
        // when integrating over a small face gives representable coefficients.
        int area_exp, thickness_exp;
        const double measure = std::frexp(area, &area_exp) * std::frexp(thickness, &thickness_exp);
        Eigen::Matrix3d block = Eigen::Matrix3d::Zero();
        for (const auto& point : triangle_mass_points()) {
            const double value = detail::sample_density(rho, face, origin + X * point.barycentric);
            int density_exp;
            const double fraction = measure * std::frexp(value, &density_exp);
            const int exponent = area_exp + thickness_exp + density_exp;
            block +=
                point.weighted_products.unaryExpr([=](double entry) { return std::ldexp(entry * fraction, exponent); });
        }
        return block;
    };
    return detail::expand_xyz(detail::assemble_scalar_mass<TriangleP1Basis>(mesh, density, element_mass));
}

} // namespace litepgo::fem
