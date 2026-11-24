#include "litepgo/fem/assembly/detail/hermite_box.hpp"
#include "litepgo/fem/assembly/detail/mass_assembly.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"
#include "litepgo/fem/quadrature/3d/gauss_legendre_3d.hpp"

namespace litepgo::fem {
namespace {

using HexRule = GaussLegendre3D<4>;
using HermiteValues = Eigen::Matrix<double, 64, 1>;
using HermiteBlock = Eigen::Matrix<double, 64, 64>;

const auto& hermite_mass_values() {
    static const auto values = [] {
        std::array<HermiteValues, HexRule::num_points> result;
        for (int q = 0; q < HexRule::num_points; ++q)
            result[q] = HexHermiteBasis::eval_N(HexRule::points().row(q).transpose());
        return result;
    }();
    return values;
}

HermiteBlock element_mass(const Eigen::Matrix<double, 3, 8>& X, const Eigen::Vector3d& origin,
                          const VolumeDensity& density, int cell) {
    const detail::HermiteBox box(X);
    const HermiteValues scales = box.slots.replicate<8, 1>();
    const double volume = box.slots[7];
    HermiteBlock block = HermiteBlock::Zero();
    for (int q = 0; q < HexRule::num_points; ++q) {
        const Eigen::Vector3d xi = HexRule::points().row(q).transpose();
        const double rho = detail::sample_density(density, cell, origin + box.lengths.cwiseProduct(xi));
        const HermiteValues physical = hermite_mass_values()[q].cwiseProduct(scales);
        block.selfadjointView<Eigen::Lower>().rankUpdate(physical, (HexRule::weights()[q] * rho) * volume);
    }
    return block.selfadjointView<Eigen::Lower>();
}

} // namespace

SpMat assemble_volume_mass_matrix(const mesh::HexMesh& mesh, HexHermiteBasis, const VolumeDensity& density) {
    return detail::expand_xyz(detail::assemble_scalar_mass<HexHermiteBasis>(mesh, density, element_mass));
}

} // namespace litepgo::fem
