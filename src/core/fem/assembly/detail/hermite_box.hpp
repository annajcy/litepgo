#pragma once

#include "litepgo/fem/basis/3d/hex_hermite_basis.hpp"
#include <array>
#include <stdexcept>

namespace litepgo::fem::detail {

// Physical derivative slots are shared between elements in the same rest axes.
struct HermiteBox {
    Eigen::Vector3d lengths;
    Eigen::Matrix<double, 8, 1> slots;

    explicit HermiteBox(const Eigen::Matrix<double, 3, 8>& nodes) {
        const Eigen::Vector3d origin = nodes.col(0);
        lengths = {nodes(0, 1) - origin.x(), nodes(1, 3) - origin.y(), nodes(2, 4) - origin.z()};
        if (!lengths.allFinite() || (lengths.array() <= 0).any())
            throw std::invalid_argument("Hermite DOF transform requires positive axis-aligned box dimensions");
        for (int v = 0; v < 8; ++v) {
            const Eigen::Vector3d normalized = (nodes.col(v) - origin).cwiseQuotient(lengths);
            if (!normalized.allFinite() || !(normalized - HexHermiteBasis::coefficient_info(8 * v).point).isZero(1e-12))
                throw std::invalid_argument("Hermite DOF transform requires axis-aligned boxes in Hex corner order");
        }
        const auto [hx, hy, hz] = std::array{lengths.x(), lengths.y(), lengths.z()};
        slots = {1, hx, hy, hz, hx * hy, hx * hz, hy * hz, hx * hy * hz};
        if (!slots.allFinite() || slots.minCoeff() <= 0)
            throw std::invalid_argument("Hermite DOF transform requires finite positive DOF scales");
    }
};
} // namespace litepgo::fem::detail
