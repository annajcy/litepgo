#pragma once

#include "litepgo/fem/assembly/volume_density.hpp"
#include "litepgo/mesh/mesh_data.hpp"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace litepgo::fem::detail {

inline double sample_density(const VolumeDensity& density, int cell, const Eigen::Vector3d& position) {
    if (!position.allFinite())
        throw std::overflow_error("mass integration point outside representable range");
    const double value = density(cell, position);
    if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("mass density must be finite and positive");
    return value;
}

template <class Basis, int K, class ElementMass>
SpMat assemble_scalar_mass(const mesh::MeshData<K>& mesh, const VolumeDensity& density, ElementMass element_mass) {
    mesh.validate();
    const int num_cells = mesh.topology.num_cells();
    const int num_vertices = mesh.topology.num_vertices();
    constexpr int n = Basis::num_basis_functions;
    constexpr int slots = n / K;
    constexpr int entries_per_cell = n * n;
    if (num_vertices > std::numeric_limits<int>::max() / (3 * slots) ||
        num_cells > std::numeric_limits<int>::max() / entries_per_cell)
        throw std::invalid_argument("mass matrix exceeds sparse index range");
    if (!density)
        throw std::invalid_argument("mass density callback must be callable");

    std::vector<Triplet> entries;
    entries.reserve(static_cast<std::size_t>(num_cells) * entries_per_cell);
    for (int cell = 0; cell < num_cells; ++cell) {
        const auto& vertices = mesh.topology.cell_vertices(cell);
        // Translate to the first corner before differentiating the rest geometry.
        Eigen::Matrix<double, 3, K> X;
        const Eigen::Vector3d origin = mesh.positions.template segment<3>(3 * vertices[0]);
        for (int i = 0; i < K; ++i)
            X.col(i) = mesh.positions.template segment<3>(3 * vertices[i]) - origin;
        const auto block = element_mass(X, origin, density, cell);
        if (!block.allFinite() || block.diagonal().minCoeff() <= 0)
            throw std::overflow_error("element mass coefficient outside representable range");
        if constexpr (slots == 1) {
            if (block.minCoeff() <= 0)
                throw std::overflow_error("nodal mass coefficient outside representable range");
        }
        std::array<int, n> indices;
        for (int a = 0; a < n; ++a)
            indices[a] = slots * vertices[a / slots] + a % slots;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                entries.emplace_back(indices[i], indices[j], block(i, j));
    }
    SpMat matrix(slots * num_vertices, slots * num_vertices);
    matrix.setFromTriplets(entries.begin(), entries.end());
    if (!matrix.coeffs().allFinite())
        throw std::overflow_error("assembled mass matrix exceeds representable range");
    return matrix;
}

// Expand the assembled scalar CSC matrix as M ⊗ I₃. Its rows are already
// sorted, so each output column can be filled directly without triplets.
inline SpMat expand_xyz(const SpMat& scalar) {
    if (scalar.nonZeros() > std::numeric_limits<int>::max() / 3)
        throw std::overflow_error("xyz mass matrix exceeds sparse index range");
    SpMat matrix(3 * scalar.rows(), 3 * scalar.cols());
    matrix.reserve(3 * scalar.nonZeros());
    for (int col = 0; col < scalar.outerSize(); ++col) {
        for (int axis = 0; axis < 3; ++axis) {
            const int output_col = 3 * col + axis;
            matrix.startVec(output_col);
            for (SpMat::InnerIterator entry(scalar, col); entry; ++entry)
                matrix.insertBack(3 * entry.row() + axis, output_col) = entry.value();
        }
    }
    matrix.finalize();
    return matrix;
}

} // namespace litepgo::fem::detail
