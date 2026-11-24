#pragma once

#include "litepgo/fem/basis/3d/hex_hermite_basis.hpp"
#include "litepgo/fem/basis/3d/hex_q1_basis.hpp"
#include "litepgo/fem/basis/3d/tet_p1_basis.hpp"
#include "litepgo/mesh/mesh_data.hpp"

#include <functional>

namespace litepgo::fem {

// Returns finite, positive density per unit rest volume at an integration point.
// The arguments are the zero-based cell index and the physical rest position.
using VolumeDensity = std::function<double(int, const Eigen::Vector3d&)>;

// Consistent mass on all vertex-major xyz DOFs of positively oriented P1 tetrahedra.
SpMat assemble_volume_mass_matrix(const mesh::TetMesh& mesh, TetP1Basis, const VolumeDensity& density);

// Trilinear rest geometry in HexQ1Basis corner order.
SpMat assemble_volume_mass_matrix(const mesh::HexMesh& mesh, HexQ1Basis, const VolumeDensity& density);

// Axis-aligned affine rest boxes, 24 physical Hermite DOFs per vertex.
SpMat assemble_volume_mass_matrix(const mesh::HexMesh& mesh, HexHermiteBasis, const VolumeDensity& density);

} // namespace litepgo::fem
