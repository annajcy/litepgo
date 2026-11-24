#pragma once

#include "litepgo/fem/assembly/volume_density.hpp"
#include "litepgo/mesh/mesh_data.hpp"

namespace litepgo::fem {

// Consistent translational inertia of P1 triangles with uniform rest thickness.
// density(face, X) is mass per unit rest volume. The matrix uses vertex-major xyz.
SpMat assemble_shell_mass_matrix(const mesh::TriangleMesh& mesh, double thickness, const VolumeDensity& density);

} // namespace litepgo::fem
