#include "bindings.hpp"
#include "litepgo/fem/assembly/shell_mass_matrix.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/stl/function.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::fem::binding {
void bind_mass_matrices(nb::module_& m) {
    m.def("_shell_mass_matrix", &assemble_shell_mass_matrix, "mesh"_a, "thickness"_a, "density"_a);
    m.def(
        "_tet_p1_mass_matrix",
        [](const mesh::TetMesh& mesh, const VolumeDensity& density) {
            return assemble_volume_mass_matrix(mesh, TetP1Basis{}, density);
        },
        "mesh"_a, "density"_a);
    m.def(
        "_hex_q1_mass_matrix",
        [](const mesh::HexMesh& mesh, const VolumeDensity& density) {
            return assemble_volume_mass_matrix(mesh, HexQ1Basis{}, density);
        },
        "mesh"_a, "density"_a);
    m.def(
        "_hex_hermite_mass_matrix",
        [](const mesh::HexMesh& mesh, const VolumeDensity& density) {
            return assemble_volume_mass_matrix(mesh, HexHermiteBasis{}, density);
        },
        "mesh"_a, "density"_a);
}
} // namespace litepgo::fem::binding
