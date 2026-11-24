#include "litepgo/mesh/mesh_data.hpp"
#include "bindings.hpp"
#include "detail/mesh_helpers.hpp"
#include "litepgo/mesh/mesh_components.hpp"
#include <nanobind/eigen/dense.h>

#include <limits>
#include <nanobind/stl/vector.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::mesh::binding {
namespace {

using Positions = Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>;

Eigen::VectorXi indices(const std::vector<int>& ids) {
    return Eigen::Map<const Eigen::VectorXi>(ids.data(), ids.size());
}

template <int K> void bind_mesh_data(nb::module_& m, const char* name) {
    using Mesh = MeshData<K>;
    using Merged = MergedMesh<K>;
    using Part = MeshComponent<K>;
    nb::class_<Merged>(m, ("Merged" + std::string(name)).c_str())
        .def_ro("mesh", &Merged::mesh)
        .def_prop_ro("vertex_offsets", [](const Merged& r) { return indices(r.vertex_offsets); })
        .def_prop_ro("cell_offsets", [](const Merged& r) { return indices(r.cell_offsets); });
    nb::class_<Part>(m, (std::string(name) + "Component").c_str())
        .def_ro("mesh", &Part::mesh)
        .def_prop_ro("vertex_ids", [](const Part& p) { return indices(p.vertex_ids); })
        .def_prop_ro("cell_ids", [](const Part& p) { return indices(p.cell_ids); });
    m.def("merge_meshes", [](const std::vector<Mesh>& inputs) { return merge_meshes<K>(inputs); }, "inputs"_a);
    m.def("split_connected_components", &split_connected_components<K>, "mesh"_a);
    nb::class_<Mesh>(m, name)
        .def(
            "__init__",
            [](Mesh* self, const Positions& positions, const Cells<K>& cells) {
                if (positions.rows() > std::numeric_limits<int>::max())
                    throw std::invalid_argument("Too many mesh vertices");
                Mesh mesh{positions.reshaped<Eigen::RowMajor>(),
                          make_topology<K>(static_cast<int>(positions.rows()), cells)};
                mesh.validate();
                new (self) Mesh(std::move(mesh));
            },
            "positions"_a, "cells"_a)
        .def(
            "__init__",
            [](Mesh* self, const Positions& positions, const MeshTopology<K>& topology) {
                Mesh mesh{positions.reshaped<Eigen::RowMajor>(), topology};
                mesh.validate();
                new (self) Mesh(std::move(mesh));
            },
            "positions"_a, "topology"_a)
        .def_prop_ro("positions",
                     [](const Mesh& mesh) -> Positions {
                         return Eigen::Map<const Positions>(mesh.positions.data(), mesh.topology.num_vertices(), 3);
                     })
        .def_prop_ro("cells", [](const Mesh& mesh) { return cells_of<K>(mesh.topology); })
        .def_prop_ro("topology", [](const Mesh& mesh) { return mesh.topology; }, "The connectivity (a copy).");
}
} // namespace

void bind_mesh_mesh_data(nb::module_& m) {
    bind_mesh_data<3>(m, "TriangleMesh");
    bind_mesh_data<4>(m, "TetMesh");
    bind_mesh_data<8>(m, "HexMesh");
}
} // namespace litepgo::mesh::binding
