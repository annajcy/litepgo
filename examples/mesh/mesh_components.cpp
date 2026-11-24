#include "litepgo/mesh/mesh_components.hpp"

#include <array>
#include <iostream>

int main() {
    using namespace litepgo;
    Vec points(12);
    points << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    const mesh::TetMesh tet{points, mesh::TetTopology(4, {{0, 1, 2, 3}})};
    // Coincident bodies still have independent vertex IDs and displacement DOFs.
    const std::array bodies{tet, tet};
    const auto merged = mesh::merge_meshes<4>(bodies);
    const auto parts = mesh::split_connected_components(merged.mesh);
    std::cout << "Bodies = " << parts.size() << ", upper vertex offset = " << merged.vertex_offsets[1] << '\n';
    return parts.size() == 2 && parts[1].cell_ids == std::vector<int>{1} ? 0 : 1;
}
