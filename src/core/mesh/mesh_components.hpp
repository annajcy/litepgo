#pragma once

#include "litepgo/common/disjoint_set.hpp"
#include "litepgo/mesh/mesh_data.hpp"
#include <span>

namespace litepgo::mesh {

template <int K> struct MergedMesh {
    MeshData<K> mesh;
    std::vector<int> vertex_offsets, cell_offsets;
};

// Disjoint union in input order. Equal coordinates keep distinct vertex IDs.
template <int K> MergedMesh<K> merge_meshes(std::span<const MeshData<K>> inputs) {
    if (inputs.empty())
        throw std::invalid_argument("merge_meshes requires at least one mesh");
    std::vector<int> vertex_offsets{0}, cell_offsets{0};
    for (const auto& input : inputs) {
        input.validate();
        const auto& t = input.topology;
        if (t.num_vertices() > std::numeric_limits<int>::max() - vertex_offsets.back() ||
            t.num_cells() > std::numeric_limits<int>::max() - cell_offsets.back())
            throw std::overflow_error("merged mesh exceeds the topology index range");
        vertex_offsets.push_back(vertex_offsets.back() + t.num_vertices());
        cell_offsets.push_back(cell_offsets.back() + t.num_cells());
    }

    Vec positions(Eigen::Index(3) * vertex_offsets.back());
    std::vector<typename MeshTopology<K>::Cell> cells;
    cells.reserve(cell_offsets.back());
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const auto& input = inputs[i];
        positions.segment(Eigen::Index(3) * vertex_offsets[i], input.positions.size()) = input.positions;
        for (int c = 0; c < input.topology.num_cells(); ++c) {
            auto cell = input.topology.cell_vertices(c);
            for (int& v : cell)
                v += vertex_offsets[i];
            cells.push_back(cell);
        }
    }
    return {{std::move(positions), MeshTopology<K>(vertex_offsets.back(), std::move(cells))},
            std::move(vertex_offsets),
            std::move(cell_offsets)};
}

template <int K> struct MeshComponent {
    MeshData<K> mesh;
    std::vector<int> vertex_ids, cell_ids; // Local to input mesh.
};

template <int K> std::vector<MeshComponent<K>> split_connected_components(const MeshData<K>& input) {
    input.validate();
    const auto& t = input.topology;
    common::DisjointSet sets(t.num_vertices());
    for (int c = 0; c < t.num_cells(); ++c) {
        const auto& cell = t.cell_vertices(c);
        for (int i = 1; i < K; ++i)
            sets.unite(cell[0], cell[i]);
    }

    struct Part {
        std::vector<int> vertex_ids, cell_ids;
    };
    std::vector<Part> parts;
    std::vector<int> root_to_part(t.num_vertices(), -1), local_vertex(t.num_vertices());
    // Visit original IDs in order, so ordering is independent of union-find roots.
    for (int v = 0; v < t.num_vertices(); ++v) {
        int& id = root_to_part[sets.find(v)];
        if (id < 0) {
            id = static_cast<int>(parts.size());
            parts.emplace_back();
        }
        auto& vertices = parts[id].vertex_ids;
        local_vertex[v] = static_cast<int>(vertices.size());
        vertices.push_back(v);
    }
    for (int c = 0; c < t.num_cells(); ++c)
        parts[root_to_part[sets.find(t.cell_vertices(c)[0])]].cell_ids.push_back(c);

    std::vector<MeshComponent<K>> result;
    result.reserve(parts.size());
    for (auto& part : parts) {
        const int n = static_cast<int>(part.vertex_ids.size());
        Vec positions(Eigen::Index(3) * n);
        for (int v = 0; v < n; ++v)
            positions.template segment<3>(Eigen::Index(3) * v) =
                input.positions.template segment<3>(Eigen::Index(3) * part.vertex_ids[v]);
        std::vector<typename MeshTopology<K>::Cell> cells;
        cells.reserve(part.cell_ids.size());
        for (int c : part.cell_ids) {
            auto cell = t.cell_vertices(c);
            for (int& v : cell)
                v = local_vertex[v];
            cells.push_back(cell);
        }
        result.push_back({{std::move(positions), MeshTopology<K>(n, std::move(cells))},
                          std::move(part.vertex_ids),
                          std::move(part.cell_ids)});
    }
    return result;
}

} // namespace litepgo::mesh
