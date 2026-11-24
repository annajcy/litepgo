#pragma once

#include "litepgo/mesh/mesh_data.hpp"
#include <filesystem>
#include <memory>
#include <vector>

namespace litepgo::mesh {
class AlembicMeshWriter {
  public:
    AlembicMeshWriter(const std::filesystem::path& path, const TriangleTopology& topology, double fps);
    ~AlembicMeshWriter();
    void append(const ConstVecRef& positions);
    void close();
    void abort() noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void write_abc_from_objs(const std::filesystem::path& path, const std::vector<std::filesystem::path>& frame_paths,
                         double fps);
} // namespace litepgo::mesh
