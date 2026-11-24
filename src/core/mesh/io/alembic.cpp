#include "litepgo/mesh/io/alembic.hpp"
#include "litepgo/mesh/io/obj.hpp"

#include <Alembic/AbcCoreOgawa/All.h>
#include <Alembic/AbcGeom/All.h>

#include <cmath>
#include <fstream>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>

namespace litepgo::mesh {
namespace abc = Alembic::Abc;
namespace geom = Alembic::AbcGeom;
namespace fs = std::filesystem;

struct AlembicMeshWriter::Impl {
    fs::path path, temporary;
    std::ofstream stream;
    abc::OArchive archive;
    std::optional<geom::OPolyMesh> object;
    std::vector<abc::int32_t> counts, indices;
    std::vector<abc::V3f> vertices;
    double interval;
    size_t samples = 0;

    ~Impl() {
        object.reset();
        archive.reset();
        stream.exceptions(std::ios::goodbit);
        if (stream.is_open())
            stream.close();
        std::error_code ignored;
        if (!temporary.empty())
            fs::remove_all(temporary, ignored);
    }
};

AlembicMeshWriter::AlembicMeshWriter(const fs::path& path, const TriangleTopology& topology, double fps)
    : impl_(std::make_unique<Impl>()) {
    auto& w = *impl_;
    if (!(fps > 0) || !std::isfinite(fps) || 1 / fps >= abc::TimeSamplingType::AcyclicTimePerCycle())
        throw std::invalid_argument("Alembic export requires a finite positive fps");
    if (!topology.num_cells())
        throw std::invalid_argument("Alembic export requires faces");
    w.interval = 1 / fps;
    w.path = fs::absolute(path);
    auto temp = w.path.parent_path() / (".litepgo-abc-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(temp))
        throw std::runtime_error("Cannot reserve Alembic staging directory");
    w.temporary = temp;
    w.stream.open(temp / "archive.abc", std::ios::binary);
    if (!w.stream)
        throw std::runtime_error("Cannot open Alembic staging file");
    w.archive = abc::OArchive(Alembic::AbcCoreOgawa::WriteArchive()(&w.stream, {}));
    w.object =
        geom::OPolyMesh(w.archive.getTop(), "mesh", w.archive.addTimeSampling(abc::TimeSampling(w.interval, 0.)));
    w.vertices.resize(topology.num_vertices());
    w.counts.assign(topology.num_cells(), 3);
    for (int f = 0; f < topology.num_cells(); ++f) {
        const auto& face = topology.cell_vertices(f);
        w.indices.insert(w.indices.end(), {face[2], face[1], face[0]});
    }
}
AlembicMeshWriter::~AlembicMeshWriter() = default;

void AlembicMeshWriter::append(const ConstVecRef& positions) {
    if (!impl_)
        throw std::logic_error("Alembic writer is closed");
    auto& w = *impl_;
    if (positions.size() != static_cast<Eigen::Index>(3 * w.vertices.size()) || !positions.allFinite() ||
        positions.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max() ||
        !std::isfinite(static_cast<double>(w.samples) * w.interval))
        throw std::invalid_argument("Invalid Alembic sample");
    for (size_t i = 0; i < w.vertices.size(); ++i)
        w.vertices[i] = {float(positions[3 * i]), float(positions[3 * i + 1]), float(positions[3 * i + 2])};
    const abc::V3fArraySample xyz(w.vertices);
    try {
        if (w.samples == 0)
            w.object->getSchema().set({xyz, abc::Int32ArraySample(w.indices), abc::Int32ArraySample(w.counts)});
        else
            w.object->getSchema().set(geom::OPolyMeshSchema::Sample(xyz));
        ++w.samples;
    } catch (...) {
        abort();
        throw;
    }
}

void AlembicMeshWriter::abort() noexcept {
    impl_.reset();
}

void AlembicMeshWriter::close() {
    if (!impl_)
        throw std::logic_error("Alembic writer is closed");
    auto w = std::move(impl_);
    if (!w->samples)
        throw std::invalid_argument("Cannot publish an empty Alembic archive");
    w->object.reset();
    w->archive.reset();
    w->stream.close();
    if (!w->stream)
        throw std::runtime_error("Failed writing Alembic archive");
    const auto staging = w->temporary / "archive.abc";
    try {
        fs::rename(staging, w->path);
    } catch (...) {
        w->temporary.clear(); // Preserve the finalized archive at the source path in the filesystem error.
        throw;
    }
}

void write_abc_from_objs(const fs::path& path, const std::vector<fs::path>& frame_paths, double fps) {
    if (frame_paths.empty())
        throw std::invalid_argument("Alembic export requires at least one OBJ frame");
    const auto read_frame = [&](std::size_t i) {
        try {
            auto frame = read_obj(frame_paths[i]);
            if (frame.topology.num_cells() == 0)
                throw std::invalid_argument("OBJ has no faces");
            if (frame.positions.cwiseAbs().maxCoeff() > std::numeric_limits<float>::max())
                throw std::invalid_argument("OBJ coordinates exceed the Alembic float range");
            return frame;
        } catch (const std::exception& e) {
            throw std::runtime_error("Alembic frame " + std::to_string(i) + " (" + frame_paths[i].string() +
                                     "): " + e.what());
        }
    };
    const auto first = read_frame(0);
    const auto& topology = first.topology;
    AlembicMeshWriter writer(path, topology, fps);
    writer.append(first.positions);
    for (std::size_t i = 1; i < frame_paths.size(); ++i) {
        const auto frame = read_frame(i);
        bool matches = frame.topology.num_vertices() == topology.num_vertices() &&
                       frame.topology.num_cells() == topology.num_cells();
        for (int f = 0; matches && f < topology.num_cells(); ++f)
            matches = frame.topology.cell_vertices(f) == topology.cell_vertices(f);
        if (!matches)
            throw std::runtime_error("Alembic frame " + std::to_string(i) + " (" + frame_paths[i].string() +
                                     "): topology differs from the first frame");
        writer.append(frame.positions);
    }
    writer.close();
}
} // namespace litepgo::mesh
