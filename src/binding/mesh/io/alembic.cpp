#include "litepgo/mesh/io/alembic.hpp"
#include "bindings.hpp"

#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/vector.h>

#include <nanobind/eigen/dense.h>
#include <stdexcept>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::mesh::binding {
void bind_alembic(nb::module_& m) {
#ifdef LITEPGO_HAS_ALEMBIC
    m.attr("has_alembic") = true;
    nb::class_<AlembicMeshWriter>(m, "AlembicMeshWriter")
        .def(nb::init<const std::filesystem::path&, const TriangleTopology&, double>(), "path"_a, "topology"_a, "fps"_a)
        .def(
            "append",
            [](AlembicMeshWriter& w, const Eigen::Matrix<double, Eigen::Dynamic, 3, Eigen::RowMajor>& x) {
                w.append(Eigen::Map<const Vec>(x.data(), x.size()));
            },
            "positions"_a)
        .def("close", &AlembicMeshWriter::close)
        .def("abort", &AlembicMeshWriter::abort)
        .def(
            "__enter__", [](AlembicMeshWriter& w) -> AlembicMeshWriter& { return w; }, nb::rv_policy::reference)
        .def(
            "__exit__",
            [](AlembicMeshWriter& w, nb::handle type, nb::handle, nb::handle) {
                if (type.is_none())
                    w.close();
                else
                    w.abort();
            },
            "exc_type"_a.none(), "exc_value"_a.none(), "traceback"_a.none());
    m.def("write_abc_from_objs", &write_abc_from_objs, "path"_a, "frame_paths"_a, "fps"_a,
          nb::call_guard<nb::gil_scoped_release>());
#else
    m.attr("has_alembic") = false;
    m.def(
        "write_abc_from_objs",
        [](const std::filesystem::path&, const std::vector<std::filesystem::path>&, double) {
            throw std::runtime_error("Alembic export requires LITEPGO_WITH_ALEMBIC=ON");
        },
        "path"_a, "frame_paths"_a, "fps"_a);
#endif
}
} // namespace litepgo::mesh::binding
