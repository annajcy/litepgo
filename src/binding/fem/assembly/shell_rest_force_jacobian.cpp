#include "litepgo/fem/assembly/shell_rest_force_jacobian.hpp"
#include "bindings.hpp"
#include <array>
#include <nanobind/eigen/dense.h>
#include <nanobind/eigen/sparse.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::fem::binding {
void bind_fem_shell_rest_force_jacobian(nb::module_& m) {
    m.def("assemble_shell_rest_force_jacobian", &assemble_shell_rest_force_jacobian, "material"_a,
          "displacement_map"_a, "rest_positions"_a, "current_positions"_a, "opposite_rows"_a, "thickness"_a, "theta"_a,
          "batch_size"_a = 256, nb::call_guard<nb::gil_scoped_release>(),
          "Assemble sparse d(grad_u E_shell)/d(x_rest) at fixed current_positions in parallel.");
    m.def("assemble_shell_rest_energy_gradient", &assemble_shell_rest_energy_gradient, "material"_a,
          "displacement_map"_a, "rest_positions"_a, "current_positions"_a, "opposite_rows"_a, "thickness"_a, "theta"_a,
          "batch_size"_a = 256, nb::call_guard<nb::gil_scoped_release>(),
          "Assemble d(E_shell)/d(x_rest) at fixed current_positions in parallel.");
}
} // namespace litepgo::fem::binding
