#include "litepgo/linalg/sparse_solver/sparse_solver.hpp"
#include "bindings.hpp"
#include "detail/sparse_matrix.hpp"

#include <nanobind/eigen/dense.h>
#include <stdexcept>
#include <tbb/parallel_for.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace litepgo::linalg::binding {
void bind_sparse_solver(nb::module_& m) {

    // Matrices arrive as scipy.sparse and are copied into C++ (see
    // SparseArgument). The GIL is released while factoring and solving.
    nb::class_<SparseSolver>(m, "SparseSolver")
        .def(
            "analyze", [](SparseSolver& solver, const SparseArgument& A) { return solver.analyze(A.matrix); }, "A"_a,
            nb::call_guard<nb::gil_scoped_release>(),
            "Symbolic analysis of A's sparsity pattern; returns False if it cannot be analyzed.")
        .def(
            "factorize", [](SparseSolver& solver, const SparseArgument& A) { return solver.factorize(A.matrix); },
            "A"_a, nb::call_guard<nb::gil_scoped_release>(),
            "Numeric factorization of A, which must have the analyzed pattern; returns False on numerical "
            "failure.")
        .def(
            "compute", [](SparseSolver& solver, const SparseArgument& A) { return solver.compute(A.matrix); }, "A"_a,
            nb::call_guard<nb::gil_scoped_release>(), "analyze(A), then factorize(A).")
        .def("solve", nb::overload_cast<const ConstVecRef&>(&SparseSolver::solve, nb::const_), "rhs"_a,
             nb::call_guard<nb::gil_scoped_release>(), "Solve with the last successful factorization.")
        .def("solve", nb::overload_cast<const ConstVecRef&, VecRef>(&SparseSolver::solve, nb::const_), "rhs"_a,
             "x"_a.noconvert(), nb::call_guard<nb::gil_scoped_release>(),
             "Solve into x, a contiguous writable float64 array.")
        .def(
            "solve_batch",
            [](const SparseSolver& solver, const Eigen::Ref<const Eigen::MatrixXd>& rhs) {
                return solver.solve_batch(rhs);
            },
            "rhs"_a, nb::call_guard<nb::gil_scoped_release>(),
            "Solve multiple right-hand sides (column-major zero-copy path) with the last successful factorization.")
        .def(
            "solve_batch",
            [](const SparseSolver& solver, const Eigen::MatrixXd& rhs) { return solver.solve_batch(rhs); },
            "rhs"_a, nb::call_guard<nb::gil_scoped_release>(),
            "Solve multiple right-hand sides with the last successful factorization.");

    m.def(
        "spmm",
        [](const SparseArgument& A, const Eigen::Ref<const Eigen::MatrixXd>& B) {
            if (A.matrix.cols() != B.rows()) {
                throw std::invalid_argument("spmm: incompatible matrix dimensions");
            }
            Eigen::MatrixXd C(A.matrix.rows(), B.cols());
            tbb::parallel_for(Eigen::Index{0}, B.cols(), [&](Eigen::Index col) {
                C.col(col).noalias() = A.matrix * B.col(col);
            });
            return C;
        },
        "A"_a, "B"_a, nb::call_guard<nb::gil_scoped_release>(),
        "Parallel sparse-matrix by dense-matrix product A @ B (column-major zero-copy path).")
        .def(
            "spmm",
            [](const SparseArgument& A, const Eigen::MatrixXd& B) {
                if (A.matrix.cols() != B.rows()) {
                    throw std::invalid_argument("spmm: incompatible matrix dimensions");
                }
                Eigen::MatrixXd C(A.matrix.rows(), B.cols());
                tbb::parallel_for(Eigen::Index{0}, B.cols(), [&](Eigen::Index col) {
                    C.col(col).noalias() = A.matrix * B.col(col);
                });
                return C;
            },
            "A"_a, "B"_a, nb::call_guard<nb::gil_scoped_release>(),
            "Parallel sparse-matrix by dense-matrix product A @ B returning a column-major array.");
}
} // namespace litepgo::linalg::binding
