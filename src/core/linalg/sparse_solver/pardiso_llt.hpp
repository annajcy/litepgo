#pragma once

#include "litepgo/linalg/sparse_solver/sparse_solver.hpp"

#include <memory>

namespace litepgo::linalg {

// Intel oneMKL PARDISO's sparse Cholesky. For symmetric positive definite
// matrices; an indefinite matrix fails to factorize. It reads the lower triangle.
// PARDISO runs on TBB: the caller's task_arena and tbb::global_control bound it.
class PardisoLLT final : public SparseSolver {
  public:
    PardisoLLT();
    ~PardisoLLT() override;

  private:
    bool analyze_pattern(const SpMat& A) override;
    bool factor_values(const SpMat& A) override;
    void solve_factored(const ConstVecRef& rhs, VecRef x) const override;
    void solve_factored_matrix(const Eigen::Ref<const Eigen::MatrixXd>& rhs,
                               Eigen::Ref<Eigen::MatrixXd> x) const override;

    // Keeps <Eigen/PardisoSupport>, and with it the MKL headers, out of every
    // file that includes this one.
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace litepgo::linalg
