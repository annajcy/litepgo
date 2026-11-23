#include "litepgo/energy/scalar/quadratic_energy.hpp"
#include "litepgo/linalg/sparse_solver/auto_sparse_solver.hpp"
#include "litepgo/solver/lbfgs.hpp"
#include <iostream>
#include <stdexcept>

int main() {
    using namespace litepgo;
    const Eigen::Vector3d stiffness(1., 2., 4.);
    Eigen::Matrix<double, 3, 4> differences = Eigen::Matrix<double, 3, 4>::Zero();
    for (int i = 0; i < 3; ++i) {
        differences(i, i) = -1.;
        differences(i, i + 1) = 1.;
    }
    const Eigen::Matrix4d H = differences.transpose() * stiffness.asDiagonal() * differences;
    energy::QuadraticEnergy model(H.sparseView());
    const Eigen::Vector4d initial(0., 0., 0., .7);
    const dof::DofReduction fixed(4, {0, 3});
    linalg::AutoSparseSolver preconditioner;
    constexpr double tolerance = 1e-9;
    const auto result = solver::lbfgs_solve(model, fixed, initial, {}, tolerance, preconditioner);
    const Eigen::Vector3d force = stiffness.asDiagonal() * differences * result.x;
    if (result.status != solver::LBFGSStatus::Converged || result.x[0] != initial[0] || result.x[3] != initial[3] ||
        (force.array() - .4).abs().maxCoeff() > tolerance)
        throw std::runtime_error("spring relaxation failed");
    std::cout << "Converged, " << result.iterations << " updates, free residual " << result.gradient_norm
              << "\ndisplacements " << result.x.transpose() << '\n';
}
