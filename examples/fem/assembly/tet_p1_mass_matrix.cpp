#include "litepgo/energy/response/affine_response.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"

#include <cmath>
#include <iostream>

int main() {
    using namespace litepgo;
    Vec X(12);
    X << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1;
    mesh::TetMesh tet{X, mesh::TetTopology(4, {{0, 1, 2, 3}})};
    const SpMat M =
        fem::assemble_volume_mass_matrix(tet, fem::TetP1Basis{}, [](int, const Eigen::Vector3d&) { return 6.0; });

    // v(X) = (X_x, 0, 0). Only the second vertex moves.
    Vec v = Vec::Zero(12);
    v[3] = 1;
    const double kinetic = 0.5 * v.dot(M * v);
    std::cout << "Kinetic energy = " << kinetic << '\n';

    // The scalar spatial response represents rho(X) = 6 + 3 * X.y().
    SpMat density_gradient(1, 3);
    density_gradient.insert(0, 1) = 3.0;
    energy::AffineResponse density_field(density_gradient, Vec::Constant(1, 6.0));
    const SpMat varying_mass =
        fem::assemble_volume_mass_matrix(tet, fem::TetP1Basis{}, [&density_field](int, const Eigen::Vector3d& point) {
            return density_field.evaluate(point)->value()[0];
        });

    // The three identical coordinate blocks each sum to the physical mass.
    const double mass = varying_mass.sum() / 3.0;
    const double varying_kinetic = 0.5 * v.dot(varying_mass * v);
    std::cout << "Variable density mass = " << mass << ", kinetic energy = " << varying_kinetic << '\n';

    return std::abs(kinetic - 0.05) < 1e-14 && std::abs(mass - 9.0 / 8.0) < 1e-14 &&
                   std::abs(varying_kinetic - 13.0 / 240.0) < 1e-14
               ? 0
               : 1;
}
