#include "litepgo/energy/response/affine_response.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"

#include <cmath>
#include <iostream>

int main() {
    using namespace litepgo;
    // The square section at x has side length 1 + x.
    Vec X(24);
    X << 0, 0, 0, 1, 0, 0, 1, 2, 0, 0, 1, 0, 0, 0, 1, 1, 0, 2, 1, 2, 2, 0, 1, 1;
    mesh::HexMesh hex{X, mesh::HexTopology(8, {{0, 1, 2, 3, 4, 5, 6, 7}})};
    const SpMat M =
        fem::assemble_volume_mass_matrix(hex, fem::HexQ1Basis{}, [](int, const Eigen::Vector3d&) { return 6.0; });

    Vec v = Vec::Zero(24);
    for (int i = 0; i < 8; ++i)
        v[3 * i] = X[3 * i];
    const double kinetic = 0.5 * v.dot(M * v);
    std::cout << "Kinetic energy = " << kinetic << '\n';

    // Physical Y = (1 + r) * s on this cell.
    SpMat density_gradient(1, 3);
    density_gradient.insert(0, 1) = 3.0;
    energy::AffineResponse density_field(density_gradient, Vec::Constant(1, 6.0));
    const SpMat varying_mass =
        fem::assemble_volume_mass_matrix(hex, fem::HexQ1Basis{}, [&density_field](int, const Eigen::Vector3d& point) {
            return density_field.evaluate(point)->value()[0];
        });

    const double mass = varying_mass.sum() / 3.0;
    const double varying_kinetic = 0.5 * v.dot(varying_mass * v);
    std::cout << "Variable density mass = " << mass << ", kinetic energy = " << varying_kinetic << '\n';

    return std::abs(kinetic - 3.1) < 1e-13 && std::abs(mass - 157.0 / 8.0) < 1e-13 &&
                   std::abs(varying_kinetic - 359.0 / 80.0) < 1e-13
               ? 0
               : 1;
}
