#include "litepgo/fem/assembly/shell_mass_matrix.hpp"

#include <cmath>
#include <iostream>

int main() {
    using namespace litepgo;
    Vec X(9);
    X << 0, 0, 0, 1, 0, 0, 0, 1, 0;
    const mesh::TriangleMesh shell{X, mesh::TriangleTopology(3, {{0, 1, 2}})};
    const double thickness = 0.2;
    auto density = [](int, const Eigen::Vector3d& point) { return 6.0 * (1.0 + point.x()); };
    const SpMat M = fem::assemble_shell_mass_matrix(shell, thickness, density);

    // Unit translation along x measures total mass. The second field stretches the shell.
    Vec translation = Vec::Zero(9);
    translation[0] = translation[3] = translation[6] = 1.0;
    Vec velocity = Vec::Zero(9);
    velocity[3] = 1.0; // v(X) = (X_x, 0, 0)
    const double mass = translation.dot(M * translation);
    const double kinetic = 0.5 * velocity.dot(M * velocity);
    std::cout << "Total mass = " << mass << ", kinetic energy = " << kinetic << '\n';
    return std::abs(mass - 0.8) < 1e-14 && std::abs(kinetic - 0.08) < 1e-14 ? 0 : 1;
}
