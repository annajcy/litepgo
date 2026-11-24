#include "litepgo/energy/response/affine_response.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"

#include <cmath>
#include <iostream>

using namespace litepgo;

namespace {

mesh::HexMesh make_box() {
    const Eigen::Vector3d origin(1, 2, 0);
    const Eigen::Vector3d lengths(2, 3, 1);
    Vec positions(8 * 3);
    for (int vertex = 0; vertex < 8; ++vertex) {
        const auto corner = fem::HexQ1Basis::coefficient_info(vertex).point;
        positions.segment<3>(3 * vertex) = origin + lengths.cwiseProduct(corner);
    }
    return {positions, mesh::HexTopology(8, {{0, 1, 2, 3, 4, 5, 6, 7}})};
}

bool check_mass_and_energy(const SpMat& M, const Vec& translation, const Vec& velocity, double expected_mass,
                           double expected_energy) {
    const double mass = translation.dot(M * translation);
    const double kinetic = 0.5 * velocity.dot(M * velocity);
    std::cout << "Mass = " << mass << ", kinetic energy = " << kinetic << '\n';
    return std::abs(mass - expected_mass) < 1e-12 && std::abs(kinetic - expected_energy) < 1e-12;
}

} // namespace

int main() {
    const mesh::HexMesh box = make_box();
    constexpr int slots_per_vertex = 8; // value, X, Y, Z, XY, XZ, YZ, XYZ
    constexpr int value_slot = 0, derivative_x_slot = 1;
    const int num_vertices = box.topology.num_vertices();
    Vec translation = Vec::Zero(num_vertices * slots_per_vertex * 3);
    Vec velocity = Vec::Zero(translation.size());

    for (int vertex = 0; vertex < num_vertices; ++vertex) {
        const double x = box.positions[3 * vertex];
        const int first_slot = vertex * slots_per_vertex;
        // Unit translation in x measures total mass through t^T M t.
        translation[3 * (first_slot + value_slot)] = 1.;
        // v_x = (x - 1)(3 - x) vanishes at each corner. Its derivative is 4 - 2x.
        velocity[3 * (first_slot + derivative_x_slot)] = 4. - 2. * x;
    }

    const auto uniform_density = [](int, const Eigen::Vector3d&) { return 6.; };
    const SpMat uniform_mass = fem::assemble_volume_mass_matrix(box, fem::HexHermiteBasis{}, uniform_density);
    const bool uniform_ok = check_mass_and_energy(uniform_mass, translation, velocity, 36., 9.6);

    // rho(X) = 6 + 3 X_y in physical rest coordinates.
    SpMat gradient(1, 3);
    gradient.insert(0, 1) = 3.;
    energy::AffineResponse density_field(gradient, Vec::Constant(1, 6.));
    const auto affine_density = [&](int, const Eigen::Vector3d& X) { return density_field.evaluate(X)->value()[0]; };
    const SpMat affine_mass = fem::assemble_volume_mass_matrix(box, fem::HexHermiteBasis{}, affine_density);
    const bool affine_ok = check_mass_and_energy(affine_mass, translation, velocity, 99., 26.4);
    return uniform_ok && affine_ok ? 0 : 1;
}
