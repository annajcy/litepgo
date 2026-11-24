"""Measure total mass by rigid translation and kinetic energy from Hermite slopes."""

import numpy as np
from litepgo import energy, fem, mesh


def check_mass_and_energy(M, translation, velocity, expected_mass, expected_energy):
    t = translation.ravel()
    v = velocity.ravel()
    mass = t @ (M @ t)
    kinetic = 0.5 * v @ (M @ v)
    np.testing.assert_allclose([mass, kinetic], [expected_mass, expected_energy], rtol=0, atol=1e-12)
    print(f"Mass = {mass:g}, kinetic energy = {kinetic:g}")


def main():
    origin = np.array([1., 2., 0.])
    lengths = np.array([2., 3., 1.])
    corners = np.array([fem.HexQ1Basis.coefficient_info(i).point for i in range(8)])
    positions = origin + lengths * corners
    box = mesh.HexMesh(positions, np.arange(8, dtype=np.int32).reshape(1, 8))

    # DOFs are indexed by [vertex, Hermite slot, xyz component].
    # Slots are ordered as value, X, Y, Z, XY, XZ, YZ, XYZ.
    value_slot, derivative_x_slot = 0, 1
    x_component = 0
    translation = np.zeros((len(positions), 8, 3))
    translation[:, value_slot, x_component] = 1.

    # v_x = (x - 1)(3 - x) vanishes at each corner. Its derivative is 4 - 2x.
    velocity = np.zeros_like(translation)
    velocity[:, derivative_x_slot, x_component] = 4. - 2. * positions[:, x_component]

    def uniform_density(cell, X):
        return 6.

    uniform_mass = fem.assemble_volume_mass_matrix(box, basis=fem.HexHermiteBasis, density=uniform_density)
    check_mass_and_energy(uniform_mass, translation, velocity, expected_mass=36., expected_energy=9.6)

    # rho(X) = 6 + 3 X_y in physical rest coordinates.
    density_field = energy.AffineResponse(np.array([[0., 3., 0.]]), np.array([6.]))

    def affine_density(cell, X):
        return density_field.evaluate(X).value[0]

    affine_mass = fem.assemble_volume_mass_matrix(box, basis=fem.HexHermiteBasis, density=affine_density)
    check_mass_and_energy(affine_mass, translation, velocity, expected_mass=99., expected_energy=26.4)


if __name__ == "__main__":
    main()
