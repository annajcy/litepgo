"""Check tetrahedron mass and kinetic energy for uniform and affine density."""

import numpy as np
from litepgo import energy, fem, mesh


def main():
    X = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    tet = mesh.TetMesh(X, np.array([[0, 1, 2, 3]], dtype=np.int32))
    M = fem.assemble_volume_mass_matrix(tet, basis=fem.TetP1Basis, density=lambda cell, X: 6.0)

    v = np.zeros(X.size)
    v[::3] = X[:, 0]
    kinetic = 0.5 * v @ (M @ v)
    np.testing.assert_allclose(kinetic, 0.05, rtol=0, atol=1e-14)
    print(f"Kinetic energy = {kinetic:g}")

    density_field = energy.AffineResponse(np.array([[0.0, 3.0, 0.0]]), np.array([6.0]))
    varying_mass = fem.assemble_volume_mass_matrix(
        tet, basis=fem.TetP1Basis,
        density=lambda _cell, point: density_field.evaluate(point).value[0],
    )
    mass = varying_mass.sum() / 3
    varying_kinetic = 0.5 * v @ (varying_mass @ v)
    np.testing.assert_allclose((mass, varying_kinetic), (9 / 8, 13 / 240), rtol=0, atol=1e-14)
    print(f"Variable density mass = {mass:g}, kinetic energy = {varying_kinetic:g}")


if __name__ == "__main__":
    main()
