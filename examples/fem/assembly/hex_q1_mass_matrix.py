"""Check mass and kinetic energy on a hexahedron with a varying cross-section."""

import numpy as np
from litepgo import energy, fem, mesh


def main():
    X = np.array([[0, 0, 0], [1, 0, 0], [1, 2, 0], [0, 1, 0],
                  [0, 0, 1], [1, 0, 2], [1, 2, 2], [0, 1, 1]], dtype=float)
    hex_mesh = mesh.HexMesh(X, np.arange(8, dtype=np.int32).reshape(1, 8))
    M = fem.assemble_volume_mass_matrix(hex_mesh, basis=fem.HexQ1Basis, density=lambda cell, X: 6.0)
    v = np.zeros(X.size)
    v[::3] = X[:, 0]
    kinetic = 0.5 * v @ (M @ v)
    np.testing.assert_allclose(kinetic, 3.1, rtol=0, atol=1e-13)
    print(f"Kinetic energy = {kinetic:g}")

    density_field = energy.AffineResponse(np.array([[0.0, 3.0, 0.0]]), np.array([6.0]))
    varying_mass = fem.assemble_volume_mass_matrix(
        hex_mesh, basis=fem.HexQ1Basis,
        density=lambda _cell, point: density_field.evaluate(point).value[0],
    )
    mass = varying_mass.sum() / 3
    varying_kinetic = 0.5 * v @ (varying_mass @ v)
    np.testing.assert_allclose((mass, varying_kinetic), (157 / 8, 359 / 80), rtol=0, atol=1e-13)
    print(f"Variable density mass = {mass:g}, kinetic energy = {varying_kinetic:g}")


if __name__ == "__main__":
    main()
