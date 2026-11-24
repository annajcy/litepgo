"""Compute total mass and kinetic energy for a shell with affine rest density."""

import numpy as np
from litepgo import fem, mesh


def main():
    vertices = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    shell = mesh.TriangleMesh(vertices, np.array([[0, 1, 2]], dtype=np.int32))

    def density(face, X):
        return 6.0 * (1.0 + X[0])

    M = fem.assemble_shell_mass_matrix(shell, thickness=0.2, density=density)
    translation = np.tile([1., 0., 0.], len(vertices))
    mass = translation @ (M @ translation)

    velocity = np.zeros_like(vertices)
    velocity[:, 0] = vertices[:, 0]
    v = velocity.ravel()
    kinetic = 0.5 * v @ (M @ v)
    np.testing.assert_allclose([mass, kinetic], [0.8, 0.08], rtol=0, atol=1e-14)
    print(f"Total mass = {mass:g}, kinetic energy = {kinetic:g}")


if __name__ == "__main__":
    main()
