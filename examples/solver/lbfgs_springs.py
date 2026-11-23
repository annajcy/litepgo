"""Relax three springs in series with both ends held at prescribed positions."""
import numpy as np
from scipy.sparse import csc_matrix
from litepgo import dof, energy, solver


def main():
    stiffness = np.array([1., 2., 4.])
    differences = np.diff(np.eye(4), axis=0)
    hessian = differences.T @ np.diag(stiffness) @ differences
    model = energy.QuadraticEnergy(csc_matrix(hessian))
    initial = np.array([0., 0., 0., .7])
    fixed = dof.DofReduction(4, [0, 3])
    tolerance = 1e-9
    result = solver.lbfgs_solve(model, fixed, initial, options=solver.LBFGSOptions(),
                                tolerance=tolerance)
    print(f"{result.status.name}, {result.iterations} updates, free residual {result.gradient_norm:.3g}")
    if result.status != solver.LBFGSStatus.Converged:
        raise RuntimeError("spring relaxation failed")
    np.testing.assert_array_equal(result.x[[0, 3]], initial[[0, 3]])
    # At equilibrium each spring carries the same force of 0.4.
    np.testing.assert_allclose(stiffness * np.diff(result.x), .4, atol=tolerance, rtol=0.)
    print("displacements", result.x)


if __name__ == "__main__":
    main()
