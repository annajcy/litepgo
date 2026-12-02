#pragma once
#include <Eigen/Core>

namespace litepgo::fem {
// Pointwise constitutive inputs; parameter count is validated by each material.
struct VolumetricMaterialInputs {
    Eigen::Matrix3d F;     // Total deformation gradient d(x_position)/dX; x_position = X + u(X).
    Eigen::Matrix3d Fp;    // Plastic part of F = Fe * Fp; Fe is the elastic deformation gradient.
    Eigen::VectorXd theta; // Model-specific parameters; NeoHookean uses [lambda, mu].
};

// grad_u_start and delta_F are computed before adding the identity or rounding endpoints.
struct VolumetricMaterialChangeInputs {
    Eigen::Matrix3d F_start, F_end, grad_u_start, delta_F, Fp;
    Eigen::VectorXd theta;
};
} // namespace litepgo::fem
