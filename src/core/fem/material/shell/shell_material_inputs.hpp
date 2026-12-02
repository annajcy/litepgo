#pragma once

#include <Eigen/Core>

namespace litepgo::fem {

// Numerical shell inputs. Reference geometry, thickness, and parameters are held
// fixed when differentiating the current symmetric forms (a11,a12,a22,b11,b12,b22).
struct ShellMaterialInputs {
    Eigen::Matrix2d a;
    Eigen::Matrix2d b;
    Eigen::Matrix2d a_bar;
    Eigen::Matrix2d b_bar;
    double thickness;
    Eigen::VectorXd theta;
};

// Endpoint fundamental forms and cancellation-free secant increments for W(end) - W(start).
struct ShellMaterialChangeInputs {
    Eigen::Matrix2d a_start;
    Eigen::Matrix2d b_start;
    Eigen::Matrix2d a_end;
    Eigen::Matrix2d b_end;
    Eigen::Matrix<double, 6, 1> strain_start; // ab_start - ab_bar
    Eigen::Matrix<double, 6, 1> delta_ab;     // ab_end - ab_start
    Eigen::Matrix2d a_bar;
    Eigen::Matrix2d b_bar;
    double thickness;
    Eigen::VectorXd theta;
};

} // namespace litepgo::fem
