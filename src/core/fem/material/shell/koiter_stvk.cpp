#include "litepgo/fem/material/shell/koiter_stvk.hpp"

#include <Eigen/Cholesky>
#include <array>
#include <cmath>
#include <stdexcept>

namespace litepgo::fem {
namespace {

Eigen::Matrix<double, 6, 1> eval_delta_ab(const ShellMaterialInputs& inputs) {
    const Eigen::Matrix2d da = inputs.a - inputs.a_bar, db = inputs.b - inputs.b_bar;
    Eigen::Matrix<double, 6, 1> delta_ab;
    delta_ab << da(0, 0), da(0, 1), da(1, 1), db(0, 0), db(0, 1), db(1, 1);
    if (!delta_ab.allFinite())
        throw std::domain_error("KoiterStVK: non-finite form differences");
    return delta_ab;
}

Eigen::Matrix2d validated_inverse_metric(const ShellMaterialInputs& inputs) {
    for (const auto* form : {&inputs.a, &inputs.b, &inputs.a_bar, &inputs.b_bar})
        if (!form->allFinite() || !form->isApprox(form->transpose(), 1e-12))
            throw std::invalid_argument("KoiterStVK requires finite symmetric fundamental forms");
    if (!std::isfinite(inputs.thickness) || inputs.thickness <= 0 || inputs.theta.size() != 2 ||
        !inputs.theta.allFinite() || inputs.theta[1] <= 0 || inputs.theta.sum() <= 0)
        throw std::invalid_argument("KoiterStVK requires t > 0, mu > 0, and lambda_ps+mu > 0");
    const Eigen::LLT<Eigen::Matrix2d> current_metric(inputs.a);
    const Eigen::LLT<Eigen::Matrix2d> reference_metric(inputs.a_bar);
    if (current_metric.info() != Eigen::Success || reference_metric.info() != Eigen::Success)
        throw std::domain_error("KoiterStVK requires positive-definite current and reference metrics");
    const Eigen::Matrix2d inv_a_bar = reference_metric.solve(Eigen::Matrix2d::Identity());
    if (!inv_a_bar.allFinite())
        throw std::domain_error("KoiterStVK: non-finite inverse reference metric");

    return inv_a_bar;
}

Eigen::Matrix<double, 6, 6> eval_stiffness(const ShellMaterialInputs& inputs,
                                           Eigen::Matrix<double, 6, 2>* mixed = nullptr) {
    const Eigen::Matrix2d inv_a_bar = validated_inverse_metric(inputs);
    std::array<Eigen::Matrix2d, 3> E;
    E[0] << 1, 0, 0, 0;
    E[1] << 0, 1, 1, 0;
    E[2] << 0, 0, 0, 1;
    std::array<Eigen::Matrix2d, 3> G;
    for (std::size_t i = 0; i < E.size(); ++i)
        G[i] = inv_a_bar * E[i];
    Eigen::Matrix3d C, C_lambda, C_mu;
    const double lambda_ps = inputs.theta[0], mu = inputs.theta[1];
    for (int i = 0; i < 3; ++i)
        for (int j = i; j < 3; ++j) {
            const auto& A = G[static_cast<std::size_t>(i)];
            const auto& B = G[static_cast<std::size_t>(j)];
            C_lambda(i, j) = C_lambda(j, i) = A.trace() * B.trace();
            C_mu(i, j) = C_mu(j, i) = 2 * (A * B).trace();
            C(i, j) = C(j, i) = lambda_ps * A.trace() * B.trace() + 2 * mu * (A * B).trace();
        }
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    H.topLeftCorner<3, 3>() = (inputs.thickness / 4) * C;
    H.bottomRightCorner<3, 3>() = ((inputs.thickness / 12) * inputs.thickness * inputs.thickness) * C;
    if (!H.allFinite())
        throw std::domain_error("KoiterStVK: non-finite material stiffness");
    if (mixed) {
        const auto delta = eval_delta_ab(inputs);
        mixed->topRows<3>().col(0) = (inputs.thickness / 4) * (C_lambda * delta.head<3>());
        mixed->topRows<3>().col(1) = (inputs.thickness / 4) * (C_mu * delta.head<3>());
        const double bending = (inputs.thickness / 12) * inputs.thickness * inputs.thickness;
        mixed->bottomRows<3>().col(0) = bending * (C_lambda * delta.tail<3>());
        mixed->bottomRows<3>().col(1) = bending * (C_mu * delta.tail<3>());
        if (!mixed->allFinite())
            throw std::domain_error("KoiterStVK: non-finite material mixed derivative");
    }
    return H;
}

} // namespace

double KoiterStVK::eval_W(const ShellMaterialInputs& inputs) {
    const auto H = eval_stiffness(inputs);
    const auto delta_ab = eval_delta_ab(inputs);
    const double W = 0.5 * delta_ab.dot(H * delta_ab);
    if (!std::isfinite(W))
        throw std::domain_error("KoiterStVK: non-finite density");
    return W;
}

double KoiterStVK::eval_W_change(const ShellMaterialChangeInputs& inputs) {
    if (!inputs.strain_start.allFinite() || !inputs.delta_ab.allFinite())
        throw std::invalid_argument("KoiterStVK requires finite form increments");
    const auto H =
        eval_stiffness({inputs.a_start, inputs.b_start, inputs.a_bar, inputs.b_bar, inputs.thickness, inputs.theta});
    validated_inverse_metric({inputs.a_end, inputs.b_end, inputs.a_bar, inputs.b_bar, inputs.thickness, inputs.theta});
    const Eigen::Matrix<double, 6, 1> mid_strain = inputs.strain_start + 0.5 * inputs.delta_ab;
    const double dW = inputs.delta_ab.dot(H * mid_strain);
    if (!std::isfinite(dW))
        throw std::domain_error("KoiterStVK: non-finite density change");
    return dW;
}

Eigen::Matrix<double, 6, 1> KoiterStVK::eval_dW_dab(const ShellMaterialInputs& inputs) {
    const auto H = eval_stiffness(inputs);
    const Eigen::Matrix<double, 6, 1> gradient = H * eval_delta_ab(inputs);
    if (!gradient.allFinite())
        throw std::domain_error("KoiterStVK: non-finite material gradient");
    return gradient;
}

Eigen::Matrix<double, 6, 1> KoiterStVK::eval_dW_dabarbbar(const ShellMaterialInputs& inputs) {
    const Eigen::Matrix2d G = validated_inverse_metric(inputs);
    eval_delta_ab(inputs);
    const Eigen::Matrix2d S = 0.5 * (inputs.a - inputs.a_bar);
    const Eigen::Matrix2d H = inputs.b - inputs.b_bar;
    const double lambda = inputs.theta[0], mu = inputs.theta[1];
    const auto stress = [&](const Eigen::Matrix2d& V) -> Eigen::Matrix2d {
        return lambda * (G * V).trace() * G + 2.0 * mu * (G * V * G);
    };
    const Eigen::Matrix2d sigS = stress(S);
    const Eigen::Matrix2d sigH = stress(H);
    const double t = inputs.thickness;
    const double bending = (t / 12.0) * t * t;
    const Eigen::Matrix2d dW_da_bar = -0.5 * t * sigS - t * (sigS * S * G) - bending * (sigH * H * G);
    const Eigen::Matrix2d dW_db_bar = -bending * sigH;
    Eigen::Matrix<double, 6, 1> result;
    result << dW_da_bar(0, 0), 2.0 * dW_da_bar(0, 1), dW_da_bar(1, 1),
              dW_db_bar(0, 0), 2.0 * dW_db_bar(0, 1), dW_db_bar(1, 1);
    if (!result.allFinite())
        throw std::domain_error("KoiterStVK: non-finite natural-form gradient");
    return result;
}

Eigen::Matrix<double, 6, 6> KoiterStVK::eval_d2W_dab2(const ShellMaterialInputs& inputs) {
    const auto H = eval_stiffness(inputs);
    eval_delta_ab(inputs);
    return H;
}

Eigen::Matrix<double, 6, 2> KoiterStVK::eval_d2W_dab_dtheta(const ShellMaterialInputs& inputs) {
    Eigen::Matrix<double, 6, 2> result;
    eval_stiffness(inputs, &result);
    return result;
}

Eigen::Matrix<double, 6, 6> KoiterStVK::eval_d2W_dab_dabarbbar(const ShellMaterialInputs& inputs) {
    const Eigen::Matrix2d G = validated_inverse_metric(inputs);
    eval_delta_ab(inputs);
    const Eigen::Matrix2d S = (inputs.a - inputs.a_bar) / 2;
    const Eigen::Matrix2d H = inputs.b - inputs.b_bar;
    const double lambda = inputs.theta[0], mu = inputs.theta[1];
    const auto delta_stress = [&](const Eigen::Matrix2d& V, const Eigen::Matrix2d& dV,
                                  const Eigen::Matrix2d& dG) -> Eigen::Matrix2d {
        return lambda * ((dG * V + G * dV).trace() * G + (G * V).trace() * dG) +
               2 * mu * (dG * V * G + G * dV * G + G * V * dG);
    };
    Eigen::Matrix<double, 6, 6> result;
    for (int j = 0; j < 6; ++j) {
        Eigen::Matrix2d direction = Eigen::Matrix2d::Zero();
        if (j % 3 == 0)
            direction(0, 0) = 1;
        else if (j % 3 == 1)
            direction(0, 1) = direction(1, 0) = 1;
        else
            direction(1, 1) = 1;
        const Eigen::Matrix2d dA = j < 3 ? direction : Eigen::Matrix2d::Zero().eval();
        const Eigen::Matrix2d dK = j >= 3 ? direction : Eigen::Matrix2d::Zero().eval();
        const Eigen::Matrix2d dG = -G * dA * G;
        const Eigen::Matrix2d da = (inputs.thickness / 2) * delta_stress(S, -dA / 2, dG);
        const double bending = (inputs.thickness / 12) * inputs.thickness * inputs.thickness;
        const Eigen::Matrix2d db = bending * delta_stress(H, -dK, dG);
        // Off-diagonal entries are independent symmetric-form coordinates.
        result.col(j) << da(0, 0), 2 * da(0, 1), da(1, 1), db(0, 0), 2 * db(0, 1), db(1, 1);
    }
    if (!result.allFinite())
        throw std::domain_error("KoiterStVK: non-finite natural-form mixed derivative");
    return result;
}

} // namespace litepgo::fem
