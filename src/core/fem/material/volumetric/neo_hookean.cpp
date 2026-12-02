#include "litepgo/fem/material/volumetric/neo_hookean.hpp"
#include "litepgo/fem/kinematics/positive_det_feasible_step.hpp"
#include "litepgo/fem/material/volumetric/multiplicative_kinematics.hpp"

#include <Eigen/Cholesky>
#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace litepgo::fem {
namespace {

double eval_log_det_Fe(const Eigen::Matrix3d& Fe, const Eigen::VectorXd& theta) {
    if (theta.size() != 2 || !theta.allFinite() || theta[0] < 0.0 || theta[1] <= 0.0) {
        throw std::invalid_argument("NeoHookean requires finite lambda >= 0 and mu > 0");
    }
    const double det_Fe = Fe.determinant();
    if (!std::isfinite(det_Fe) || det_Fe <= 0.0) {
        throw std::domain_error("NeoHookean requires finite det(Fe) > 0");
    }
    return std::log(det_Fe);
}

// Quadratic terms of det(I + A) - 1 (sum of 2x2 principal minors).
double quadratic_det_terms(const Eigen::Matrix3d& A) {
    return A.topLeftCorner<2, 2>().determinant() + A.bottomRightCorner<2, 2>().determinant() +
           (A(0, 0) * A(2, 2) - A(0, 2) * A(2, 0));
}

// Quadratic and cubic terms of det(I + A) - 1.
double higher_det_terms(const Eigen::Matrix3d& A) {
    return quadratic_det_terms(A) + A.determinant();
}

// Multiply factors in frexp/ldexp space so representable products neither underflow nor overflow.
double scaled_product(double a, double b, double c, int shift = 0) {
    if (a == 0.0 || b == 0.0 || c == 0.0)
        return 0.0;
    int ea = 0, eb = 0, ec = 0;
    const double ma = std::frexp(a, &ea), mb = std::frexp(b, &eb), mc = std::frexp(c, &ec);
    return std::ldexp(ma * mb * mc, ea + eb + ec + shift);
}

double scaled_product(double a, double b, int shift) {
    return scaled_product(a, b, 1.0, shift);
}

// det(I + A) - 1 can lose accuracy for large, nearly cancelling matrix terms.
double log_det_increment(const Eigen::Matrix3d& A, double delta_J, double endpoint_log) {
    if (std::abs(delta_J) <= 0.5) {
        const double candidate = std::log1p(delta_J);
        if (A.cwiseAbs().maxCoeff() <= 0.5 ||
            std::abs(candidate - endpoint_log) <= 32 * std::numeric_limits<double>::epsilon())
            return candidate;
    }
    return endpoint_log;
}

// The series retains the quadratic work when log1p(x) rounds to x.
double x_minus_log1p(double x) {
    if (std::abs(x) > 0.125)
        return x - std::log1p(x);
    double power = x * x, sum = 0.;
    for (int k = 2;; ++k) {
        const double next = sum + power / k;
        if (next == sum)
            return sum;
        sum = next;
        power *= -x;
    }
}

Eigen::Matrix3d eval_inv_Fe_T(const Eigen::Matrix3d& Fe) {
    const Eigen::Matrix3d inv_Fe_T = Fe.inverse().transpose();
    if (!inv_Fe_T.allFinite()) {
        throw std::domain_error("NeoHookean: non-finite elastic inverse");
    }
    return inv_Fe_T;
}

double eval_psi(const Eigen::Matrix3d& Fe, const Eigen::VectorXd& theta, double log_det_Fe) {
    const double lambda = theta[0], mu = theta[1];
    return 0.5 * mu * (Fe.squaredNorm() - 3.0) - mu * log_det_Fe + 0.5 * lambda * log_det_Fe * log_det_Fe;
}

Eigen::Matrix3d eval_dpsi_dFe(const Eigen::Matrix3d& Fe, const Eigen::VectorXd& theta, double log_det_Fe,
                              const Eigen::Matrix3d& inv_Fe_T) {
    return theta[1] * Fe + (theta[0] * log_det_Fe - theta[1]) * inv_Fe_T;
}

Eigen::Matrix<double, 9, 9> eval_d2psi_dFe2(const Eigen::VectorXd& theta, double log_det_Fe,
                                            const Eigen::Matrix3d& inv_Fe_T) {
    const double lambda = theta[0], mu = theta[1];
    const double pressure = lambda * log_det_Fe - mu;
    Eigen::Matrix<double, 9, 9> d2psi_dFe2;
    for (int j = 0; j < 3; ++j) {
        for (int i = 0; i < 3; ++i) {
            for (int l = 0; l < 3; ++l) {
                for (int m = 0; m < 3; ++m) {
                    d2psi_dFe2(i + 3 * j, m + 3 * l) = mu * (i == m && j == l) +
                                                       lambda * inv_Fe_T(i, j) * inv_Fe_T(m, l) -
                                                       pressure * inv_Fe_T(i, l) * inv_Fe_T(m, j);
                }
            }
        }
    }
    return d2psi_dFe2;
}

} // namespace

double NeoHookean::eval_W(const VolumetricMaterialInputs& inputs) {
    const auto& [F, Fp, theta] = inputs;
    const MultiplicativeKinematics kinematics(F, Fp);
    const Eigen::Matrix3d& Fe = kinematics.elastic_gradient();
    const double log_det_Fe = eval_log_det_Fe(Fe, theta);
    return kinematics.eval_W(eval_psi(Fe, theta, log_det_Fe));
}

double NeoHookean::eval_W_change(const VolumetricMaterialChangeInputs& inputs) {
    const auto& [F0, F1, grad_u0, dF, Fp, theta] = inputs;
    if (!F1.allFinite() || !grad_u0.allFinite() || !dF.allFinite())
        throw std::invalid_argument("NeoHookean change requires finite gradients");
    const MultiplicativeKinematics kin(F0, Fp);
    const auto& Fe0 = kin.elastic_gradient();
    const auto& inv_Fp = kin.inverse_plastic_gradient();
    const Eigen::Matrix3d Fe1 = F1 * inv_Fp, dFe = dF * inv_Fp;
    const double log0 = eval_log_det_Fe(Fe0, theta), log1 = eval_log_det_Fe(Fe1, theta);
    const double lambda = theta[0], mu = theta[1];

    // Form H = Fe0 - I from grad_u0 where 1 - Fp_ii is exact, so sub-ULP strains survive.
    Eigen::Matrix3d F_minus_Fp = F0 - Fp;
    for (int i = 0; i < 3; ++i)
        if (Fp(i, i) >= 0.5 && Fp(i, i) <= 2.)
            F_minus_Fp(i, i) = grad_u0(i, i) + (1. - Fp(i, i));
    const Eigen::Matrix3d H = F_minus_Fp * inv_Fp;
    // Rotation-invariant metric strain E0 = C0 - I = H + H^T + H^T H preserves tiny strains even after rigid rotations.
    const Eigen::Matrix3d E0 = H.cwiseAbs().maxCoeff() <= 1e100
                                   ? Eigen::Matrix3d(H + H.transpose() + H.transpose() * H)
                                   : Eigen::Matrix3d(Fe0.transpose() * Fe0 - Eigen::Matrix3d::Identity());
    const double log_start = E0.cwiseAbs().maxCoeff() <= 0.5
                                 ? 0.5 * log_det_increment(E0, E0.trace() + higher_det_terms(E0), 2. * log0)
                                 : log_det_increment(H, H.trace() + higher_det_terms(H), log0);

    const Eigen::Matrix3d M = Fe0.partialPivLu().solve(dFe);
    const double delta_J = M.trace() + higher_det_terms(M);
    const double dlog = log_det_increment(M, delta_J, log1 - log0);
    const double log_mid = std::abs(delta_J) <= 0.5 ? log_start + 0.5 * dlog : 0.5 * (log0 + log1);

    const double dFe_max = dFe.cwiseAbs().maxCoeff();
    double mu_shear = 0.0;
    if (dFe_max == 0.0) {
        mu_shear = 0.0;
    } else if (dFe_max < 0x1p-200) {
        // Scale tiny increments by an exact power of two so O(dFe^2) shear terms do not underflow before * mu.
        int exp = 0;
        std::frexp(dFe_max, &exp);
        const int shift = -exp;
        const Eigen::Matrix3d dFe_s = dFe * std::ldexp(1.0, shift);
        const Eigen::Matrix3d C0 = Fe0.transpose() * Fe0;
        const Eigen::LDLT<Eigen::Matrix3d> C0_ldlt(C0);
        const Eigen::Matrix3d dC1 = Fe0.transpose() * dFe_s + dFe_s.transpose() * Fe0;
        const Eigen::Matrix3d dC2 = dFe_s.transpose() * dFe_s;
        const Eigen::Matrix3d S1 = C0_ldlt.solve(dC1);
        const Eigen::Matrix3d S2 = C0_ldlt.solve(dC2);
        const double tr_S1 = S1.trace();
        const double lin = 0.5 * E0.cwiseProduct(S1).sum();
        const double quad = 0.5 * E0.cwiseProduct(S2).sum() - 0.5 * quadratic_det_terms(S1) + 0.25 * tr_S1 * tr_S1;
        mu_shear = scaled_product(mu, lin, -shift) + scaled_product(mu, quad, -2 * shift);
    } else {
        // Use rotation-invariant metric change dC = C1 - C0 and S = C0^-1 dC so pure rotations cancel identically.
        const Eigen::Matrix3d C0 = Fe0.transpose() * Fe0;
        const Eigen::Matrix3d dC = Fe0.transpose() * dFe + dFe.transpose() * Fe0 + dFe.transpose() * dFe;
        const Eigen::Matrix3d S = C0.ldlt().solve(dC);
        const double higher_S = higher_det_terms(S);
        const double delta_C = S.trace() + higher_S;
        if (S.cwiseAbs().maxCoeff() <= 0.5 && std::abs(delta_C) <= 0.5) {
            const double shear = 0.5 * (E0.cwiseProduct(S).sum() - higher_S + x_minus_log1p(delta_C));
            mu_shear = mu * shear;
        } else {
            const double shear = (0.5 * Fe0 + 0.5 * Fe1).cwiseProduct(dFe).sum() - dlog;
            mu_shear = mu * shear;
        }
    }
    return kin.eval_W(mu_shear + scaled_product(lambda, log_mid, dlog));
}

Eigen::Matrix3d NeoHookean::eval_dW_dF(const VolumetricMaterialInputs& inputs) {
    const auto& [F, Fp, theta] = inputs;
    const MultiplicativeKinematics kinematics(F, Fp);
    const Eigen::Matrix3d& Fe = kinematics.elastic_gradient();
    const double log_det_Fe = eval_log_det_Fe(Fe, theta);
    return kinematics.eval_dW_dF(eval_dpsi_dFe(Fe, theta, log_det_Fe, eval_inv_Fe_T(Fe)));
}

Eigen::Matrix<double, 9, 9> NeoHookean::eval_d2W_dF2(const VolumetricMaterialInputs& inputs) {
    const auto& [F, Fp, theta] = inputs;
    const MultiplicativeKinematics kinematics(F, Fp);
    const Eigen::Matrix3d& Fe = kinematics.elastic_gradient();
    const double log_det_Fe = eval_log_det_Fe(Fe, theta);
    return kinematics.eval_d2W_dF2(eval_d2psi_dFe2(theta, log_det_Fe, eval_inv_Fe_T(Fe)));
}

Eigen::Matrix<double, 9, NeoHookean::num_parameters>
NeoHookean::eval_d2W_dF_dtheta(const VolumetricMaterialInputs& inputs) {
    const auto& [F, Fp, theta] = inputs;
    const MultiplicativeKinematics kinematics(F, Fp);
    const Eigen::Matrix3d& Fe = kinematics.elastic_gradient();
    const double log_det_Fe = eval_log_det_Fe(Fe, theta);
    const Eigen::Matrix3d inv_Fe_T = eval_inv_Fe_T(Fe);
    const Eigen::Matrix3d dP_dlambda = kinematics.eval_dW_dF(log_det_Fe * inv_Fe_T);
    const Eigen::Matrix3d dP_dmu = kinematics.eval_dW_dF(Fe - inv_Fe_T);
    Eigen::Matrix<double, 9, num_parameters> result;
    result.col(0) = dP_dlambda.reshaped();
    result.col(1) = dP_dmu.reshaped();
    return result;
}

Eigen::Matrix<double, 9, 9> NeoHookean::eval_d2W_dF_dFp(const VolumetricMaterialInputs& inputs) {
    const auto& [F, Fp, theta] = inputs;
    const MultiplicativeKinematics kinematics(F, Fp);
    const Eigen::Matrix3d& Fe = kinematics.elastic_gradient();
    const double log_det_Fe = eval_log_det_Fe(Fe, theta);
    const Eigen::Matrix3d inv_Fe_T = eval_inv_Fe_T(Fe);
    const Eigen::Matrix3d inv_Fp = Fp.inverse();
    const auto tangent = eval_d2psi_dFe2(theta, log_det_Fe, inv_Fe_T);
    const Eigen::Matrix3d P = kinematics.eval_dW_dF(eval_dpsi_dFe(Fe, theta, log_det_Fe, inv_Fe_T));
    Eigen::Matrix<double, 9, 9> result;
    for (int column = 0; column < 9; ++column) {
        Eigen::Matrix3d delta_Fp = Eigen::Matrix3d::Zero();
        delta_Fp.data()[column] = 1;
        const Eigen::Matrix3d delta_Fe = -Fe * delta_Fp * inv_Fp;
        const Eigen::Matrix<double, 9, 1> delta_stress = tangent * delta_Fe.reshaped();
        // Differentiate P = det(Fp) * psi_Fe * Fp^{-T}, including the volume factor.
        const Eigen::Matrix3d delta_P =
            (inv_Fp * delta_Fp).trace() * P +
            kinematics.plastic_volume_ratio() * delta_stress.reshaped(3, 3) * inv_Fp.transpose() -
            P * delta_Fp.transpose() * inv_Fp.transpose();
        result.col(column) = delta_P.reshaped();
    }
    if (!result.allFinite())
        throw std::domain_error("NeoHookean: non-finite plastic mixed derivative");
    return result;
}

double NeoHookean::eval_feasible_step(const VolumetricMaterialInputs& inputs,
                                      const VolumetricMaterialInputs& delta_inputs) {
    if (!delta_inputs.F.allFinite() || !delta_inputs.Fp.allFinite() || delta_inputs.theta.size() != num_parameters ||
        !delta_inputs.theta.allFinite())
        throw std::invalid_argument("NeoHookean step requires finite, compatible input increments");
    eval_W(inputs);
    double alpha = std::min(eval_positive_det_feasible_step(inputs.F, delta_inputs.F),
                            eval_positive_det_feasible_step(inputs.Fp, delta_inputs.Fp));
    for (int j = 0; j < num_parameters; ++j) {
        if (delta_inputs.theta[j] < 0)
            alpha = std::min(alpha, 0.9 * (inputs.theta[j] / -delta_inputs.theta[j]));
        else if (delta_inputs.theta[j] > 0)
            alpha =
                std::min(alpha, 0.9 * ((std::numeric_limits<double>::max() - inputs.theta[j]) / delta_inputs.theta[j]));
    }
    return alpha;
}

} // namespace litepgo::fem
