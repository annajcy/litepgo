#include "litepgo/solver/detail/inertia_energy.hpp"

#include "../testing/finite_difference.hpp"
#include "litepgo/energy/scalar/quadratic_energy.hpp"
#include "litepgo/fem/assembly/volume_mass_matrix.hpp"
#include "litepgo/linalg/sparse_pattern.hpp"
#include "litepgo/linalg/sparse_solver/eigen_ldlt.hpp"
#include "litepgo/solver/implicit_euler.hpp"

#include <cmath>
#include <limits>

namespace litepgo::solver::test {
using detail::InertiaEnergy;

TEST(InertiaEnergy, CoupledMassDerivativesAndNullspace) {
    Eigen::Matrix3d dense;
    dense << 2., -0.5, 0., -0.5, 3., 0., 0., 0., 0.;
    const SpMat mass = dense.sparseView();
    const Vec u_n = Eigen::Vector3d(3., -2., 1.);
    const Vec v_n = Eigen::Vector3d(1., -2., 4.);
    for (double dt : {0.25, 0.5}) {
        const InertiaEnergy inertia(mass, u_n, v_n, dt);
        const Vec predictor = u_n + dt * v_n;
        EXPECT_DOUBLE_EQ(inertia.evaluate(predictor)->value(), 0.);
        EXPECT_EQ(inertia.evaluate(predictor)->gradient(), Vec::Zero(3));

        const Vec offset = Eigen::Vector3d(1., 2., 3.);
        const Vec trial = predictor + offset;
        const auto eval = inertia.evaluate(trial);
        EXPECT_DOUBLE_EQ(eval->value(), 6. / (dt * dt));
        EXPECT_EQ(eval->gradient(), Eigen::Vector3d(1., 5.5, 0.) / (dt * dt));
        const SpMat projected = eval->projected_hessian();
        EXPECT_TRUE(linalg::same_pattern(projected, mass));
        EXPECT_EQ(Eigen::MatrixXd(projected), dense / (dt * dt));
        EXPECT_EQ(Eigen::MatrixXd(eval->hessian()), Eigen::MatrixXd(projected));
        energy::test::expect_derivatives_match(inertia, trial);
    }
}

TEST(InertiaEnergy, AcceptsRoundoffBetweenStoredTriangles) {
    Eigen::Matrix2d mass;
    mass << 2., 1., std::nextafter(1., 2.), 3.;
    const Vec zero = Vec::Zero(2);
    const InertiaEnergy inertia(mass.sparseView(), zero, zero, 1.);
    const SpMat H = inertia.evaluate(zero)->hessian();
    EXPECT_DOUBLE_EQ(H.coeff(0, 1), 1.);
    EXPECT_EQ(H.coeff(0, 1), H.coeff(1, 0));
}

TEST(InertiaEnergy, PreservesSmallVelocityIncrementAtLargeDisplacement) {
    SpMat mass(1, 1);
    mass.insert(0, 0) = 1.;
    const Vec u_n = Vec::Constant(1, 1e16);
    const InertiaEnergy inertia(mass, u_n, Vec::Ones(1), 1.);
    EXPECT_DOUBLE_EQ(inertia.evaluate(u_n)->value(), 0.5);
    EXPECT_DOUBLE_EQ(inertia.evaluate(u_n)->gradient()[0], -1.);
}

TEST(ImplicitEuler, AdvancesUndampedSpringFromAcceptedState) {
    SpMat mass(1, 1), stiffness(1, 1);
    mass.insert(0, 0) = 2.;
    stiffness.insert(0, 0) = 8.;
    ImplicitEuler integrator(mass);
    auto spring = std::make_shared<energy::QuadraticEnergy>(stiffness);
    DynamicState state{Vec::Ones(1), Vec::Constant(1, 2.)};
    linalg::EigenLDLT linear;
    for (double dt : {0.25, 0.25, 0.125}) {
        const double u = (state.u[0] + dt * state.v[0]) / (1. + dt * dt * 4.);
        const double v = state.v[0] - dt * 4. * u;
        auto result = integrator.step(spring, dof::DofReduction(1, {}), state, dt, NewtonOptions{}, linear,
                                      AbsoluteConvergence(1e-12));
        ASSERT_EQ(result.newton.status, NewtonStatus::Converged);
        ASSERT_TRUE(result.next.has_value());
        EXPECT_NEAR(result.next->u[0], u, 1e-14);
        EXPECT_NEAR(result.next->v[0], v, 1e-14);
        state = std::move(*result.next);
    }
}

TEST(InertiaEnergy, UsesPhysicalHermiteDerivativeVelocities) {
    Vec X(24);
    for (int i = 0; i < 8; ++i)
        X.segment<3>(3 * i) = fem::HexQ1Basis::coefficient_info(i).point;
    const mesh::HexMesh box{X, mesh::HexTopology(8, {{0, 1, 2, 3, 4, 5, 6, 7}})};
    auto mass =
        fem::assemble_volume_mass_matrix(box, fem::HexHermiteBasis{}, [](int, const Eigen::Vector3d&) { return 6.; });
    const Vec u_n = Vec::Zero(mass.rows());
    Vec v_n = Vec::Zero(mass.rows());
    // v_x = x(1-x) on the unit cube. Corner values vanish and only the d/dX slots move.
    for (int i = 0; i < 8; ++i)
        v_n[24 * i + 3] = 1. - 2. * X[3 * i];
    const double dt = 0.125;
    const InertiaEnergy inertia(std::move(mass), u_n, v_n, dt);
    EXPECT_NEAR(inertia.evaluate(u_n)->value(), 0.1, 1e-14); // (6/2) integral x^2(1-x)^2 dx
    EXPECT_DOUBLE_EQ(inertia.evaluate(dt * v_n)->value(), 0.);
}

TEST(InertiaEnergy, ValidatesStepStateAndMass) {
    SpMat mass(2, 2);
    mass.setIdentity();
    const Vec u = Vec::Zero(2);
    const double inf = std::numeric_limits<double>::infinity();
    for (double dt : {0., -1., inf, std::numeric_limits<double>::quiet_NaN()})
        EXPECT_THROW(InertiaEnergy(mass, u, u, dt), std::invalid_argument);
    EXPECT_THROW(InertiaEnergy(SpMat(2, 1), u, u, 1.), std::invalid_argument);
    EXPECT_THROW(InertiaEnergy(mass, Vec::Zero(1), u, 1.), std::invalid_argument);
    EXPECT_THROW(InertiaEnergy(mass, u, Vec::Zero(1), 1.), std::invalid_argument);
    EXPECT_THROW(InertiaEnergy(mass, u, Vec::Constant(2, inf), 1.), std::invalid_argument);
    EXPECT_THROW(InertiaEnergy(mass, u, u, 1e-200), std::overflow_error);
    mass.insert(0, 1) = 1.;
    EXPECT_THROW(InertiaEnergy(mass, u, u, 1.), std::invalid_argument);
    mass.insert(1, 0) = 0.5;
    EXPECT_THROW(InertiaEnergy(mass, u, u, 1.), std::invalid_argument);
    mass.coeffRef(0, 0) = inf;
    EXPECT_THROW(InertiaEnergy(mass, u, u, 1.), std::invalid_argument);
}

} // namespace litepgo::solver::test
