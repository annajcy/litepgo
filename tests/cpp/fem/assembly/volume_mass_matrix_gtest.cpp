#include "litepgo/fem/assembly/volume_mass_matrix.hpp"

#include <array>
#include <gtest/gtest.h>

namespace litepgo::fem::test {

TEST(TetP1MassMatrix, FullConsistentMatrixInVertexMajorOrder) {
    Vec X(12);
    X << 1, 1, 1, 3, 1, 1, 1, 4, 1, 1, 1, 5;
    const mesh::TetMesh tet{X, mesh::TetTopology(4, {{0, 1, 2, 3}})};
    const SpMat M = assemble_volume_mass_matrix(tet, TetP1Basis{}, [](int, const Eigen::Vector3d&) { return 5.; });
    // Volume = 4, mass = 20. Every scalar diagonal is 2 and every off-diagonal is 1.
    ASSERT_EQ(M.rows(), 12);
    ASSERT_EQ(M.cols(), 12);
    ASSERT_EQ(M.nonZeros(), 48);
    for (int i = 0; i < 12; ++i)
        for (int j = 0; j < 12; ++j) {
            const double expected = i % 3 == j % 3 ? (i == j ? 2. : 1.) : 0.;
            EXPECT_NEAR(M.coeff(i, j), expected, 1e-14);
        }
}

TEST(TetP1MassMatrix, SharedFaceAccumulatesCellMasses) {
    Vec X(18);
    X << 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, -2, 2, 2, 2;
    const mesh::TetMesh mesh{X, mesh::TetTopology(6, {{0, 1, 2, 3}, {0, 2, 1, 4}})};
    const SpMat M = assemble_volume_mass_matrix(mesh, TetP1Basis{}, [](int, const Eigen::Vector3d&) { return 6.0; });
    EXPECT_NEAR(M.coeff(0, 0), 0.3, 1e-14);
    EXPECT_NEAR(M.coeff(0, 3), 0.15, 1e-14);
    EXPECT_NEAR(M.coeff(9, 9), 0.1, 1e-14);
    EXPECT_NEAR(M.coeff(12, 12), 0.2, 1e-14);
    EXPECT_NEAR(M.coeff(9, 12), 0., 1e-14);
    EXPECT_NEAR(M.coeff(15, 15), 0., 1e-14); // isolated vertex
    Vec v = Vec::Zero(18);
    for (int i = 0; i < 6; ++i)
        v[3 * i + 2] = 2.;
    EXPECT_NEAR(0.5 * v.dot(M * v), 6., 1e-13);
}

TEST(TetP1MassMatrix, CallbackSamplesPhysicalPositionAndCellIndex) {
    Vec X(15);
    X << 5, 0, 0, 6, 0, 0, 5, 1, 0, 5, 0, 1, 5, 0, -1;
    const mesh::TetMesh mesh{X, mesh::TetTopology(5, {{0, 1, 2, 3}, {0, 2, 1, 4}})};
    std::array<int, 2> samples{};
    const SpMat M = assemble_volume_mass_matrix(mesh, TetP1Basis{}, [&](int cell, const Eigen::Vector3d& X) {
        ++samples.at(cell);
        return 2. + cell + (X.x() - 5.);
    });
    EXPECT_EQ(samples[0], 18);
    EXPECT_EQ(samples[1], 18);
    // At the shared x=6 vertex each tetrahedron integrates (2 + cell + r) * r^2.
    EXPECT_NEAR(M.coeff(3, 3), 5. / 60. + 2. / 120., 1e-14);
    // The last vertices are on separate cells. Their basis functions differ from r.
    EXPECT_NEAR(M.coeff(9, 9), 2. / 60. + 1. / 360., 1e-14);
    EXPECT_NEAR(M.coeff(12, 12), 3. / 60. + 1. / 360., 1e-14);
}

TEST(HexQ1MassMatrix, AffineShearedBoxMatchesTensorProductInVertexMajorOrder) {
    Eigen::Matrix3d A;
    A << 2, 1, 0, 0, 3, 1, 0, 0, 4;
    Vec X(24);
    for (int i = 0; i < 8; ++i)
        X.segment<3>(3 * i) = A * HexQ1Basis::coefficient_info(i).point + Eigen::Vector3d(11, -2, 4);
    const mesh::HexMesh mesh{X, mesh::HexTopology(8, {{0, 1, 2, 3, 4, 5, 6, 7}})};
    const SpMat M = assemble_volume_mass_matrix(mesh, HexQ1Basis{}, [](int, const Eigen::Vector3d&) { return 2.; });
    ASSERT_EQ(M.rows(), 24);
    ASSERT_EQ(M.cols(), 24);
    ASSERT_EQ(M.nonZeros(), 192);
    for (int i = 0; i < 24; ++i) {
        const auto a = HexQ1Basis::coefficient_info(i / 3).point;
        for (int j = 0; j < 24; ++j) {
            const auto b = HexQ1Basis::coefficient_info(j / 3).point;
            double expected = i % 3 == j % 3 ? 48. : 0.;
            for (int axis = 0; axis < 3; ++axis)
                expected *= a[axis] == b[axis] ? 1. / 3. : 1. / 6.;
            EXPECT_NEAR(M.coeff(i, j), expected, 1e-13);
        }
    }
}

TEST(HexHermiteMassMatrix, SharedPhysicalDerivativeSlotsOnUnequalBoxes) {
    // Two boxes stacked in Z: [0,1] at density 1 and [1,3] at density 2.
    Vec X(36);
    Vec velocity = Vec::Zero(24 * 12);
    Vec translation = Vec::Zero(24 * 12);
    for (int i = 0; i < 12; ++i) {
        const double z = i < 4 ? 0. : (i < 8 ? 1. : 3.);
        const auto xy = HexQ1Basis::coefficient_info(i % 4).point;
        X.segment<3>(3 * i) = Eigen::Vector3d(xy.x(), xy.y(), z);
        velocity[24 * i + 2] = z * (3 - z);
        velocity[24 * i + 11] = 3 - 2 * z; // z component of the Z-derivative slot
        translation[24 * i + 2] = 1.;
    }
    const mesh::HexMesh mesh{X, mesh::HexTopology(12, {{0, 1, 2, 3, 4, 5, 6, 7}, {4, 5, 6, 7, 8, 9, 10, 11}})};
    std::array<int, 2> calls{};
    const SpMat M = assemble_volume_mass_matrix(mesh, HexHermiteBasis{}, [&](int cell, const Eigen::Vector3d& p) {
        ++calls.at(cell);
        EXPECT_GT(p.z(), cell == 0 ? 0. : 1.);
        EXPECT_LT(p.z(), cell == 0 ? 1. : 3.);
        return 1. + cell;
    });
    EXPECT_EQ(calls[0], 64);
    EXPECT_EQ(calls[1], 64);
    EXPECT_EQ(M.rows(), 24 * 12);
    EXPECT_NEAR(translation.dot(M * translation), 5., 1e-13);
    EXPECT_NEAR(0.5 * velocity.dot(M * velocity), 7.25, 1e-13);
}

} // namespace litepgo::fem::test
