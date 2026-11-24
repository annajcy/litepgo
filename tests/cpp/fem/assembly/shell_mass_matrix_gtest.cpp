#include "litepgo/fem/assembly/shell_mass_matrix.hpp"

#include <gtest/gtest.h>

namespace litepgo::fem::test {

TEST(ShellMassMatrix, FoldedPatchAccumulatesFaceBlocksInVertexMajorOrder) {
    Vec X(15);
    X << 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 9, 9, 9;
    const mesh::TriangleMesh mesh{X, mesh::TriangleTopology(5, {{0, 1, 2}, {1, 0, 3}})};
    // Areas 1 and 2, densities 6 and 12, thickness 1/2 -> face masses 3 and 12.
    const SpMat M =
        assemble_shell_mass_matrix(mesh, .5, [](int face, const Eigen::Vector3d&) { return 6. * (1 + face); });
    const Eigen::Matrix<double, 5, 5> scalar{
        {2.5, 1.25, .25, 1., 0.}, {1.25, 2.5, .25, 1., 0.}, {.25, .25, .5, 0., 0.},
        {1., 1., 0., 2., 0.},     {0., 0., 0., 0., 0.},
    };
    ASSERT_EQ(M.rows(), 15);
    ASSERT_EQ(M.cols(), 15);
    for (int i = 0; i < 15; ++i)
        for (int j = 0; j < 15; ++j)
            EXPECT_NEAR(M.coeff(i, j), i % 3 == j % 3 ? scalar(i / 3, j / 3) : 0., 1e-14);
}

} // namespace litepgo::fem::test
