#pragma once

#include "litepgo/common/types.hpp"
#include "litepgo/dof/stencil_dof_map.hpp"

#include <Eigen/Core>
#include <array>
#include <vector>

namespace litepgo::fem {

// Build once per fixed reference face, using the same stencil and curvature rule as the current pose.
struct TriangleMidEdgeRestData {
    TriangleMidEdgeRestData(Eigen::MatrixXd X, std::array<int, 3> opposite_rows);

    Eigen::MatrixXd X_local;
    std::array<int, 3> opposite;
    Eigen::Matrix2d a_bar;
    Eigen::Matrix2d b_bar;
    double sqrt_det_a_bar;
};

// Build TriangleMidEdgeRestData for every stencil face in parallel from flat xyz coordinates x.
std::vector<TriangleMidEdgeRestData>
make_triangle_mid_edge_rest_data(const dof::StencilDofMap& displacement_map, const Eigen::Ref<const Vec>& x,
                                 const std::vector<std::array<int, 3>>& opposite_rows);

struct TriangleMidEdgeKinematics {
    Eigen::Matrix2d a;
    Eigen::Matrix2d b;
};

// Packed (a11,a12,a22,b11,b12,b22) endpoints and finite secant differences.
struct TriangleMidEdgeFormChange {
    Eigen::Matrix<double, 6, 1> ab_start;
    Eigen::Matrix<double, 6, 1> ab_end;
    Eigen::Matrix<double, 6, 1> strain_start; // ab_start - ab_bar without rest-metric cancellation
    Eigen::Matrix<double, 6, 1> delta_ab;     // ab_end - ab_start without endpoint cancellation
};

// x has 3 to 6 rows: the central face first, then unique opposite vertices.
// opposite[k] is the local row across edge k, or -1 at a boundary (zero edge curvature).
// Uses area-weighted mid-edge normals; b follows the convention b_ab = n.dot(x_,ab).
// Optional outputs are independently nullable and overwritten. Rows/components use
// (a11,a12,a22,b11,b12,b22), without doubling mixed entries; x flattens by row.
// dab_dx is 6-by-3n; each d2ab_dx2 entry is 3n-by-3n.
// Both derivative orders use analytic formulas; second derivatives are computed only when requested.
// Invalid layout/non-finite inputs throw invalid_argument; degenerate faces,
// cancelling adjacent normals, or unrepresentable results throw std::domain_error.
TriangleMidEdgeKinematics eval_triangle_mid_edge_kinematics(const Eigen::Ref<const Eigen::MatrixXd>& x,
                                                            const std::array<int, 3>& opposite,
                                                            Eigen::MatrixXd* dab_dx = nullptr,
                                                            std::array<Eigen::MatrixXd, 6>* d2ab_dx2 = nullptr);

// Conservative inclusive bound in [0,1] preserving face areas and averaged normals
// along x+t*dx for every t in [0,alpha]. Uses half of each initial geometric margin.
// Validates x as above and requires a matching finite dx; may return zero when
// direction coefficients are unrepresentable. Material feasibility belongs to the caller.
double eval_triangle_mid_edge_feasible_step(const Eigen::Ref<const Eigen::MatrixXd>& x,
                                            const Eigen::Ref<const Eigen::MatrixXd>& dx,
                                            const std::array<int, 3>& opposite);

// Secant fundamental-form changes from u0 to u1 with displacement increment du,
// validating both endpoint poses against the mid-edge degeneracy checks.
TriangleMidEdgeFormChange eval_triangle_mid_edge_form_change(const TriangleMidEdgeRestData& rest,
                                                             const Eigen::Ref<const Eigen::MatrixXd>& u0,
                                                             const Eigen::Ref<const Eigen::MatrixXd>& u1,
                                                             const Eigen::Ref<const Eigen::MatrixXd>& du);

} // namespace litepgo::fem
