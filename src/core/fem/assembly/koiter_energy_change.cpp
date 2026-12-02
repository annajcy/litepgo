#include "litepgo/energy/scalar/detail/compensated_sum.hpp"
#include "litepgo/fem/assembly/shell_fem_energy.hpp"
#include "litepgo/fem/material/shell/koiter_stvk.hpp"
#include "litepgo/fem/material/shell/pointwise_shell_adapter.hpp"
#include <Eigen/Geometry>

namespace litepgo::fem {
namespace {
using V3 = Eigen::Vector3d;
using Forms = Eigen::Matrix<double, 6, 1>;

// Carry a vector at the start and its finite increment. These product rules include
// the quadratic terms, even for a large trial step.
struct Secant {
    V3 start, end, change;
    V3 mid() const {
        return 0.5 * (start + end);
    }
    Secant operator+(const Secant& b) const {
        return {start + b.start, end + b.end, change + b.change};
    }
    Secant cross(const Secant& b) const {
        return {start.cross(b.start), end.cross(b.end), mid().cross(b.change) + change.cross(b.mid())};
    }
    double dot_change(const Secant& b) const {
        return mid().dot(b.change) + change.dot(b.mid());
    }
};

struct FormSecant {
    Forms start, change;
};

template <class Edges> FormSecant form_secant(const std::array<int, 3>& opposite, Edges edge) {
    const auto e = edge(1, 0), f = edge(2, 0), N = e.cross(f);
    V3 c = V3::Zero(), dc = V3::Zero();
    for (int k = 0; k < 3; ++k) {
        const int p = opposite[k];
        if (p < 0)
            continue;
        const int j = (k + 1) % 3, l = (k + 2) % 3;
        const auto neighbor = edge(l, p).cross(edge(j, p)), m = N + neighbor, q = edge(j, k) + edge(l, k);
        const double r0 = m.start.norm(), r1 = m.end.norm();
        const double dr = 2.0 * (m.mid() / (r0 + r1)).dot(m.change);
        c[k] = -q.start.dot(neighbor.start) / r0;
        const double c1 = -q.end.dot(neighbor.end) / r1;
        // Difference of c*r = -q.N using the endpoint product identity.
        dc[k] = (-2 * q.dot_change(neighbor) - (c[k] + c1) * dr) / (r0 + r1);
    }
    Forms d;
    d << e.dot_change(e), e.dot_change(f), f.dot_change(f), dc[0] + dc[1], dc[0], dc[0] + dc[2];
    Forms start;
    start << e.start.squaredNorm(), e.start.dot(f.start), f.start.squaredNorm(), c[0] + c[1], c[0], c[0] + c[2];
    return {start, d};
}

double face_change(const TriangleMidEdgeRestData& rest, std::span<const int> dofs, const Vec& u0, const Vec& u1,
                   const Vec& du, double thickness, const Vec& theta) {
    const auto edge = [&](int to, int from, const Vec& field) -> V3 {
        V3 result;
        for (int i = 0; i < 3; ++i)
            result[i] = field[dofs[3 * to + i]] - field[dofs[3 * from + i]];
        return result;
    };
    // Compute strain relative to rest with the same finite-difference identities:
    // even the first loading increment can be smaller than one ULP of the rest metric.
    const auto strain = form_secant(rest.opposite, [&](int to, int from) -> Secant {
        const V3 x = rest.X_local.row(to) - rest.X_local.row(from), u = edge(to, from, u0);
        return {x, x + u, u};
    });
    const auto trial = form_secant(rest.opposite, [&](int to, int from) -> Secant {
        const V3 x = rest.X_local.row(to) - rest.X_local.row(from);
        return {x + edge(to, from, u0), x + edge(to, from, u1), edge(to, from, du)};
    });
    const Forms mid_strain =
        (strain.start - pack_shell_forms(rest.a_bar, rest.b_bar)) + strain.change + 0.5 * trial.change;
    const auto stiffness =
        KoiterStVK::eval_d2W_dab2({rest.a_bar, rest.b_bar, rest.a_bar, rest.b_bar, thickness, theta});
    return 0.5 * rest.sqrt_det_a_bar * trial.change.dot(stiffness * mid_strain);
}
} // namespace

std::optional<double> ShellFemEnergy::mesh_energy_change(const Vec& start, const Vec& end, const Vec& increment) const {
    if (!dynamic_cast<const PointwiseShellAdapter<KoiterStVK>*>(material_.get()))
        return std::nullopt;
    std::vector<double> changes(rest_data_.size());
    tbb::parallel_for(std::size_t(0), changes.size(), [&](std::size_t e) {
        changes[e] = face_change(rest_data_[e], element_dofs(static_cast<int>(e)), start, end, increment, thickness_[e],
                                 theta_[e]);
    });
    energy::detail::CompensatedSum sum;
    for (double d : changes)
        sum.add(d);
    return sum.value();
}
} // namespace litepgo::fem
