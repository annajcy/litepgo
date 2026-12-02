#pragma once
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <type_traits>
#include <ipc/collisions/normal/edge_edge.hpp>
#include <ipc/potentials/barrier_potential.hpp>

namespace litepgo::contact::detail {
inline Eigen::Vector3d separation(const ipc::VectorMax12d& p, const ipc::VectorMax4d& c) {
    Eigen::Vector3d r = Eigen::Vector3d::Zero();
    for (Eigen::Index i = 1; i < c.size(); ++i)
        r += c[i] * (p.segment<3>(3 * i) - p.head<3>());
    return r;
}

// m = 1 - max(1 - |edgeA x edgeB|^2 / eps, 0)^2.
inline double mollifier_change(const ipc::EdgeEdgeNormalCollision& pair, const ipc::VectorMax12d& a,
                               const ipc::VectorMax12d& b, const ipc::VectorMax12d& dp) {
    const auto edge = [](const ipc::VectorMax12d& p, int i) -> Eigen::Vector3d {
        return p.segment<3>(i + 3) - p.segment<3>(i);
    };
    const Eigen::Vector3d n0 = edge(a, 0).cross(edge(a, 6)), n1 = edge(b, 0).cross(edge(b, 6));
    const double z0 = n0.squaredNorm() / pair.eps_x, z1 = n1.squaredNorm() / pair.eps_x;
    if (z0 >= 1 && z1 >= 1)
        return 0;
    if (z0 >= 1)
        return -(1 - z1) * (1 - z1);
    if (z1 >= 1)
        return (1 - z0) * (1 - z0);
    const Eigen::Vector3d dn =
        0.5 * ((edge(a, 0) + edge(b, 0)).cross(edge(dp, 6)) + edge(dp, 0).cross(edge(a, 6) + edge(b, 6)));
    return ((1 - z0) + (1 - z1)) * (n0 + n1).dot(dn) / pair.eps_x;
}

template <class Pair>
double barrier_change(const Pair& first, const Pair& last, const ipc::VectorMax12d& a, const ipc::VectorMax12d& b,
                      const ipc::VectorMax12d& dp, const ipc::BarrierPotential& barrier) {
    const double dmin = first.dmin;
    const double q0 = first.compute_distance(a) - dmin * dmin, q1 = last.compute_distance(b) - dmin * dmin;
    const double h = barrier.dhat() * (2 * dmin + barrier.dhat());
    // Clamping and widely separated distances are well resolved by endpoint evaluation.
    if (q0 >= h || q1 >= h || std::min(q0, q1) < 0.5 * std::max(q0, q1))
        return barrier(last, b) - barrier(first, a);
    // Closest separation is orthogonal to the tangents of the shared feature at each endpoint.
    const auto c0 = first.compute_coefficients(a), c1 = last.compute_coefficients(b);
    const double dq = separation(b, c1).dot(separation(dp, c0)) + separation(a, c0).dot(separation(dp, c1));
    const double u0 = q0 - h, u1 = q1 - h;
    const auto log_ratio = [h](double q) { return q > h * 0.5 ? std::log1p((q - h) / h) : std::log(q / h); };
    const double l0 = log_ratio(q0), l1 = log_ratio(q1);
    // b(q) = -(q-h)^2 log(q/h). Use the product identity with endpoint averages.
    const double dl = dq >= 0 ? std::log1p(dq / q0) : -std::log1p(-dq / q1);
    const double db = -0.5 * ((u0 * u0 + u1 * u1) * dl + (l0 + l1) * (u0 + u1) * dq);
    const double m0 = first.mollifier(a), m1 = last.mollifier(b);
    double dm = 0;
    if constexpr (std::is_same_v<Pair, ipc::EdgeEdgeNormalCollision>)
        dm = mollifier_change(first, a, b, dp);
    const double dwm = 0.5 * ((first.weight + last.weight) * dm + (m0 + m1) * (last.weight - first.weight));
    const double scale = barrier.use_physical_barrier() ? barrier.dhat() / (h * h) : 1.;
    return scale * 0.5 * ((first.weight * m0 + last.weight * m1) * db - (u0 * u0 * l0 + u1 * u1 * l1) * dwm);
}
} // namespace litepgo::contact::detail
