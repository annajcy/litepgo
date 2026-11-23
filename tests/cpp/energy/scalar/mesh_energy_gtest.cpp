#include "litepgo/energy/scalar/nonfinite_energy.hpp"
#include "../../testing/batch_fixtures.hpp"
#include "../../testing/element_formula_energy.hpp"
#include "../../testing/evaluate_energy.hpp"
#include "litepgo/dof/constant_dof_map.hpp"
#include "litepgo/dof/element_dof_map.hpp"
#include "litepgo/dof/stencil_dof_map.hpp"
#include "litepgo/dof/vertex_dof_map.hpp"
#include "litepgo/energy/response/affine_response.hpp"
#include "litepgo/energy/scalar/mesh_energy.hpp"
#include "litepgo/fem/basis/3d/hex_q1_basis.hpp"
#include "litepgo/fem/response/interpolated_response.hpp"
#include <future>

#include "litepgo/fem/material/volumetric/neo_hookean.hpp"
#include "litepgo/fem/quadrature/3d/gauss_legendre_3d.hpp"
#include "litepgo/mesh/triangle_mid_edge_stencils.hpp"
#include <Eigen/LU>
#include <atomic>
#include <cmath>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <tbb/global_control.h>

namespace litepgo::energy::test {

namespace {
using litepgo::testing::ElementFormulaEnergy;

mesh::HexTopology two_hexes() {
    return mesh::HexTopology(12, {{1, 3, 9, 4, 7, 6, 0, 10}, {3, 8, 5, 9, 6, 2, 11, 0}});
}
void check_fd(ElementFormulaEnergy& energy, const Vec& x) {
    Vec gradient;
    SpMat hessian;
    const double value = litepgo::testing::evaluate_energy(energy, x, &gradient, &hessian);
    EXPECT_DOUBLE_EQ(value, energy.evaluate(x)->value());
    EXPECT_TRUE(gradient.isApprox(energy.evaluate(x)->gradient(), 1e-13));
    EXPECT_TRUE(Eigen::MatrixXd(hessian).isApprox(Eigen::MatrixXd(energy.evaluate(x)->hessian()), 1e-13));
    const double step = 1e-5;
    for (Eigen::Index j = 0; j < x.size(); ++j) {
        Vec plus = x, minus = x;
        plus[j] += step;
        minus[j] -= step;
        EXPECT_NEAR(gradient[j], (energy.evaluate(plus)->value() - energy.evaluate(minus)->value()) / (2 * step), 1e-7);
        const Vec fd = (energy.evaluate(plus)->gradient() - energy.evaluate(minus)->gradient()) / (2 * step);
        EXPECT_LT((fd - Eigen::MatrixXd(hessian).col(j)).norm(), 1e-6);
    }
    {
        tbb::global_control threads(tbb::global_control::max_allowed_parallelism, 1);
        Vec g;
        SpMat h;
        EXPECT_DOUBLE_EQ(litepgo::testing::evaluate_energy(energy, x, &g, &h), value);
        EXPECT_EQ(g, gradient);
        EXPECT_EQ(Eigen::MatrixXd(h), Eigen::MatrixXd(hessian));
    }
    {
        tbb::global_control threads(tbb::global_control::max_allowed_parallelism, 4);
        Vec g;
        SpMat h;
        EXPECT_DOUBLE_EQ(litepgo::testing::evaluate_energy(energy, x, &g, &h), value);
        EXPECT_EQ(g, gradient);
        EXPECT_EQ(Eigen::MatrixXd(h), Eigen::MatrixXd(hessian));
    }
    EXPECT_NO_THROW(energy.evaluate(x)->hessian());
}

TEST(MeshEnergy, OwnsPlanUsesCurrentXAndSupportsTriangleAndTet) {
    const auto quadratic = [](int e, const auto& x_local, Vec* g, Eigen::MatrixXd* h) {
        const Vec flat = x_local.template reshaped<Eigen::RowMajor>();
        if (g)
            *g = (e + 1) * flat;
        if (h)
            *h = (e + 1) * Eigen::MatrixXd::Identity(flat.size(), flat.size());
        return 0.5 * (e + 1) * flat.squaredNorm();
    };
    ElementFormulaEnergy triangle(dof::VertexDofMap(mesh::TriangleTopology(4, {{2, 0, 1}, {1, 0, 3}}), 2), quadratic);
    Vec x = Vec::LinSpaced(8, 0.1, 0.8);
    check_fd(triangle, x);
    Vec counts(8);
    counts << 3, 3, 3, 3, 1, 1, 2, 2;
    EXPECT_TRUE(triangle.evaluate(x)->gradient().isApprox(counts.cwiseProduct(x), 1e-14));
    EXPECT_TRUE(Eigen::MatrixXd(triangle.evaluate(x)->hessian()).isApprox(Eigen::MatrixXd(counts.asDiagonal()), 1e-14));
    EXPECT_NE(triangle.evaluate(x)->value(), triangle.evaluate(2 * x)->value());
    EXPECT_DOUBLE_EQ(triangle.evaluate(x)->max_feasible_step(x), 1);
    ElementFormulaEnergy tet(dof::VertexDofMap(mesh::TetTopology(4, {{3, 1, 2, 0}}), 1), quadratic);
    check_fd(tet, Vec::LinSpaced(4, 0.1, 0.4));
}

TEST(MeshEnergy, StencilMapsAssembleNeighborCouplingsAndVariableLocalSizes) {
    const mesh::TriangleTopology topology(10, {{4, 1, 5}, {5, 1, 3}, {4, 5, 0}, {1, 4, 2}, {6, 7, 8}});
    const auto stencils = mesh::make_triangle_mid_edge_stencils(topology);
    auto energy = [&] {
        const dof::StencilDofMap map(topology.num_vertices(), stencils.vertices, 3);
        return ElementFormulaEnergy(map, [](int e, const Eigen::MatrixXd& local, Vec* g, Eigen::MatrixXd* h) {
            const Vec q = local.reshaped<Eigen::RowMajor>();
            if (g)
                *g = Vec::Constant(q.size(), (e + 1) * q.sum()) + q.array().cube().matrix();
            if (h) {
                h->setConstant(q.size(), q.size(), e + 1);
                h->diagonal().array() += 3 * q.array().square();
            }
            return 0.5 * (e + 1) * q.sum() * q.sum() + 0.25 * q.array().pow(4).sum();
        });
    }();
    const Vec x = Vec::LinSpaced(energy.num_dofs(), 0.1, 0.9);
    check_fd(energy, x);

    Vec expected_g = Vec::Zero(x.size());
    Eigen::MatrixXd expected_h = Eigen::MatrixXd::Zero(x.size(), x.size());
    double expected_value = 0;
    for (int e = 0; e < topology.num_cells(); ++e) {
        const auto& vertices = stencils.vertices[static_cast<std::size_t>(e)];
        double sum = 0, fourth_powers = 0;
        for (int v : vertices)
            for (int c = 0; c < 3; ++c) {
                sum += x[3 * v + c];
                fourth_powers += std::pow(x[3 * v + c], 4);
            }
        expected_value += 0.5 * (e + 1) * sum * sum + 0.25 * fourth_powers;
        for (int v : vertices)
            for (int c = 0; c < 3; ++c) {
                const int i = 3 * v + c;
                expected_g[i] += (e + 1) * sum + std::pow(x[i], 3);
                expected_h(i, i) += 3 * x[i] * x[i];
                for (int w : vertices)
                    for (int d = 0; d < 3; ++d)
                        expected_h(i, 3 * w + d) += e + 1;
            }
    }
    EXPECT_NEAR(energy.evaluate(x)->value(), expected_value, 1e-12);
    EXPECT_TRUE(energy.evaluate(x)->gradient().isApprox(expected_g, 1e-13));
    const Eigen::MatrixXd actual_h = energy.evaluate(x)->hessian();
    EXPECT_TRUE(actual_h.isApprox(expected_h, 1e-13));
    // Vertices 3 and 0 share no triangle, but both support the central face's stencil.
    EXPECT_DOUBLE_EQ(actual_h(3 * 3, 3 * 0 + 1), 1);
    EXPECT_TRUE(actual_h.bottomRows(3).isZero());
    EXPECT_TRUE(energy.evaluate(x)->gradient().tail(3).isZero());
    EXPECT_DOUBLE_EQ(energy.evaluate(x)->max_feasible_step(x), 1);
}

TEST(MeshEnergy, ProjectsEachLocalHessianBeforeScatter) {
    const auto topology = two_hexes();
    ElementFormulaEnergy energy(dof::ConstantDofMap(topology, 1),
                                [](int e, const Eigen::VectorXd& x_local, Vec* g, Eigen::MatrixXd* h) {
                                    double k = e == 0 ? -2 : 3;
                                    if (g)
                                        *g = k * x_local;
                                    if (h)
                                        *h = Eigen::MatrixXd::Constant(1, 1, k);
                                    return 0.5 * k * x_local.squaredNorm();
                                });
    EXPECT_EQ(energy.evaluate(Vec::Ones(1))->hessian().coeff(0, 0), 1);
    EXPECT_EQ(energy.evaluate(Vec::Ones(1))->projected_hessian().coeff(0, 0), 3);
}

TEST(MeshEnergy, FeasibleStepUsesMatchingLocalDofValuesAndDeltas) {
    const auto topology = two_hexes();
    ElementFormulaEnergy energy(
        dof::ElementDofMap(topology, 2),
        [](int, const Eigen::VectorXd& x_local, Vec*, Eigen::MatrixXd*) {
            if (x_local.minCoeff() <= 0)
                throw std::domain_error("positive only");
            return x_local.sum();
        },
        [](int, const Eigen::VectorXd& x_local, const Eigen::VectorXd& dx_local) {
            if (x_local.minCoeff() <= 0)
                throw std::domain_error("positive only");
            double alpha = 1;
            for (int j = 0; j < 2; ++j)
                if (dx_local[j] < 0)
                    alpha = std::min(alpha, 0.9 * -x_local[j] / dx_local[j]);
            return alpha;
        });
    Vec x(4), dx(4);
    x << 1, 2, 3, 4;
    dx << -2, 1, -12, 0;
    EXPECT_DOUBLE_EQ(energy.evaluate(x)->max_feasible_step(dx), 0.225);
    EXPECT_NO_THROW(energy.evaluate(x + energy.evaluate(x)->max_feasible_step(dx) * dx)->value());
    x[2] = -1;
    EXPECT_THROW(energy.evaluate(x)->value(), std::domain_error);
    EXPECT_THROW(energy.evaluate(x)->max_feasible_step(dx), std::domain_error);
}

TEST(MeshEnergy, RejectsMalformedOutputsAndHandlesIndependentRequests) {
    const dof::ConstantDofMap map(mesh::TriangleTopology(3, {{0, 1, 2}}), 2);
    ElementFormulaEnergy value_only(map, [](int, const Eigen::VectorXd&, Vec* g, Eigen::MatrixXd* h) {
        if (g || h)
            throw std::logic_error("unsupported");
        return 2.;
    });
    EXPECT_EQ(value_only.evaluate(Vec::Zero(2))->value(), 2);
    EXPECT_THROW(value_only.evaluate(Vec::Zero(2))->gradient(), std::logic_error);
    EXPECT_THROW(value_only.evaluate(Vec::Zero(2))->hessian(), std::logic_error);
    ElementFormulaEnergy second_only(map, [](int, const Eigen::VectorXd&, Vec* g, Eigen::MatrixXd* h) {
        if (g)
            throw std::logic_error("unsupported");
        if (h)
            *h = Eigen::Matrix2d::Identity();
        return 0.;
    });
    EXPECT_THROW(second_only.evaluate(Vec::Zero(2))->hessian(), std::logic_error);
    ElementFormulaEnergy bad(map, [](int, const Eigen::VectorXd&, Vec* g, Eigen::MatrixXd* h) {
        if (g)
            *g = Vec::Ones(1);
        if (h)
            *h = Eigen::MatrixXd::Ones(1, 2);
        return 0.;
    });
    EXPECT_THROW(bad.evaluate(Vec::Zero(2))->gradient(), std::logic_error);
    EXPECT_THROW(bad.evaluate(Vec::Zero(2))->hessian(), std::logic_error);
    ElementFormulaEnergy unwritten(map, [](int, const Eigen::VectorXd&, Vec*, Eigen::MatrixXd*) { return 0.; });
    EXPECT_THROW(unwritten.evaluate(Vec::Zero(2))->gradient(), std::logic_error);
    EXPECT_THROW(unwritten.evaluate(Vec::Zero(2))->hessian(), std::logic_error);
    ElementFormulaEnergy bad_step(
        map, [](int, const Eigen::VectorXd&, Vec*, Eigen::MatrixXd*) { return 0.; },
        [](int, const Eigen::VectorXd&, const Eigen::VectorXd&) { return std::numeric_limits<double>::quiet_NaN(); });
    EXPECT_THROW(bad_step.evaluate(Vec::Zero(2))->max_feasible_step(Vec::Ones(2)), std::logic_error);
    EXPECT_THROW(bad.evaluate(Vec::Zero(1))->value(), std::invalid_argument);
    EXPECT_THROW(bad.evaluate(Vec::Constant(2, std::numeric_limits<double>::infinity()))->value(),
                 std::invalid_argument);
    EXPECT_THROW((ElementFormulaEnergy(dof::VertexDofMap(two_hexes(), 0),
                                       [](int, const auto&, Vec*, Eigen::MatrixXd*) { return 0.; })),
                 std::invalid_argument);
}

TEST(MeshEnergy, EmptyMeshProducesZeroOutputs) {
    ElementFormulaEnergy energy(
        dof::VertexDofMap(mesh::HexTopology(2, {}), 3),
        [](int, const auto&, Vec*, Eigen::MatrixXd*) -> double { throw std::logic_error("must not run"); });
    EXPECT_EQ(energy.evaluate(Vec::Zero(6))->value(), 0);
    EXPECT_TRUE(energy.evaluate(Vec::Zero(6))->gradient().isZero());
    EXPECT_EQ(energy.evaluate(Vec::Zero(6))->hessian().nonZeros(), 0);
    EXPECT_DOUBLE_EQ(energy.evaluate(Vec::Zero(6))->max_feasible_step(Vec::Ones(6)), 1);
}

TEST(MeshEnergy, RejectsWrongInputBeforeCallbacks) {
    int calls = 0;
    const dof::ElementDofMap map(mesh::TriangleTopology(3, {{0, 1, 2}}), 2);
    ElementFormulaEnergy energy(map, [&calls](int, const auto&, Vec*, Eigen::MatrixXd*) {
        ++calls;
        return 0.;
    });
    Vec gradient = Vec::Constant(1, 7);
    SpMat hessian(2, 2);
    hessian.insert(0, 0) = 9;
    hessian.makeCompressed();
    const SpMat before = hessian;
    EXPECT_THROW(litepgo::testing::evaluate_energy(energy, Vec::Zero(3), &gradient, &hessian), std::invalid_argument);
    EXPECT_EQ(calls, 0);
    EXPECT_EQ(gradient, Vec::Constant(1, 7));
    EXPECT_EQ(Eigen::MatrixXd(hessian), Eigen::MatrixXd(before));
}

TEST(MeshEnergy, RejectsProjectionOverflowAtAssemblyBoundary) {
    const dof::ConstantDofMap map(mesh::TriangleTopology(3, {{0, 1, 2}}), 2);
    ElementFormulaEnergy energy(map, [](int, const auto&, Vec* g, Eigen::MatrixXd* h) {
        if (g)
            g->setZero();
        if (h)
            *h = Eigen::Matrix2d::Constant(std::numeric_limits<double>::max());
        return 0.;
    });
    const Vec x = Vec::Zero(2);
    EXPECT_TRUE(Eigen::MatrixXd(energy.evaluate(x)->hessian()).allFinite());
    EXPECT_THROW(energy.evaluate(x)->projected_hessian(), std::domain_error);
}

TEST(MeshEnergy, DistinguishesOverflowingEnergyFromOverflowingDerivatives) {
    const dof::ConstantDofMap map(mesh::TriangleTopology(3, {{0, 1, 2}, {0, 1, 2}}), 2);
    const Vec x = Vec::Zero(2);
    for (int request : {0, 1, 2}) {
        double scale = std::numeric_limits<double>::max();
        ElementFormulaEnergy energy(map, [&](int, const Vec&, Vec* g, Eigen::MatrixXd* H) {
            if (g)
                g->setConstant(2, request == 1 ? scale : 0);
            if (H)
                H->setConstant(2, 2, request == 2 ? scale : 0);
            return request == 0 ? scale : 0;
        });
        if (request == 0)
            EXPECT_THROW(energy.evaluate(x)->value(), litepgo::energy::NonfiniteEnergy);
        if (request == 1)
            EXPECT_THROW(energy.evaluate(x)->gradient(), std::domain_error);
        if (request == 2)
            EXPECT_THROW(energy.evaluate(x)->hessian(), std::domain_error);
        scale = 1;
        EXPECT_TRUE(std::isfinite(energy.evaluate(x)->value()));
        EXPECT_TRUE(energy.evaluate(x)->gradient().allFinite());
        EXPECT_TRUE(Eigen::MatrixXd(energy.evaluate(x)->hessian()).allFinite());
    }
}

struct SharedDofMap {
    std::vector<std::vector<int>> indices;
    SharedDofMap() {
        for (int e = 0; e < 513; ++e)
            indices.push_back(e % 13 == 0 ? std::vector<int>{}
                                          : std::vector<int>{e % 256, (e + 1) % 256, (7 * e) % 256, e % 256});
    }
    int num_dofs() const {
        return 257; // The last DOF is unused.
    }
    int num_elements() const {
        return static_cast<int>(indices.size());
    }
    std::vector<int> dof_indices(int e) const {
        return indices[static_cast<std::size_t>(e)];
    }
    Vec gather(int e, const ConstVecRef& x) const {
        const auto& dofs = indices[static_cast<std::size_t>(e)];
        Vec local(dofs.size());
        for (std::size_t j = 0; j < dofs.size(); ++j)
            local[static_cast<Eigen::Index>(j)] = x[dofs[j]];
        return local;
    }
};

TEST(MeshEnergy, ParallelAssemblyMatchesSerialWithSharedRepeatedAndUnusedDofs) {
    const SharedDofMap map;
    const auto local = [](int e, const Vec& x_local, Vec* g, Eigen::MatrixXd* h) {
        Eigen::MatrixXd A = Eigen::MatrixXd::Constant(x_local.size(), x_local.size(), 0.01 * (e % 3));
        A.diagonal().array() += 1 + e % 5;
        const Vec derivative = A * x_local;
        if (g)
            *g = derivative;
        if (h)
            *h = A;
        return 0.5 * x_local.dot(derivative);
    };
    ElementFormulaEnergy energy(map, local);
    const dof::EnergyAssembler serial(map.num_dofs(), map.indices);
    for (int state = 0; state < 3; ++state) {
        const Vec x = Vec::LinSpaced(map.num_dofs(), -0.4 + state, 0.7 + state);
        Vec expected_g = Vec::Zero(map.num_dofs());
        SpMat expected_h = serial.hessian_pattern();
        double expected_value = 0;
        for (int e = 0; e < map.num_elements(); ++e) {
            Vec g;
            Eigen::MatrixXd h;
            expected_value += local(e, map.gather(e, x), &g, &h);
            serial.add_gradient(e, g, expected_g);
            serial.add_hessian(e, h, expected_h);
        }
        for (int threads : {1, 2, 4, 8}) {
            tbb::global_control limit(tbb::global_control::max_allowed_parallelism, threads);
            for (int request = 0; request < 4; ++request) {
                SCOPED_TRACE(::testing::Message()
                             << "state=" << state << " threads=" << threads << " request=" << request);
                Vec g;
                SpMat h;
                EXPECT_EQ(litepgo::testing::evaluate_energy(energy, x, request & 1 ? &g : nullptr,
                                                            request & 2 ? &h : nullptr),
                          expected_value);
                if (request & 1)
                    EXPECT_EQ(g, expected_g);
                if (request & 2)
                    EXPECT_EQ(Eigen::MatrixXd(h), Eigen::MatrixXd(expected_h));
            }
        }
    }
}

TEST(MeshEnergy, ReusedBuffersRejectIncompleteWritesAndRecoverAfterExceptions) {
    bool write = true;
    ElementFormulaEnergy energy(dof::ConstantDofMap(mesh::TriangleTopology(3, {{0, 1, 2}, {0, 1, 2}}), 2),
                                [&write](int e, const Vec& x_local, Vec* g, Eigen::MatrixXd* h) {
                                    if (write && g)
                                        *g = 2 * (e + 1) * x_local;
                                    if (write && h)
                                        *h = 2 * (e + 1) * Eigen::Matrix2d::Identity();
                                    return (e + 1) * x_local.squaredNorm();
                                });
    Vec x = Eigen::Vector2d(0.2, 0.4), g;
    SpMat h;
    for (int request : {1, 2, 3}) {
        EXPECT_DOUBLE_EQ(
            litepgo::testing::evaluate_energy(energy, x, request & 1 ? &g : nullptr, request & 2 ? &h : nullptr),
            3 * x.squaredNorm());
        write = false;
        EXPECT_THROW(
            litepgo::testing::evaluate_energy(energy, x, request & 1 ? &g : nullptr, request & 2 ? &h : nullptr),
            std::logic_error);
        write = true;
        x.array() += 0.1;
        EXPECT_DOUBLE_EQ(litepgo::testing::evaluate_energy(energy, x, &g, &h), 3 * x.squaredNorm());
        EXPECT_EQ(g, 6 * x);
        EXPECT_EQ(Eigen::MatrixXd(h), 6 * Eigen::Matrix2d::Identity());
    }
}

TEST(MeshEnergy, ParallelFeasibleStepMatchesSerialAndPropagatesErrors) {
    const SharedDofMap map;
    std::atomic<int> calls = 0;
    bool bad_bound = false;
    const auto step = [&calls, &bad_bound](int e, const Vec& x_local, const Vec& dx_local) {
        ++calls;
        if (bad_bound && e == 500)
            return std::numeric_limits<double>::quiet_NaN();
        double alpha = 1;
        for (Eigen::Index j = 0; j < x_local.size(); ++j) {
            if (x_local[j] <= 0)
                throw std::domain_error("positive DOFs required");
            if (dx_local[j] < 0)
                alpha = std::min(alpha, 0.8 * x_local[j] / -dx_local[j]);
        }
        return alpha;
    };
    ElementFormulaEnergy energy(map, [](int, const Vec&, Vec*, Eigen::MatrixXd*) { return 0.; }, step);
    Vec x = Vec::LinSpaced(map.num_dofs(), 1, 2);
    const Vec dx = -Vec::LinSpaced(map.num_dofs(), 0.1, 3);
    double expected = 1;
    for (int e = 0; e < map.num_elements(); ++e)
        expected = std::min(expected, step(e, map.gather(e, x), map.gather(e, dx)));
    for (int threads : {1, 2, 4, 8}) {
        tbb::global_control limit(tbb::global_control::max_allowed_parallelism, threads);
        calls = 0;
        EXPECT_DOUBLE_EQ(energy.evaluate(x)->max_feasible_step(dx), expected);
        EXPECT_EQ(calls, map.num_elements());
        bad_bound = true;
        EXPECT_THROW(energy.evaluate(x)->max_feasible_step(dx), std::logic_error);
        bad_bound = false;
        x[0] = -1;
        EXPECT_THROW(energy.evaluate(x)->max_feasible_step(dx), std::domain_error);
        x[0] = 1;
        EXPECT_DOUBLE_EQ(energy.evaluate(x)->max_feasible_step(dx), expected);
    }
}
} // namespace

} // namespace litepgo::energy::test

#include "litepgo/energy/scalar/mesh_energy.hpp"

TEST(MeshEnergy, GroupsVariableStencilsAndAssembles) {
    using namespace litepgo;
    dof::StencilDofMap map(3, {{0, 1}, {1}, {1, 2}}, 3);
    ::litepgo::testing::BatchEnergyFixture batched(
        map,
        [](std::span<const int> ids, const energy::BatchMatrix& x, energy::BatchMatrix* g, energy::BatchMatrix* h) {
            EXPECT_LE(ids.size(), 2u);
            if (g)
                *g = x;
            if (h) {
                h->setZero(x.rows() * x.cols(), x.cols());
                for (Eigen::Index b = 0; b < x.rows(); ++b)
                    h->middleRows(b * x.cols(), x.cols()).setIdentity();
            }
            return Vec(0.5 * x.rowwise().squaredNorm());
        },
        2);
    const Vec x = Vec::Ones(9);
    Vec expected(9);
    expected << 1, 1, 1, 3, 3, 3, 1, 1, 1;
    EXPECT_DOUBLE_EQ(batched.evaluate(x)->value(), 7.5);
    EXPECT_TRUE(batched.evaluate(x)->gradient().isApprox(expected));
    EXPECT_TRUE(Eigen::MatrixXd(batched.evaluate(x)->hessian()).isApprox(Eigen::MatrixXd(expected.asDiagonal())));
    EXPECT_THROW((::litepgo::testing::BatchEnergyFixture(map, {}, 0)), std::invalid_argument);
}

#include "litepgo/energy/response/mesh_response.hpp"
#include <chrono>
#include <tbb/task_arena.h>
#include <thread>

TEST(MeshEnergy, BatchCallbacksRunConcurrentlyForEnergyResponseAndStep) {
    using namespace litepgo;
    tbb::global_control limit(tbb::global_control::max_allowed_parallelism, 4);
    tbb::task_arena arena(4);
    std::vector<std::vector<int>> indices(64, {0});
    dof::StencilDofMap map(1, indices, 1);
    std::atomic<int> active{0}, peak{0}, calls{0};
    const auto visit = [&] {
        const int count = ++active;
        int previous = peak.load();
        while (previous < count && !peak.compare_exchange_weak(previous, count)) {
        }
        ++calls;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        --active;
    };
    ::litepgo::testing::BatchEnergyFixture E(
        map,
        [&](auto, const energy::BatchMatrix& x, auto* g, auto* H) {
            visit();
            if (g)
                *g = x;
            if (H)
                H->setOnes(x.rows(), 1);
            return Vec(0.5 * x.rowwise().squaredNorm());
        },
        1,
        [&](auto, const auto& x, const auto&) {
            visit();
            return Vec::Constant(x.rows(), 0.5).eval();
        });
    ::litepgo::testing::BatchResponseFixture R(
        map, map,
        [&](auto, const energy::BatchMatrix& x, auto* J) {
            visit();
            if (J)
                J->setOnes(x.rows(), 1);
            return x;
        },
        1);
    const Vec x = Vec::Ones(1);
    const auto check = [&](auto operation) {
        calls = 0;
        peak = 0;
        arena.execute(operation);
        EXPECT_EQ(calls, 64);
        EXPECT_GT(peak, 1);
        EXPECT_EQ(active, 0);
    };
    check([&] { EXPECT_DOUBLE_EQ(E.evaluate(x)->value(), 32); });
    check([&] { EXPECT_DOUBLE_EQ(E.evaluate(x)->max_feasible_step(x), 0.5); });
    check([&] { EXPECT_DOUBLE_EQ(R.evaluate(x)->value()[0], 64); });
}

TEST(MeshEnergy, EmptyLocalDofsStillHaveOneValuePerElement) {
    using namespace litepgo;
    const dof::StencilDofMap map(1, {{}, {}}, 1);
    ::litepgo::testing::BatchEnergyFixture E(
        map,
        [](auto ids, const auto&, auto* g, auto* H) {
            if (g)
                g->resize(ids.size(), 0);
            if (H)
                H->resize(0, 0);
            return Vec::Ones(ids.size()).eval();
        },
        1);
    const Vec x = Vec::Zero(1);
    EXPECT_DOUBLE_EQ(E.evaluate(x)->value(), 2);
    EXPECT_TRUE(E.evaluate(x)->gradient().isZero());
    EXPECT_EQ(E.evaluate(x)->hessian().nonZeros(), 0);
    EXPECT_EQ(E.evaluate(x)->projected_hessian().nonZeros(), 0);
}

TEST(MeshEnergy, SharedWorkspaceRejectsOverlappingStepAndRecovers) {
    using namespace litepgo;
    std::promise<void> entered, release;
    auto entered_future = entered.get_future();
    auto release_future = release.get_future().share();
    const dof::ElementDofMap map(mesh::TriangleTopology(3, {{0, 1, 2}}), 2);
    bool wait = true;
    litepgo::testing::ElementFormulaEnergy energy(map, [&](int, const auto&, Vec* g, Eigen::MatrixXd* H) {
        if (wait) {
            entered.set_value();
            release_future.wait();
        }
        if (g)
            g->setZero();
        if (H)
            H->setZero();
        return 0.;
    });
    const Vec x = Vec::Zero(2);
    auto evaluation = std::async(std::launch::async, [&] { return energy.evaluate(x)->value(); });
    entered_future.wait();
    EXPECT_THROW(energy.evaluate(x)->max_feasible_step(x), std::logic_error);
    release.set_value();
    EXPECT_EQ(evaluation.get(), 0);
    wait = false;
    EXPECT_EQ(energy.evaluate(x)->value(), 0);
}
