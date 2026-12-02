#include "litepgo/contact/ipctk_contact_energy.hpp"
#include "detail/ipctk_barrier_change.hpp"
#include "litepgo/contact/detail/pair_weights.hpp"
#include "litepgo/energy/scalar/detail/compensated_sum.hpp"

#include <ipc/broad_phase/lbvh.hpp>
#include <ipc/candidates/candidates.hpp>
#include <ipc/ccd/tight_inclusion_ccd.hpp>
#include <ipc/collision_mesh.hpp>
#include <ipc/collisions/normal/normal_collisions.hpp>
#include <ipc/ipc.hpp>
#include <ipc/potentials/barrier_potential.hpp>
#include <tbb/blocked_range.h>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <tbb/task_arena.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

namespace litepgo::contact {

namespace {

IPCTKContactOptions checked_options(const IPCTKContactOptions& options) {
    if (!std::isfinite(options.dhat) || options.dhat <= 0.0) {
        throw std::invalid_argument("IPCTKContactEnergy requires a finite positive dhat");
    }
    if (!std::isfinite(options.min_distance) || options.min_distance < 0.0) {
        throw std::invalid_argument("IPCTKContactEnergy requires a finite non-negative min_distance");
    }
    if (!std::isfinite(options.ccd_tolerance) || options.ccd_tolerance <= 0.0 || options.ccd_max_iterations <= 0) {
        throw std::invalid_argument("IPCTKContactEnergy requires a finite positive CCD tolerance and iteration budget");
    }
    const double threshold = options.dhat * (options.dhat + 2 * options.min_distance);
    if (options.use_physical_barrier) {
        const double scale = options.dhat / (threshold * threshold);
        if (!std::isfinite(scale) || scale <= 0)
            throw std::invalid_argument("IPCTKContactEnergy requires a representable physical barrier normalization");
    }
    return options;
}

int checked_num_dofs(const mesh::TriangleMesh& surface) {
    surface.validate();
    if (surface.topology.num_vertices() == 0) {
        throw std::invalid_argument("IPCTKContactEnergy requires a nonempty surface");
    }
    return 3 * surface.topology.num_vertices();
}

// The rows of an n x 3 matrix from vertex-major xyz coordinates.
Eigen::MatrixXd vertex_rows(const ConstVecRef& x) {
    return x.reshaped(3, x.size() / 3).transpose();
}

// Each undirected edge of the faces once, as sorted vertex pairs in sorted order.
Eigen::MatrixXi unique_edges(const mesh::TriangleTopology& topology) {
    const auto edges = contact_edges(topology);
    Eigen::MatrixXi result(static_cast<Eigen::Index>(edges.size()), 2);
    for (std::size_t e = 0; e < edges.size(); ++e) {
        result(static_cast<Eigen::Index>(e), 0) = edges[e][0];
        result(static_cast<Eigen::Index>(e), 1) = edges[e][1];
    }
    return result;
}

Eigen::MatrixXi face_rows(const mesh::TriangleTopology& topology) {
    Eigen::MatrixXi faces(topology.num_cells(), 3);
    for (int f = 0; f < topology.num_cells(); ++f) {
        for (int j = 0; j < 3; ++j) {
            faces(f, j) = topology.cell_vertices(f)[static_cast<std::size_t>(j)];
        }
    }
    return faces;
}

// Consume surface pairs as the BVH visits them. Returning false after the visit
// keeps IPC from also appending the pair to a thread-local candidate vector.
class SweptSurfaceCCD final : public ipc::LBVH {
  public:
    SweptSurfaceCCD(const ipc::CollisionMesh& mesh, const detail::PairWeights& weights, const Eigen::MatrixXd& start,
                    const Eigen::MatrixXd& end, const ipc::TightInclusionCCD& ccd, double min_distance)
        : mesh_(mesh), weights_(weights), start_(start), end_(end), ccd_(ccd), min_distance_(min_distance) {}

    void visit(const ipc::CollisionStencil& candidate) const {
        double toi = 1.0;
        if (candidate.ccd(candidate.dof(start_, mesh_.edges(), mesh_.faces()),
                          candidate.dof(end_, mesh_.edges(), mesh_.faces()), toi, min_distance_, 1.0, ccd_)) {
            double& best = earliest_.local();
            best = std::min(best, toi);
        }
    }

    double earliest() const {
        double result = 1.0;
        for (const double toi : earliest_)
            result = std::min(result, toi);
        return std::clamp(result, 0.0, 1.0);
    }

  private:
    bool can_edges_collide(size_t a, size_t b) const override {
        const auto ea = static_cast<ipc::index_t>(a), eb = static_cast<ipc::index_t>(b);
        if (weights_.edge_edge(ea, eb) > 0 && ipc::LBVH::can_edges_collide(a, b))
            visit(ipc::EdgeEdgeCandidate(ea, eb));
        return false;
    }
    bool can_face_vertex_collide(size_t f, size_t v) const override {
        const auto face = static_cast<ipc::index_t>(f), vertex = static_cast<ipc::index_t>(v);
        if (weights_.vertex_face(vertex, face) > 0 && ipc::LBVH::can_face_vertex_collide(f, v))
            visit(ipc::FaceVertexCandidate(face, vertex));
        return false;
    }

    const ipc::CollisionMesh& mesh_;
    const detail::PairWeights& weights_;
    const Eigen::MatrixXd& start_;
    const Eigen::MatrixXd& end_;
    const ipc::TightInclusionCCD& ccd_;
    double min_distance_;
    mutable tbb::enumerable_thread_specific<double> earliest_{[] { return 1.0; }};
};

// Adds block (3a.., 3b..) of a pair's local Hessian into the stored entries of
// vertex block (va, vb). The pattern stores whole 3x3 blocks, so each column of
// the block holds three consecutive rows.
void add_block(SpMat& hessian, const ipc::MatrixMax12d& local, int a, int b, int va, int vb) {
    const int* rows = hessian.innerIndexPtr();
    for (int c = 0; c < 3; ++c) {
        const int column = 3 * vb + c;
        const int* begin = rows + hessian.outerIndexPtr()[column];
        const int* end = rows + hessian.outerIndexPtr()[column + 1];
        const int* first = std::lower_bound(begin, end, 3 * va);
        if (end - first < 3 || first[0] != 3 * va || first[2] != 3 * va + 2) {
            throw std::logic_error(
                "IPCTKContactEnergy: an active contact pair is outside the prepared Hessian pattern");
        }
        double* values = hessian.valuePtr() + (first - rows);
        for (int r = 0; r < 3; ++r) {
            values[r] += local(3 * a + r, 3 * b + c);
        }
    }
}

} // namespace

struct IPCTKContactEnergy::Impl {
    mutable std::atomic<std::size_t> searches{0};
    ipc::CollisionMesh mesh;
    ipc::BarrierPotential barrier;
    ipc::TightInclusionCCD ccd;
    double dhat;
    double min_distance;
    bool use_area_weighting;
    detail::PairWeights pair_weights;

    Impl(const mesh::TriangleMesh& surface, IPCTKContactOptions o, std::optional<ContactPairWeights> weights)
        : mesh(vertex_rows(surface.positions), unique_edges(surface.topology), face_rows(surface.topology)),
          barrier(o.dhat, 1.0, o.use_physical_barrier), ccd(o.ccd_tolerance, o.ccd_max_iterations), dhat(o.dhat),
          min_distance(o.min_distance), use_area_weighting(o.use_area_weighting),
          pair_weights(std::move(weights), mesh.num_vertices(), mesh.edges().rows(), mesh.faces().rows()) {}

    double multiplier(const ipc::VertexVertexCandidate& p) const {
        return pair_weights.vertex_vertex(p.vertex0_id, p.vertex1_id);
    }
    double multiplier(const ipc::EdgeVertexCandidate& p) const {
        return pair_weights.edge_vertex(p.edge_id, p.vertex_id);
    }
    double multiplier(const ipc::FaceVertexCandidate& p) const {
        return pair_weights.vertex_face(p.vertex_id, p.face_id);
    }
    double multiplier(const ipc::EdgeEdgeCandidate& p) const {
        return pair_weights.edge_edge(p.edge0_id, p.edge1_id);
    }

    ipc::NormalCollisions collisions(const Eigen::MatrixXd& V) const {
        searches.fetch_add(1, std::memory_order_relaxed);
        ipc::NormalCollisions result;
        result.set_use_area_weighting(use_area_weighting);
        ipc::Candidates candidates;
        candidates.build(mesh, V, .5 * (dhat + min_distance));
        // Toolkit reduces primitive areas into shared feature weights. Fix the
        // addition order so equal geometry has equal weights in both evaluations.
        // Distance filtering and the BVH remain parallel; only active primitives
        // participate in the ordered reduction.
        const double cutoff = (dhat + min_distance) * (dhat + min_distance);
        const auto keep_active = [&](auto& primitives) {
            std::vector<char> active(primitives.size());
            tbb::parallel_for(size_t(0), primitives.size(), [&](size_t i) {
                auto& p = primitives[i];
                if constexpr (std::is_same_v<std::decay_t<decltype(p)>, ipc::EdgeEdgeCandidate>) {
                    if (p.edge0_id > p.edge1_id)
                        std::swap(p.edge0_id, p.edge1_id);
                }
                active[i] = p.compute_distance(p.dof(V, mesh.edges(), mesh.faces())) < cutoff;
            });
            size_t n = 0;
            for (size_t i = 0; i < active.size(); ++i)
                if (active[i])
                    primitives[n++] = primitives[i];
            primitives.erase(primitives.begin() + n, primitives.end());
            std::sort(primitives.begin(), primitives.end());
        };
        keep_active(candidates.vv_candidates);
        keep_active(candidates.ev_candidates);
        keep_active(candidates.ee_candidates);
        keep_active(candidates.fv_candidates);
        tbb::task_arena ordered(1);
        const auto build = [&](ipc::NormalCollisions& out, const ipc::Candidates& subset) {
            ordered.execute([&] { out.build(subset, mesh, V, dhat, min_distance); });
        };
        if (!pair_weights.configured()) {
            build(result, candidates);
        } else {
            // Equal-multiplier buckets preserve original primitive provenance through Toolkit's feature reduction.
            std::map<double, ipc::Candidates> buckets;
            const auto add = [&](const auto& list, auto member) {
                for (const auto& p : list) {
                    const double w = multiplier(p);
                    if (w > 0)
                        (buckets[w].*member).push_back(p);
                }
            };
            add(candidates.vv_candidates, &ipc::Candidates::vv_candidates);
            add(candidates.ev_candidates, &ipc::Candidates::ev_candidates);
            add(candidates.ee_candidates, &ipc::Candidates::ee_candidates);
            add(candidates.fv_candidates, &ipc::Candidates::fv_candidates);
            for (const auto& [w, subset] : buckets) {
                ipc::NormalCollisions local;
                local.set_use_area_weighting(use_area_weighting);
                build(local, subset);
                const auto append = [&](auto& to, const auto& from) {
                    for (auto p : from) {
                        p.weight = detail::checked_pair_weight(p.weight * w);
                        to.push_back(std::move(p));
                    }
                };
                append(result.vv_collisions, local.vv_collisions);
                append(result.ev_collisions, local.ev_collisions);
                append(result.ee_collisions, local.ee_collisions);
                append(result.fv_collisions, local.fv_collisions);
            }
            const auto merge = [](auto& list) {
                std::sort(list.begin(), list.end());
                std::size_t count = 0;
                for (const auto& p : list) {
                    if (count && list[count - 1] == p)
                        list[count - 1].weight = detail::checked_pair_weight(list[count - 1].weight + p.weight);
                    else
                        list[count++] = p;
                }
                list.erase(list.begin() + count, list.end());
            };
            merge(result.vv_collisions);
            merge(result.ev_collisions);
            merge(result.ee_collisions);
            merge(result.fv_collisions);
        }
        const auto by_vertices = [this](auto& list) {
            std::stable_sort(list.begin(), list.end(), [this](const auto& p, const auto& q) {
                return p.vertex_ids(mesh.edges(), mesh.faces()) < q.vertex_ids(mesh.edges(), mesh.faces());
            });
        };
        by_vertices(result.vv_collisions);
        by_vertices(result.ev_collisions);
        by_vertices(result.ee_collisions);
        by_vertices(result.fv_collisions);
        return result;
    }

    // The smallest squared distance among the active pairs (+infinity if none).
    double min_squared_distance(const ipc::NormalCollisions& active, const Eigen::MatrixXd& V) const {
        double result = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < active.size(); ++i) {
            result = std::min(result, active[i].compute_distance(V, mesh.edges(), mesh.faces()));
        }
        return result;
    }
};

IPCTKContactEnergy::IPCTKContactEnergy(const mesh::TriangleMesh& surface, IPCTKContactOptions options,
                                       std::optional<ContactPairWeights> pair_weights)
    : DynamicPatternEnergy(checked_num_dofs(surface)), rest_positions_(surface.positions),
      options_(checked_options(options)) {
    impl_ = std::make_unique<const Impl>(surface, options_, std::move(pair_weights));
}

IPCTKContactEnergy::~IPCTKContactEnergy() = default;

std::size_t IPCTKContactEnergy::num_contact_searches() const noexcept {
    return impl_->searches.load(std::memory_order_relaxed);
}

int IPCTKContactEnergy::num_active_pairs(const ConstVecRef& x) const {
    if (x.size() != num_dofs() || !x.allFinite()) {
        throw std::invalid_argument("IPCTKContactEnergy::num_active_pairs requires num_dofs finite entries");
    }
    return static_cast<int>(impl_->collisions(vertex_rows(x)).size());
}

double IPCTKContactEnergy::min_active_distance(const ConstVecRef& x) const {
    if (x.size() != num_dofs() || !x.allFinite()) {
        throw std::invalid_argument("IPCTKContactEnergy::min_active_distance requires num_dofs finite entries");
    }
    const Eigen::MatrixXd V = vertex_rows(x);
    return std::sqrt(impl_->min_squared_distance(impl_->collisions(V), V));
}

ContactSnapshot IPCTKContactEnergy::contact_snapshot(const ConstVecRef& x) const {
    if (x.size() != num_dofs() || !x.allFinite())
        throw std::invalid_argument("IPCTKContactEnergy::contact_snapshot requires num_dofs finite positions");
    const Eigen::MatrixXd V = vertex_rows(x);
    const auto active = impl_->collisions(V);
    const auto count = static_cast<Eigen::Index>(active.size());
    ContactSnapshot result{V, {}, ContactSnapshot::VertexIds(count, 4), Vec(count), Vec(count), Vec(count)};
    result.types.reserve(active.size());
    Eigen::Index row = 0;
    const auto append = [&](const auto& collisions, const char* type) {
        for (const auto& pair : collisions) {
            const auto ids = pair.vertex_ids(impl_->mesh.edges(), impl_->mesh.faces());
            const auto p = pair.dof(V, impl_->mesh.edges(), impl_->mesh.faces());
            result.types.emplace_back(type);
            for (int k = 0; k < 4; ++k)
                result.vertex_ids(row, k) = static_cast<int>(ids[static_cast<std::size_t>(k)]);
            result.distances[row] = std::sqrt(pair.compute_distance(p));
            result.weights[row] = pair.weight;
            result.mollifiers[row] = pair.mollifier(p);
            ++row;
        }
    };
    append(active.vv_collisions, "VV");
    append(active.ev_collisions, "VE");
    append(active.ee_collisions, "EE");
    append(active.fv_collisions, "VF");
    return result;
}

class IPCTKContactEnergy::Evaluation final : public energy::EnergyEvaluation {
  public:
    Evaluation(const IPCTKContactEnergy& model, const ConstVecRef& x)
        : EnergyEvaluation(model, x), impl(*model.impl_), V(vertex_rows(x)) {}

    SpMat pattern() const;
    double assemble(Vec* gradient, SpMat* hessian, bool project) const;

  private:
    const ipc::NormalCollisions& collisions() const {
        if (!active_)
            active_.emplace(impl.collisions(V));
        return *active_;
    }

    energy::EnergyValues values(bool gradient, bool hessian, bool project) const {
        energy::EnergyValues result{0., std::nullopt, std::nullopt};
        if (gradient)
            result.gradient.emplace(num_dofs());
        if (hessian)
            result.hessian = checked_hessian_pattern(pattern(), num_dofs());
        result.value = assemble(gradient ? &*result.gradient : nullptr, hessian ? &*result.hessian : nullptr, project);
        return result;
    }

    energy::EnergyValues compute(bool gradient, bool hessian) override {
        return values(gradient, hessian, false);
    }
    energy::EnergyValues compute_projected() override {
        return values(true, true, true);
    }
    double compute_energy_change_to(energy::EnergyEvaluation& trial, const Vec* increment) override {
        const auto& end = dynamic_cast<const Evaluation&>(trial);
        const auto& a = collisions();
        const auto& b = end.collisions();
        const auto& edges = impl.mesh.edges();
        const auto& faces = impl.mesh.faces();
        energy::detail::CompensatedSum sum;
        // Both lists already have the same vertex ordering as assembly. Newly active
        // and departed features contribute their single endpoint energy.
        const auto merge = [&](const auto& left, const auto& right) {
            size_t i = 0, j = 0;
            while (i < left.size() || j < right.size()) {
                if (j == right.size() ||
                    (i < left.size() && left[i].vertex_ids(edges, faces) < right[j].vertex_ids(edges, faces))) {
                    const auto& p = left[i++];
                    sum.add(-impl.barrier(p, p.dof(V, edges, faces)));
                } else if (i == left.size() || right[j].vertex_ids(edges, faces) < left[i].vertex_ids(edges, faces)) {
                    const auto& p = right[j++];
                    sum.add(impl.barrier(p, p.dof(end.V, edges, faces)));
                } else {
                    const auto& p = left[i++];
                    const auto& q = right[j++];
                    const auto p0 = p.dof(V, edges, faces), p1 = q.dof(end.V, edges, faces);
                    if (!increment || !(p == q)) { // Unrepresentable step or different cached closest feature.
                        sum.add(impl.barrier(q, p1) - impl.barrier(p, p0));
                        continue;
                    }
                    const auto ids = p.vertex_ids(edges, faces);
                    ipc::VectorMax12d dp(p0.size());
                    for (int k = 0; k < p.num_vertices(); ++k)
                        dp.segment<3>(3 * k) = increment->segment<3>(3 * ids[k]);
                    sum.add(detail::barrier_change(p, q, p0, p1, dp, impl.barrier));
                }
            }
        };
        merge(a.vv_collisions, b.vv_collisions);
        merge(a.ev_collisions, b.ev_collisions);
        merge(a.ee_collisions, b.ee_collisions);
        merge(a.fv_collisions, b.fv_collisions);
        return sum.value();
    }
    double feasible_step_impl(const ConstVecRef& dx) const override;

    const Impl& impl;
    const Eigen::MatrixXd V;
    mutable std::optional<ipc::NormalCollisions> active_;
};

std::shared_ptr<energy::EnergyEvaluation> IPCTKContactEnergy::make_evaluation(const ConstVecRef& x) const {
    return std::make_shared<Evaluation>(*this, x);
}

SpMat IPCTKContactEnergy::hessian_pattern_at(const ConstVecRef& x) const {
    return Evaluation(*this, x).pattern();
}

double IPCTKContactEnergy::eval_values(const ConstVecRef& x, Vec* g, SpMat* H) const {
    return Evaluation(*this, x).assemble(g, H, false);
}

SpMat IPCTKContactEnergy::Evaluation::pattern() const {
    const auto& active = collisions();
    std::vector<Triplet> entries;
    for (std::size_t i = 0; i < active.size(); ++i) {
        const auto ids = active[i].vertex_ids(impl.mesh.edges(), impl.mesh.faces());
        const int count = active[i].num_vertices();
        for (int a = 0; a < count; ++a) {
            for (int b = 0; b < count; ++b) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) {
                        entries.emplace_back(3 * ids[static_cast<std::size_t>(a)] + r,
                                             3 * ids[static_cast<std::size_t>(b)] + c, 1.0);
                    }
                }
            }
        }
    }
    SpMat pattern(num_dofs(), num_dofs());
    pattern.setFromTriplets(entries.begin(), entries.end());
    return pattern;
}

double IPCTKContactEnergy::Evaluation::assemble(Vec* gradient, SpMat* hessian, bool project) const {
    const auto& active = collisions();
    const Eigen::MatrixXi& edges = impl.mesh.edges();
    const Eigen::MatrixXi& faces = impl.mesh.faces();
    const ipc::PSDProjectionMethod projection =
        project ? ipc::PSDProjectionMethod::CLAMP : ipc::PSDProjectionMethod::NONE;
    const double min_squared = impl.min_distance * impl.min_distance;

    const std::size_t count = active.size();
    std::vector<double> values(count);
    std::vector<ipc::VectorMax12d> gradients(gradient ? count : 0);
    std::vector<ipc::MatrixMax12d> hessians(hessian ? count : 0);
    tbb::parallel_for(std::size_t{0}, count, [&](std::size_t i) {
        const ipc::NormalCollision& pair = active[i];
        const ipc::VectorMax12d positions = pair.dof(V, edges, faces);
        if (!(pair.compute_distance(positions) > min_squared)) {
            throw std::domain_error("IPCTKContactEnergy: a contact pair is within min_distance");
        }
        values[i] = impl.barrier(pair, positions);
        if (gradient) {
            gradients[i] = impl.barrier.gradient(pair, positions);
        }
        if (hessian) {
            hessians[i] = impl.barrier.hessian(pair, positions, projection);
        }
    });

    // Accumulate in pair order, so the result does not depend on scheduling.
    double value = 0.0;
    if (gradient) {
        gradient->setZero();
    }
    if (hessian) {
        std::fill_n(hessian->valuePtr(), hessian->nonZeros(), 0.0);
    }
    for (std::size_t i = 0; i < count; ++i) {
        const auto ids = active[i].vertex_ids(edges, faces);
        const int n = active[i].num_vertices();
        value += values[i];
        if (gradient) {
            if (!gradients[i].allFinite()) {
                throw std::domain_error("IPCTKContactEnergy: non-finite contact gradient");
            }
            for (int a = 0; a < n; ++a) {
                gradient->segment<3>(3 * ids[static_cast<std::size_t>(a)]) += gradients[i].segment<3>(3 * a);
            }
        }
        if (hessian) {
            if (!hessians[i].allFinite()) {
                throw std::domain_error("IPCTKContactEnergy: non-finite contact Hessian");
            }
            for (int a = 0; a < n; ++a) {
                for (int b = 0; b < n; ++b) {
                    add_block(*hessian, hessians[i], a, b, ids[static_cast<std::size_t>(a)],
                              ids[static_cast<std::size_t>(b)]);
                }
            }
        }
    }
    if (!std::isfinite(value)) {
        throw std::domain_error("IPCTKContactEnergy: non-finite contact energy");
    }
    return value;
}

double IPCTKContactEnergy::Evaluation::feasible_step_impl(const ConstVecRef& dx) const {
    const auto& V0 = V;
    if (!(impl.min_squared_distance(collisions(), V0) > impl.min_distance * impl.min_distance)) {
        throw std::domain_error("IPCTKContactEnergy: a contact pair is within min_distance");
    }
    if (ipc::has_intersections(impl.mesh, V0)) {
        throw std::domain_error("IPCTKContactEnergy: the surface intersects itself");
    }
    const Eigen::MatrixXd V1 = vertex_rows(x_ + dx);
    // Limit the first probe of a very long direction to one activation distance.
    // Use the same endpoints for the BVH and tight-inclusion CCD. Expanding a
    // clear prefix from V0 keeps every reported step certified from time zero.
    const double motion = (V1 - V0).cwiseAbs().maxCoeff();
    const double extent = (V0.colwise().maxCoeff() - V0.colwise().minCoeff()).maxCoeff();
    double horizon = motion > extent ? std::min(1.0, impl.dhat / motion) : 1.0;
    if (!(horizon > 0))
        throw std::domain_error("unrepresentable contact sweep");
    for (;;) {
        const Eigen::MatrixXd end = horizon == 1.0 ? V1 : (V0 + horizon * (V1 - V0)).eval();
        SweptSurfaceCCD sweep(impl.mesh, impl.pair_weights, V0, end, impl.ccd, impl.min_distance);
        ipc::Candidates remaining;
        remaining.build(impl.mesh, V0, end, 0.5 * impl.min_distance, &sweep);
        // IPC remaps isolated vertices and codimension edges to original IDs
        // after traversal. Consume those pairs only after the remapping.
        for (const auto& p : remaining.vv_candidates)
            if (impl.multiplier(p) > 0)
                sweep.visit(p);
        for (const auto& p : remaining.ev_candidates)
            if (impl.multiplier(p) > 0)
                sweep.visit(p);
        const double step = sweep.earliest();
        if (step < 1.0 || horizon == 1.0)
            return horizon * step;
        horizon = std::min(1.0, 2.0 * horizon);
    }
}

} // namespace litepgo::contact
