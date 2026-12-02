#include "litepgo/energy/scalar/mesh_energy.hpp"
#include "litepgo/common/busy_scope.hpp"
#include "litepgo/energy/scalar/detail/compensated_sum.hpp"
#include "litepgo/energy/scalar/nonfinite_energy.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>

namespace litepgo::energy {
namespace {
void project_local_hessian(Eigen::Ref<BatchMatrix> hessian) {
    if (hessian.rows() == 0)
        return;
    const Eigen::MatrixXd symmetric = 0.5 * hessian + 0.5 * hessian.transpose();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(symmetric);
    if (solver.info() != Eigen::Success)
        throw std::domain_error("MeshEnergy: local Hessian eigendecomposition failed");
    hessian =
        solver.eigenvectors() * solver.eigenvalues().cwiseMax(0.0).asDiagonal() * solver.eigenvectors().transpose();
    if (!hessian.allFinite())
        throw std::domain_error("MeshEnergy: non-finite projected Hessian");
}
} // namespace

MeshEnergy::MeshEnergy(dof::EnergyAssembler assembler, int batch_size)
    : FixedPatternEnergy(assembler.hessian_pattern()), assembler_(std::move(assembler)) {
    if (batch_size <= 0)
        throw std::invalid_argument("MeshEnergy: invalid batch size");
    std::map<int, std::vector<int>> groups;
    for (int e = 0; e < assembler_.num_elements(); ++e)
        groups[static_cast<int>(assembler_.dof_indices(e).size())].push_back(e);
    for (const auto& [size, ids] : groups)
        for (std::size_t begin = 0; begin < ids.size(); begin += batch_size)
            batches_.push_back({.ids = {ids.begin() + begin, ids.begin() + std::min(ids.size(), begin + batch_size)}});
    views_.resize(assembler_.num_elements());
}
void MeshEnergy::gather(const std::vector<int>& ids, const ConstVecRef& x, BatchMatrix& result) const {
    result.resize(ids.size(), assembler_.dof_indices(ids.front()).size());
    for (std::size_t b = 0; b < ids.size(); ++b)
        result.row(b) = x(assembler_.dof_indices(ids[b])).transpose();
}
class MeshEnergy::Evaluation final : public EnergyEvaluation {
  public:
    Evaluation(const MeshEnergy& model, const ConstVecRef& x) : EnergyEvaluation(model, x), model_(model) {}

  private:
    EnergyValues compute(bool gradient, bool hessian) override {
        return assemble(gradient, hessian, false);
    }
    EnergyValues compute_projected() override {
        return assemble(true, true, true);
    }
    EnergyValues assemble(bool gradient, bool hessian, bool project) {
        std::vector<double> values;
        auto result = model_.assemble_sparse(
            x_, gradient, hessian, [&](Vec* g, SpMat* H) { return model_.assemble_values(x_, g, H, project, values); });
        // Keep the elements corresponding to the first published scalar value.
        if (element_values_.empty())
            element_values_ = std::move(values);
        return result;
    }
    double compute_energy_change_to(EnergyEvaluation& trial, const Vec* increment) override {
        const auto& end = dynamic_cast<const Evaluation&>(trial);
        if (increment && model_.supports_energy_change_batch())
            return model_.assemble_energy_change(x_, end.x_, *increment);
        detail::CompensatedSum delta;
        for (size_t e = 0; e < end.element_values_.size(); ++e)
            delta.add(end.element_values_[e] - element_values_[e]);
        return delta.value();
    }
    const MeshEnergy& model_;
    std::vector<double> element_values_;
};
std::shared_ptr<EnergyEvaluation> MeshEnergy::make_evaluation(const ConstVecRef& x) const {
    return std::make_shared<Evaluation>(*this, x);
}
double MeshEnergy::eval_values(const ConstVecRef& x, Vec* g, SpMat* H) const {
    std::vector<double> values;
    return assemble_values(x, g, H, false, values);
}
double MeshEnergy::assemble_values(const ConstVecRef& x, Vec* gradient, SpMat* hessian, bool project,
                                   std::vector<double>& element_values) const {
    element_values.resize(assembler_.num_elements());
    ::litepgo::detail::BusyScope scope(busy_, "MeshEnergy");
    tbb::parallel_for(std::size_t(0), batches_.size(), [&](std::size_t k) {
        auto& data = batches_[k];
        const auto& ids = data.ids;
        gather(ids, x, data.inputs);
        const auto& inputs = data.inputs;
        const Eigen::Index count = inputs.rows(), n = inputs.cols();
        auto& g = data.gradient;
        auto& H = data.hessian;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        if (gradient)
            g.setConstant(count, n, nan);
        if (hessian)
            H.setConstant(count * n, n, nan);
        const Vec values = eval_batch(ids, inputs, gradient ? &g : nullptr, hessian ? &H : nullptr);
        if (values.size() != count || (gradient && (g.rows() != count || g.cols() != n || !g.allFinite())) ||
            (hessian && (H.rows() != count * n || H.cols() != n || !H.allFinite())))
            throw std::logic_error("MeshEnergy: invalid batch outputs");
        if (!values.allFinite())
            throw NonfiniteEnergy{};
        for (Eigen::Index b = 0; b < count; ++b) {
            const int e = ids[b];
            element_values[e] = values[b];
            if (hessian && project)
                project_local_hessian(H.middleRows(b * n, n));
            if (gradient || hessian) {
                views_[e] = dof::EnergyAssembler::ElementView(detail::element_vector(gradient ? &g : nullptr, b),
                                                              detail::element_matrix(hessian ? &H : nullptr, b, n));
            }
        }
    });
    assembler_.assemble(views_, gradient, hessian);
    const double value = std::accumulate(element_values.begin(), element_values.end(), 0.);
    if (!std::isfinite(value))
        throw NonfiniteEnergy{};
    return value;
}
double MeshEnergy::assemble_energy_change(const ConstVecRef& x0, const ConstVecRef& x1, const ConstVecRef& dx) const {
    std::vector<double> element_changes(assembler_.num_elements());
    ::litepgo::detail::BusyScope scope(busy_, "MeshEnergy");
    tbb::parallel_for(std::size_t(0), batches_.size(), [&](std::size_t k) {
        auto& data = batches_[k];
        const auto& ids = data.ids;
        const Eigen::Index count = static_cast<Eigen::Index>(ids.size());
        gather(ids, x0, data.inputs);
        gather(ids, x1, data.end_inputs);
        gather(ids, dx, data.delta);
        const Vec changes = eval_energy_change_batch(ids, data.inputs, data.end_inputs, data.delta);
        if (changes.size() != count)
            throw std::logic_error("MeshEnergy: invalid batch energy changes");
        if (!changes.allFinite())
            throw NonfiniteEnergy{};
        for (Eigen::Index b = 0; b < count; ++b)
            element_changes[ids[b]] = changes[b];
    });
    detail::CompensatedSum sum;
    for (double change : element_changes)
        sum.add(change);
    return sum.value();
}
double MeshEnergy::feasible_step(const ConstVecRef& x, const ConstVecRef& dx) const {
    ::litepgo::detail::BusyScope scope(busy_, "MeshEnergy");
    return tbb::parallel_reduce(
        tbb::blocked_range<std::size_t>(0, batches_.size()), 1.,
        [&](const auto& range, double bound) {
            for (auto k = range.begin(); k < range.end(); ++k) {
                auto& data = batches_[k];
                const auto& ids = data.ids;
                gather(ids, x, data.inputs);
                gather(ids, dx, data.delta);
                const Vec steps = eval_feasible_step_batch(ids, data.inputs, data.delta);
                if (steps.size() != static_cast<Eigen::Index>(ids.size()) || !steps.allFinite() ||
                    (steps.array() < 0).any() || (steps.array() > 1).any())
                    throw std::logic_error("MeshEnergy: invalid batch steps");
                bound = std::min(bound, steps.minCoeff());
            }
            return bound;
        },
        [](double a, double b) { return std::min(a, b); });
}
} // namespace litepgo::energy
