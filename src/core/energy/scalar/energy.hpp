#pragma once
#include "litepgo/common/types.hpp"
#include <memory>
#include <optional>
namespace litepgo::energy {
namespace detail {
struct EvaluationAccess;
}
class Energy;
struct EnergyValues {
    double value;
    std::optional<Vec> gradient;
    std::optional<SpMat> hessian;
};
// Owns its input snapshot and borrows its model. Not concurrently callable.
class EnergyEvaluation {
  public:
    virtual ~EnergyEvaluation() = default;
    EnergyEvaluation(const EnergyEvaluation&) = delete;
    EnergyEvaluation& operator=(const EnergyEvaluation&) = delete;
    double value();
    // Signed change from this evaluation to trial, both from the same model.
    double energy_change_to(EnergyEvaluation& trial);
    Vec gradient();
    SpMat hessian();
    SpMat projected_hessian();
    double max_feasible_step(const ConstVecRef& direction) const;
    int num_dofs() const noexcept;

  protected:
    EnergyEvaluation(const Energy& energy, const ConstVecRef& x);
    virtual EnergyValues compute(bool gradient, bool hessian);
    virtual EnergyValues compute_projected();
    virtual double compute_energy_change_to(EnergyEvaluation& trial);
    // Compositions supply the mapped increment before rounding the endpoints.
    virtual double compute_incremental_change(EnergyEvaluation& trial, const Vec& increment);
    virtual double feasible_step_impl(const ConstVecRef& direction) const;
    const Energy& energy_;
    const Vec x_;

  private:
    friend class Energy;
    friend struct detail::EvaluationAccess;
    double change_with_increment(EnergyEvaluation& trial, const Vec& increment);
    void save(EnergyValues result, bool gradient, bool hessian, bool projected);
    std::optional<double> value_;
    std::optional<Vec> gradient_;
    std::optional<SpMat> hessian_, projected_;
};
// Evaluations borrow this model, which must outlive them and remain unchanged.
class Energy {
  public:
    virtual ~Energy() = default;
    Energy(const Energy&) = delete;
    Energy& operator=(const Energy&) = delete;
    int num_dofs() const noexcept {
        return num_dofs_;
    }
    std::shared_ptr<EnergyEvaluation> evaluate(const ConstVecRef& x) const;

  protected:
    explicit Energy(int num_dofs);
    virtual std::shared_ptr<EnergyEvaluation> make_evaluation(const ConstVecRef& x) const;
    virtual EnergyValues eval_impl(const ConstVecRef& x, bool gradient, bool hessian) const;
    virtual EnergyValues eval_projected_values(const ConstVecRef& x, EnergyEvaluation& exact) const;
    virtual double feasible_step(const ConstVecRef& x, const ConstVecRef& dx) const;

  private:
    friend class EnergyEvaluation;
    int num_dofs_;
};
// Spectral PSD projection; may produce a dense sparsity pattern.
SpMat project_hessian(const SpMat& hessian);
} // namespace litepgo::energy
