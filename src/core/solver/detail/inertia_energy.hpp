#pragma once

#include "litepgo/energy/scalar/energy.hpp"

namespace litepgo::solver::detail {

// Prepare the fixed mass once and share its scaled Hessian across steps of equal duration.
SpMat checked_inertia_mass(SpMat mass);
std::shared_ptr<const SpMat> scaled_inertia_mass(const SpMat& mass, double dt);

// One implicit Euler step in generalized displacement coordinates. The caller
// supplies an assembled positive-semidefinite mass with both triangles stored.
class InertiaEnergy final : public energy::Energy {
  public:
    InertiaEnergy(SpMat mass, const ConstVecRef& u_n, const ConstVecRef& v_n, double dt);

    InertiaEnergy(std::shared_ptr<const SpMat> scaled_mass, const ConstVecRef& u_n, const ConstVecRef& v_n, double dt);

  private:
    energy::EnergyValues eval_impl(const ConstVecRef& u, bool gradient, bool hessian) const override;
    energy::EnergyValues eval_projected_values(const ConstVecRef& u, energy::EnergyEvaluation& exact) const override;
    std::shared_ptr<const SpMat> hessian_;
    Vec u_n_, dt_v_n_;
};

} // namespace litepgo::solver::detail
