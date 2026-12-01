#pragma once
#include <cmath>

namespace litepgo::energy::detail {
// Neumaier summation retains small terms even when larger terms later cancel.
class CompensatedSum {
  public:
    void add(double term) {
        const double next = sum_ + term;
        correction_ += std::abs(sum_) >= std::abs(term) ? (sum_ - next) + term : (term - next) + sum_;
        sum_ = next;
    }
    double value() const {
        return sum_ + correction_;
    }

  private:
    double sum_ = 0.;
    double correction_ = 0.;
};
} // namespace litepgo::energy::detail
