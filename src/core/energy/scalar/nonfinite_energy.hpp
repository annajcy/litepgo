#pragma once

#include <stdexcept>

namespace litepgo::energy {
class NonfiniteEnergy : public std::logic_error {
  public:
    NonfiniteEnergy() : std::logic_error("Energy: values must be finite") {}
};
} // namespace litepgo::energy
