#pragma once

#include "litepgo/common/types.hpp"

namespace litepgo::energy {

// Each element vector occupies one contiguous row. Element matrices stack their rows.
using BatchMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

namespace detail {

// Empty blocks retain their shape but have no storage to offset.
template <class Matrix>
auto element_data(Matrix& batch, Eigen::Index element, Eigen::Index rows) {
    static_assert(Matrix::IsRowMajor);
    return batch.size() ? batch.data() + element * rows * batch.outerStride() : nullptr;
}

inline Eigen::Map<const Vec> element_vector(const BatchMatrix* batch, Eigen::Index element) {
    if (!batch)
        return {nullptr, 0};
    return {element_data(*batch, element, 1), batch->cols()};
}

inline Eigen::Map<const BatchMatrix> element_matrix(const BatchMatrix* batch, Eigen::Index element, Eigen::Index rows) {
    if (!batch)
        return {nullptr, 0, 0};
    return {element_data(*batch, element, rows), rows, batch->cols()};
}

} // namespace detail
} // namespace litepgo::energy
