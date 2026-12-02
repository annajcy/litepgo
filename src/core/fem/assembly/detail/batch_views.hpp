#pragma once
#include "litepgo/energy/batch_matrix.hpp"
#include <optional>

namespace litepgo::fem::detail {
// Batch rows hold vectors; consecutive groups of rows hold matrices.
inline std::optional<StridedVecRef> batch_vector_view(energy::BatchMatrix* output, Eigen::Index batch) {
    if (!output)
        return std::nullopt;
    return StridedVecRef(Eigen::Map<Vec>(energy::detail::element_data(*output, batch, 1), output->cols()));
}
inline std::optional<StridedMatRef> batch_matrix_view(energy::BatchMatrix* output, Eigen::Index batch,
                                                      Eigen::Index rows) {
    if (!output)
        return std::nullopt;
    Eigen::Map<Eigen::MatrixXd, 0, Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>> block(
        energy::detail::element_data(*output, batch, rows), rows, output->cols(),
        Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic>(output->innerStride(), output->outerStride()));
    return StridedMatRef(block);
}
} // namespace litepgo::fem::detail
