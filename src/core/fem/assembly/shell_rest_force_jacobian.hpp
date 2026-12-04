#pragma once

#include "litepgo/common/types.hpp"
#include "litepgo/dof/stencil_dof_map.hpp"
#include "litepgo/fem/kinematics/triangle_mid_edge_kinematics.hpp"
#include "litepgo/fem/material/shell/shell_material_batch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <memory>
#include <stdexcept>
#include <tbb/enumerable_thread_specific.h>
#include <tbb/parallel_for.h>
#include <vector>

namespace litepgo::fem {

// Assemble C = d(grad_u E_shell) / d(x_rest) at fixed current positions x_current.
// Each face is evaluated as a stress-free mid-edge shell whose natural forms and area
// come from rest_positions, differentiated with respect to rest_positions at fixed current_positions.
inline SpMat assemble_shell_rest_force_jacobian(std::shared_ptr<const ShellBatchMaterial> material,
                                                const dof::StencilDofMap& displacement_map,
                                                const Eigen::Ref<const Vec>& rest_positions,
                                                const Eigen::Ref<const Vec>& current_positions,
                                                const std::vector<std::array<int, 3>>& opposite_rows,
                                                const std::vector<double>& thickness,
                                                const std::vector<Vec>& theta,
                                                int batch_size = 256) {
    if (!material || material->num_parameters() < 0)
        throw std::invalid_argument("assemble_shell_rest_force_jacobian: invalid material");
    if (batch_size <= 0)
        throw std::invalid_argument("assemble_shell_rest_force_jacobian: batch_size must be positive");
    const auto count = static_cast<std::size_t>(displacement_map.num_elements());
    const int num_dofs = displacement_map.num_dofs();
    if (displacement_map.dofs_per_vertex() != 3 || rest_positions.size() != num_dofs ||
        current_positions.size() != num_dofs || !rest_positions.allFinite() || !current_positions.allFinite() ||
        opposite_rows.size() != count || thickness.size() != count || theta.size() != count)
        throw std::invalid_argument("assemble_shell_rest_force_jacobian: incompatible map or face inputs");

    const int num_params = material->num_parameters();
    std::map<int, std::vector<int>> groups;
    for (int e = 0; e < displacement_map.num_elements(); ++e) {
        const auto idx = static_cast<std::size_t>(e);
        if (!std::isfinite(thickness[idx]) || thickness[idx] <= 0.0)
            throw std::invalid_argument("assemble_shell_rest_force_jacobian: thickness must be positive and finite");
        if (theta[idx].size() != num_params || !theta[idx].allFinite())
            throw std::invalid_argument("assemble_shell_rest_force_jacobian: invalid material parameters");
        groups[static_cast<int>(displacement_map.dof_indices(e).size())].push_back(e);
    }

    struct Chunk {
        std::vector<int> ids;
        int ndof = 0;
        std::size_t offset = 0;
    };
    std::vector<Chunk> chunks;
    std::size_t total_triplets = 0;
    for (const auto& [ndof, ids] : groups) {
        const auto block_size = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ndof);
        for (std::size_t begin = 0; begin < ids.size(); begin += static_cast<std::size_t>(batch_size)) {
            const auto end = std::min(ids.size(), begin + static_cast<std::size_t>(batch_size));
            const auto cnt = end - begin;
            if (block_size > 0 && cnt > (std::numeric_limits<std::size_t>::max() - total_triplets) / block_size)
                throw std::overflow_error("assemble_shell_rest_force_jacobian: triplet count overflow");
            chunks.push_back(Chunk{std::vector<int>(ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                                    ids.begin() + static_cast<std::ptrdiff_t>(end)),
                                   ndof, total_triplets});
            total_triplets += cnt * block_size;
        }
    }

    std::vector<Triplet> triplets(total_triplets);
    tbb::parallel_for(std::size_t{0}, chunks.size(), [&](std::size_t c_idx) {
        const auto& chunk = chunks[c_idx];
        const Eigen::Index cnt = static_cast<Eigen::Index>(chunk.ids.size());
        const int ndof = chunk.ndof;
        const std::size_t block_size = static_cast<std::size_t>(ndof) * static_cast<std::size_t>(ndof);

        ShellMaterialBatch batch = detail::make_shell_batch(cnt, num_params);
        std::vector<Eigen::MatrixXd> Gr(static_cast<std::size_t>(cnt));
        std::vector<Eigen::MatrixXd> Gc(static_cast<std::size_t>(cnt));

        for (Eigen::Index b = 0; b < cnt; ++b) {
            const int e = chunk.ids[static_cast<std::size_t>(b)];
            const auto idx = static_cast<std::size_t>(e);
            const auto rest_kin = eval_triangle_mid_edge_kinematics(
                displacement_map.gather(e, rest_positions), opposite_rows[idx], &Gr[static_cast<std::size_t>(b)]);
            const auto curr_kin = eval_triangle_mid_edge_kinematics(
                displacement_map.gather(e, current_positions), opposite_rows[idx], &Gc[static_cast<std::size_t>(b)]);
            batch.ab.col(b) = pack_shell_forms(curr_kin.a, curr_kin.b);
            batch.ab_bar.col(b) = pack_shell_forms(rest_kin.a, rest_kin.b);
            batch.thickness[b] = thickness[idx];
            batch.theta.col(b) = theta[idx];
        }

        Eigen::Matrix<double, 6, Eigen::Dynamic> dW_dab;
        Eigen::Matrix<double, 36, Eigen::Dynamic> d2W_dab_dabarbbar;
        ShellMaterialBatchOutputs out{nullptr, &dW_dab, nullptr, nullptr, &d2W_dab_dabarbbar};
        material->eval(batch, out);
        detail::check_shell_batch_outputs(out, cnt, num_params);

        for (Eigen::Index b = 0; b < cnt; ++b) {
            const int e = chunk.ids[static_cast<std::size_t>(b)];
            const double a11 = batch.ab_bar(0, b);
            const double a12 = batch.ab_bar(1, b);
            const double a22 = batch.ab_bar(2, b);
            const double det_a = a11 * a22 - a12 * a12;
            if (!std::isfinite(det_a) || det_a <= 0.0)
                throw std::domain_error("assemble_shell_rest_force_jacobian: degenerate rest metric");
            const double area = 0.5 * std::sqrt(det_a);
            Eigen::Matrix<double, 6, 1> darea = Eigen::Matrix<double, 6, 1>::Zero();
            const double inv_8area = 1.0 / (8.0 * area);
            darea[0] = a22 * inv_8area;
            darea[1] = -2.0 * a12 * inv_8area;
            darea[2] = a11 * inv_8area;

            Eigen::Matrix<double, 6, 6> mixed = area * d2W_dab_dabarbbar.col(b).reshaped(6, 6);
            mixed.noalias() += dW_dab.col(b) * darea.transpose();
            const Eigen::MatrixXd block =
                Gc[static_cast<std::size_t>(b)].transpose() * mixed * Gr[static_cast<std::size_t>(b)];
            if (!block.allFinite())
                throw std::domain_error("assemble_shell_rest_force_jacobian: non-finite element Jacobian");

            const auto dofs = displacement_map.dof_indices(e);
            std::size_t dst = chunk.offset + static_cast<std::size_t>(b) * block_size;
            for (int col = 0; col < ndof; ++col) {
                const int col_dof = dofs[static_cast<std::size_t>(col)];
                for (int row = 0; row < ndof; ++row) {
                    triplets[dst++] = Triplet(dofs[static_cast<std::size_t>(row)], col_dof, block(row, col));
                }
            }
        }
    });

    SpMat C(num_dofs, num_dofs);
    C.setFromTriplets(triplets.begin(), triplets.end());
    C.makeCompressed();
    return C;
}

// Assemble g_rest = d(E_shell) / d(x_rest) at fixed current positions x_current.
// Each face contributes Gr^T (area * dW_dabarbbar + W * darea_dabarbbar).
inline Vec assemble_shell_rest_energy_gradient(std::shared_ptr<const ShellBatchMaterial> material,
                                               const dof::StencilDofMap& displacement_map,
                                               const Eigen::Ref<const Vec>& rest_positions,
                                               const Eigen::Ref<const Vec>& current_positions,
                                               const std::vector<std::array<int, 3>>& opposite_rows,
                                               const std::vector<double>& thickness,
                                               const std::vector<Vec>& theta,
                                               int batch_size = 256) {
    if (!material || material->num_parameters() < 0)
        throw std::invalid_argument("assemble_shell_rest_energy_gradient: invalid material");
    if (batch_size <= 0)
        throw std::invalid_argument("assemble_shell_rest_energy_gradient: batch_size must be positive");
    const auto count = static_cast<std::size_t>(displacement_map.num_elements());
    const int num_dofs = displacement_map.num_dofs();
    if (displacement_map.dofs_per_vertex() != 3 || rest_positions.size() != num_dofs ||
        current_positions.size() != num_dofs || !rest_positions.allFinite() || !current_positions.allFinite() ||
        opposite_rows.size() != count || thickness.size() != count || theta.size() != count)
        throw std::invalid_argument("assemble_shell_rest_energy_gradient: incompatible map or face inputs");

    const int num_params = material->num_parameters();
    std::map<int, std::vector<int>> groups;
    for (int e = 0; e < displacement_map.num_elements(); ++e) {
        const auto idx = static_cast<std::size_t>(e);
        if (!std::isfinite(thickness[idx]) || thickness[idx] <= 0.0)
            throw std::invalid_argument("assemble_shell_rest_energy_gradient: thickness must be positive and finite");
        if (theta[idx].size() != num_params || !theta[idx].allFinite())
            throw std::invalid_argument("assemble_shell_rest_energy_gradient: invalid material parameters");
        groups[static_cast<int>(displacement_map.dof_indices(e).size())].push_back(e);
    }

    std::vector<std::vector<int>> chunks;
    for (const auto& [ndof, ids] : groups) {
        (void)ndof;
        for (std::size_t begin = 0; begin < ids.size(); begin += static_cast<std::size_t>(batch_size)) {
            const auto end = std::min(ids.size(), begin + static_cast<std::size_t>(batch_size));
            chunks.emplace_back(ids.begin() + static_cast<std::ptrdiff_t>(begin),
                                ids.begin() + static_cast<std::ptrdiff_t>(end));
        }
    }

    tbb::enumerable_thread_specific<Vec> tls_grad([num_dofs]() { return Vec::Zero(num_dofs); });
    tbb::parallel_for(std::size_t{0}, chunks.size(), [&](std::size_t c_idx) {
        const auto& ids = chunks[c_idx];
        const Eigen::Index cnt = static_cast<Eigen::Index>(ids.size());
        ShellMaterialBatch batch = detail::make_shell_batch(cnt, num_params);
        std::vector<Eigen::MatrixXd> Gr(static_cast<std::size_t>(cnt));

        for (Eigen::Index b = 0; b < cnt; ++b) {
            const int e = ids[static_cast<std::size_t>(b)];
            const auto idx = static_cast<std::size_t>(e);
            const auto rest_kin = eval_triangle_mid_edge_kinematics(
                displacement_map.gather(e, rest_positions), opposite_rows[idx], &Gr[static_cast<std::size_t>(b)]);
            const auto curr_kin = eval_triangle_mid_edge_kinematics(
                displacement_map.gather(e, current_positions), opposite_rows[idx]);
            batch.ab.col(b) = pack_shell_forms(curr_kin.a, curr_kin.b);
            batch.ab_bar.col(b) = pack_shell_forms(rest_kin.a, rest_kin.b);
            batch.thickness[b] = thickness[idx];
            batch.theta.col(b) = theta[idx];
        }

        Vec W;
        Eigen::Matrix<double, 6, Eigen::Dynamic> dW_dabarbbar;
        ShellMaterialBatchOutputs out{&W, nullptr, nullptr, nullptr, nullptr, &dW_dabarbbar};
        material->eval(batch, out);
        detail::check_shell_batch_outputs(out, cnt, num_params);

        Vec& local = tls_grad.local();
        for (Eigen::Index b = 0; b < cnt; ++b) {
            const int e = ids[static_cast<std::size_t>(b)];
            const double a11 = batch.ab_bar(0, b);
            const double a12 = batch.ab_bar(1, b);
            const double a22 = batch.ab_bar(2, b);
            const double det_a = a11 * a22 - a12 * a12;
            if (!std::isfinite(det_a) || det_a <= 0.0)
                throw std::domain_error("assemble_shell_rest_energy_gradient: degenerate rest metric");
            const double area = 0.5 * std::sqrt(det_a);
            Eigen::Matrix<double, 6, 1> darea = Eigen::Matrix<double, 6, 1>::Zero();
            const double inv_8area = 1.0 / (8.0 * area);
            darea[0] = a22 * inv_8area;
            darea[1] = -2.0 * a12 * inv_8area;
            darea[2] = a11 * inv_8area;

            const Eigen::Matrix<double, 6, 1> form_grad = area * dW_dabarbbar.col(b) + W[b] * darea;
            const Vec elem_grad = Gr[static_cast<std::size_t>(b)].transpose() * form_grad;
            if (!elem_grad.allFinite())
                throw std::domain_error("assemble_shell_rest_energy_gradient: non-finite element gradient");

            const auto dofs = displacement_map.dof_indices(e);
            for (Eigen::Index row = 0; row < elem_grad.size(); ++row)
                local[dofs[static_cast<std::size_t>(row)]] += elem_grad[row];
        }
    });

    Vec grad = Vec::Zero(num_dofs);
    for (const auto& local : tls_grad)
        grad += local;
    return grad;
}

} // namespace litepgo::fem
