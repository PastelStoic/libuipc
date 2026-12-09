/*
 * NVIDIA contributions: assembly and energy launches on the provided streams.
 *
 * The NVIDIA notice applies to the contributions described above, not to the
 * pre-existing libuipc or other contributors' code.
 */

/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <finite_element/finite_element_constraint.h>
#include <uipc/builtin/attribute_name.h>

namespace uipc::backend::cuda
{
namespace
{
    // The spring's stretch: x - aim, or, when the vertex has a direction n
    // (aim_direction, nonzero), only its part along n while x is behind the
    // plane through the aim square to n (a one-sided wall the vertex may
    // leave freely along n), else nothing. n_out: the unit direction (zero
    // for a plain spring).
    __device__ inline Vector3 soft_position_stretch(const Vector3& dx,
                                                    const Vector3& dir,
                                                    Vector3&       n_out)
    {
        Float nn = dir.squaredNorm();
        if(nn <= 0.0)
        {
            n_out = Vector3::Zero();
            return dx;
        }
        n_out   = dir / sqrt(nn);
        Float d = dx.dot(n_out);
        return d < 0.0 ? Vector3(d * n_out) : Vector3(Vector3::Zero());
    }

    __global__ void SoftPositionConstraint_do_compute_energy_kernel(
        Float                           substep_ratio,
        cuda_tool::BufferView<IndexT>   indices,
        cuda_tool::CBufferView<Vector3> xs,
        cuda_tool::CBufferView<Vector3> x_prevs,
        cuda_tool::BufferView<Vector3>  aim_positions,
        cuda_tool::BufferView<Vector3>  aim_directions,
        cuda_tool::BufferView<Float>    strength_ratio,
        cuda_tool::CBufferView<Float>   masses,
        cuda_tool::BufferView<Float>    energies,
        cuda_tool::CBufferView<IndexT>  is_fixed,
        int                             n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        auto  i = indices(I);
        auto& E = energies(I);

        if(is_fixed(i))
        {
            E = 0.0;
        }
        else
        {
            Vector3 x      = xs(i);
            Vector3 x_prev = x_prevs(i);
            Vector3 aim_x  = lerp(x_prev, aim_positions(I), substep_ratio);
            Float   m      = masses(i);
            Float   s      = strength_ratio(I);
            Vector3 n;
            Vector3 dx = soft_position_stretch(x - aim_x, aim_directions(I), n);

            E = 0.5 * s * m * dx.dot(dx);
        }
    }

    __global__ void SoftPositionConstraint_do_compute_gradient_hessian_k1_kernel(
        Float                                  substep_ratio,
        cuda_tool::BufferView<IndexT>          indices,
        cuda_tool::CBufferView<Vector3>        xs,
        cuda_tool::CBufferView<Vector3>        x_prevs,
        cuda_tool::BufferView<Vector3>         aim_positions,
        cuda_tool::BufferView<Vector3>         aim_directions,
        cuda_tool::BufferView<Float>           strength_ratio,
        cuda_tool::CBufferView<Float>          masses,
        cuda_tool::DoubletVectorView<Float, 3> gradients,
        cuda_tool::CBufferView<IndexT>         is_fixed,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        auto    i = indices(I);
        Vector3 G;
        if(is_fixed(i))
        {
            G = Vector3::Zero();
        }
        else
        {
            Vector3 x      = xs(i);
            Vector3 x_prev = x_prevs(i);
            Vector3 aim_x  = lerp(x_prev, aim_positions(I), substep_ratio);
            Float   m      = masses(i);
            Float   s      = strength_ratio(I);
            Vector3 n;
            Vector3 dx = soft_position_stretch(x - aim_x, aim_directions(I), n);

            G = s * m * dx;
        }

        gradients(I).write(i, G);
    }

    __global__ void SoftPositionConstraint_do_compute_gradient_hessian_k2_kernel(
        Float                                  substep_ratio,
        cuda_tool::BufferView<IndexT>          indices,
        cuda_tool::CBufferView<Vector3>        xs,
        cuda_tool::CBufferView<Vector3>        x_prevs,
        cuda_tool::BufferView<Vector3>         aim_positions,
        cuda_tool::BufferView<Vector3>         aim_directions,
        cuda_tool::BufferView<Float>           strength_ratio,
        cuda_tool::CBufferView<Float>          masses,
        cuda_tool::TripletMatrixView<Float, 3> hessians,
        cuda_tool::CBufferView<IndexT>         is_fixed,
        int                                    n)
    {
        int I = blockIdx.x * blockDim.x + threadIdx.x;
        if(I >= n)
            return;
        auto i = indices(I);

        Matrix3x3 H;
        if(is_fixed(i))
        {
            H = Matrix3x3::Zero();
        }
        else
        {
            Float   m      = masses(i);
            Float   s      = strength_ratio(I);
            Vector3 aim_x  = lerp(x_prevs(i), aim_positions(I), substep_ratio);
            Vector3 n;
            Vector3 dx = soft_position_stretch(xs(i) - aim_x, aim_directions(I), n);
            if(n.squaredNorm() == 0.0)
                H = s * m * Matrix3x3::Identity();
            else if(dx.squaredNorm() > 0.0)
                H = s * m * n * n.transpose();
            else
                H = Matrix3x3::Zero();
        }
        hessians(I).write(i, i, H);
    }
}  // namespace

class SoftPositionConstraint final : public FiniteElementConstraint
{
    static constexpr U64 SoftPositionConstraintUID = 14ull;

  public:
    using FiniteElementConstraint::FiniteElementConstraint;

    vector<IndexT>  h_constrained_vertices;
    vector<Vector3> h_aim_positions;
    vector<Vector3> h_aim_directions;
    vector<Float>   h_strength_ratios;

    cuda_tool::DeviceBuffer<IndexT>  constrained_vertices;
    cuda_tool::DeviceBuffer<Vector3> aim_positions;
    cuda_tool::DeviceBuffer<Vector3> aim_directions;
    cuda_tool::DeviceBuffer<Float>   strength_ratios;

    void do_build(BuildInfo& info) override {}

    U64 get_uid() const noexcept override { return SoftPositionConstraintUID; }

    void do_init(FiniteElementAnimator::FilteredInfo& info) override
    {
        do_step(info);  // do the same thing as do_step
    }

    void do_step(FiniteElementAnimator::FilteredInfo& info) override
    {
        using ForEachInfo = FiniteElementMethod::ForEachInfo;

        auto geo_slots = world().scene().geometries();

        // clear
        h_constrained_vertices.clear();
        h_aim_positions.clear();
        h_aim_directions.clear();
        h_strength_ratios.clear();

        IndexT current_vertex_offset = 0;
        // (each geometry's optional "aim_direction": a one-sided wall)
        span<const Vector3> current_directions;
        info.for_each(
            geo_slots,
            [&](geometry::SimplicialComplex& sc)
            {
                auto vertex_offset =
                    sc.meta().find<IndexT>(builtin::backend_fem_vertex_offset);
                current_vertex_offset = vertex_offset->view().front();

                auto is_constrained = sc.vertices().find<IndexT>(builtin::is_constrained);
                auto aim_pos = sc.vertices().find<Vector3>(builtin::aim_position);
                auto strength_ratio = sc.vertices().find<Float>("strength_ratio");
                auto aim_dir = sc.vertices().find<Vector3>("aim_direction");
                current_directions =
                    aim_dir ? aim_dir->view() : span<const Vector3>{};

                return zip(is_constrained->view(),
                           aim_pos->view(),
                           strength_ratio->view());
            },
            [&](const ForEachInfo& I, auto&& values)
            {
                auto vI = I.local_index() + current_vertex_offset;

                auto&& [is_constrained, aim_pos, strength] = values;

                if(is_constrained)
                {
                    h_constrained_vertices.push_back(vI);
                    h_aim_positions.push_back(aim_pos);
                    h_aim_directions.push_back(
                        current_directions.empty() ?
                            Vector3(Vector3::Zero()) :
                            Vector3(current_directions[I.local_index()]));
                    h_strength_ratios.push_back(strength);
                }
            });

        constrained_vertices.resize(h_constrained_vertices.size());
        constrained_vertices.view().copy_from(h_constrained_vertices.data());

        aim_positions.resize(h_aim_positions.size());
        aim_positions.view().copy_from(h_aim_positions.data());

        aim_directions.resize(h_aim_directions.size());
        aim_directions.view().copy_from(h_aim_directions.data());

        strength_ratios.resize(h_strength_ratios.size());
        strength_ratios.view().copy_from(h_strength_ratios.data());
    }

    void do_report_extent(FiniteElementAnimator::ReportExtentInfo& info) override
    {
        info.energy_count(h_constrained_vertices.size());
        info.gradient_count(h_constrained_vertices.size());

        if(info.gradient_only())
            return;

        info.hessian_count(h_constrained_vertices.size());
    }

    void do_compute_energy(FiniteElementAnimator::ComputeEnergyInfo& info) override
    {
        auto k = SoftPositionConstraint_do_compute_energy_kernel;
        int  n = (int)constrained_vertices.size();
        if(n > 0)
        {
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, info.stream()>>>(
                info.substep_ratio(),
                constrained_vertices.view(),
                info.xs(),
                info.x_prevs(),
                aim_positions.view(),
                aim_directions.view(),
                strength_ratios.view(),
                info.masses(),
                info.energies(),
                info.is_fixed(),
                n);
        }
    }

    void do_compute_gradient_hessian(FiniteElementAnimator::ComputeGradientHessianInfo& info) override
    {
        int n = (int)constrained_vertices.size();
        if(n > 0)
        {
            auto k = SoftPositionConstraint_do_compute_gradient_hessian_k1_kernel;
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, info.stream()>>>(
                info.substep_ratio(),
                constrained_vertices.view(),
                info.xs(),
                info.x_prevs(),
                aim_positions.view(),
                aim_directions.view(),
                strength_ratios.view(),
                info.masses(),
                info.gradients(),
                info.is_fixed(),
                n);
        }

        if(info.gradient_only())
            return;

        if(n > 0)
        {
            auto k = SoftPositionConstraint_do_compute_gradient_hessian_k2_kernel;
            k<<<cuda_tool::best_grid_dim(n, k), cuda_tool::best_block_dim(k), 0, info.stream()>>>(
                info.substep_ratio(),
                constrained_vertices.view(),
                info.xs(),
                info.x_prevs(),
                aim_positions.view(),
                aim_directions.view(),
                strength_ratios.view(),
                info.masses(),
                info.hessians(),
                info.is_fixed(),
                n);
        }
    }
};

REGISTER_SIM_SYSTEM(SoftPositionConstraint);
}  // namespace uipc::backend::cuda
