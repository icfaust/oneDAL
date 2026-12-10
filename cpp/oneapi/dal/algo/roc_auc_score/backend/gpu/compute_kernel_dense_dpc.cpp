/*******************************************************************************
* Copyright contributors to the oneDAL project
*
* Licensed under the Apache License, Version 2.0 (the "License");
* you may not use this file except in compliance with the License.
* You may obtain a copy of the License at
*
*     http://www.apache.org/licenses/LICENSE-2.0
*
* Unless required by applicable law or agreed to in writing, software
* distributed under the License is distributed on an "AS IS" BASIS,
* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
* See the License for the specific language governing permissions and
* limitations under the License.
*******************************************************************************/

#include "oneapi/dal/algo/roc_auc_score/backend/gpu/compute_kernel.hpp"
#include "oneapi/dal/detail/error_messages.hpp"
#include "oneapi/dal/exceptions.hpp"

#include "oneapi/dal/backend/primitives/sort.hpp"
#include "oneapi/dal/backend/primitives/utils.hpp"

#include "oneapi/dal/detail/profiler.hpp"

namespace oneapi::dal::roc_auc_score::backend {

namespace bk = dal::backend;
namespace pr = dal::backend::primitives;

using dal::backend::context_gpu;
using input_t = compute_input<task::compute>;
using result_t = compute_result<task::compute>;
using descriptor_t = detail::descriptor_base<task::compute>;

/// Partial AUC state of a contiguous range of (score, label) pairs sorted by descending score.
/// The first and last tie groups stay open because they may continue into neighboring ranges.
/// For a whole array, AUC = (ln * lp + acc + rn * (2 * (lp + mp) + rp)) / (2 * P * N).
template <typename Float>
struct auc_summary {
    Float first_key;
    Float last_key;
    std::uint64_t lp; // positives and negatives in the first tie group
    std::uint64_t ln;
    std::uint64_t rp; // positives and negatives in the last tie group, unused when single
    std::uint64_t rn;
    std::uint64_t mp; // positives and negatives in the closed groups between them
    std::uint64_t mn;
    std::uint64_t acc; // sum of n_g * (2 * positives_before_g + p_g) over the closed groups
    std::uint32_t valid;
    std::uint32_t single; // the whole range is one tie group
};

template <typename Float>
inline std::uint64_t positive_count(const auc_summary<Float>& s) {
    return s.single ? s.lp : s.lp + s.mp + s.rp;
}

template <typename Float>
inline std::uint64_t negative_count(const auc_summary<Float>& s) {
    return s.single ? s.ln : s.ln + s.mn + s.rn;
}

template <typename Float>
inline void add_closed_group(auc_summary<Float>& s,
                             std::uint64_t positives_before,
                             std::uint64_t p,
                             std::uint64_t n) {
    s.acc += n * (2 * positives_before + p);
    s.mp += p;
    s.mn += n;
}

/// Combines summaries of two adjacent ranges, `a` before `b`. Not commutative.
template <typename Float>
inline auc_summary<Float> combine(const auc_summary<Float>& a, const auc_summary<Float>& b) {
    if (!a.valid) {
        return b;
    }
    if (!b.valid) {
        return a;
    }
    const bool merge = a.last_key == b.first_key;
    const std::uint64_t pa = positive_count(a);
    const std::uint64_t ar_p = a.single ? a.lp : a.rp;
    const std::uint64_t ar_n = a.single ? a.ln : a.rn;

    auc_summary<Float> c = a;
    c.last_key = b.last_key;
    if (merge && a.single && b.single) {
        c.lp += b.lp;
        c.ln += b.ln;
        return c;
    }
    c.single = 0;
    if (merge) {
        // The last group of `a` and the first group of `b` are one tie group.
        const std::uint64_t p = ar_p + b.lp;
        const std::uint64_t n = ar_n + b.ln;
        if (a.single) {
            c.lp = p;
            c.ln = n;
        }
        else if (b.single) {
            c.rp = p;
            c.rn = n;
        }
        else {
            add_closed_group(c, pa - ar_p, p, n);
        }
    }
    else {
        if (!a.single) {
            add_closed_group(c, pa - ar_p, ar_p, ar_n);
        }
        if (b.single) {
            c.rp = b.lp;
            c.rn = b.ln;
        }
        else {
            add_closed_group(c, pa, b.lp, b.ln);
        }
    }
    // Closed groups of `b` counted their positives from the start of `b`.
    c.acc += b.acc + 2 * pa * b.mn;
    c.mp += b.mp;
    c.mn += b.mn;
    if (!b.single) {
        c.rp = b.rp;
        c.rn = b.rn;
    }
    return c;
}

template <typename Float, typename KeyAcc, typename LabelAcc>
inline auc_summary<Float> summarize_range(const KeyAcc& keys,
                                          const LabelAcc& labels,
                                          std::int64_t begin,
                                          std::int64_t end) {
    auc_summary<Float> s{};
    if (begin >= end) {
        return s;
    }
    s.valid = 1;
    s.single = 1;
    s.first_key = keys[begin];
    Float current = s.first_key;
    std::uint64_t p = 0;
    std::uint64_t n = 0;
    for (std::int64_t i = begin; i < end; ++i) {
        const Float key = keys[i];
        if (key != current) {
            if (s.single) {
                s.lp = p;
                s.ln = n;
                s.single = 0;
            }
            else {
                add_closed_group(s, s.lp + s.mp, p, n);
            }
            current = key;
            p = 0;
            n = 0;
        }
        const std::uint64_t label = labels[i];
        p += label;
        n += 1 - label;
    }
    if (s.single) {
        s.lp = p;
        s.ln = n;
    }
    else {
        s.rp = p;
        s.rn = n;
    }
    s.last_key = current;
    return s;
}

/// Leaves the in-order combination of `sums[0, size)` in `sums[0]`.
template <typename Float, typename SumAcc>
inline void combine_in_order(const sycl::nd_item<1>& item, const SumAcc& sums, std::int64_t size) {
    const std::int64_t lid = item.get_local_id(0);
    for (std::int64_t stride = 1; stride < size; stride *= 2) {
        if (lid % (2 * stride) == 0 && lid + stride < size) {
            sums[lid] = combine<Float>(sums[lid], sums[lid + stride]);
        }
        sycl::group_barrier(item.get_group());
    }
}

template <typename Float>
double compute_roc_auc_score(sycl::queue& queue,
                             const pr::ndarray<Float, 1>& y0,
                             const pr::ndarray<Float, 1>& y1,
                             const bk::event_vector& deps = {}) {
    ONEDAL_PROFILER_TASK(roc_auc_score.compute, queue);
    using summary_t = auc_summary<Float>;
    using msg = dal::detail::error_messages;

    const std::int64_t row_count = y1.get_count();
    ONEDAL_ASSERT(y0.get_count() == row_count);

    // The sort is in place and the input arrays may alias read-only user data.
    auto keys = pr::ndarray<Float, 1>::empty(queue, { row_count }, sycl::usm::alloc::device);
    auto labels =
        pr::ndarray<std::uint32_t, 1>::empty(queue, { row_count }, sycl::usm::alloc::device);
    const Float* y0_ptr = y0.get_data();
    const Float* y1_ptr = y1.get_data();
    Float* keys_ptr = keys.get_mutable_data();
    std::uint32_t* labels_ptr = labels.get_mutable_data();
    auto prepare_event = queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(bk::make_range_1d(row_count), [=](sycl::id<1> i) {
            keys_ptr[i] = y1_ptr[i];
            labels_ptr[i] = static_cast<std::uint32_t>(y0_ptr[i] != Float(0));
        });
    });

    auto sort_event =
        pr::radix_sort_indices_inplace_dpl<Float, std::uint32_t, false>(queue,
                                                                        keys,
                                                                        labels,
                                                                        { prepare_event });

    constexpr std::int64_t items_per_work_item = 8;
    const std::int64_t wg_size = std::min<std::int64_t>(256, bk::device_max_wg_size(queue));
    const std::int64_t tile_size = wg_size * items_per_work_item;
    const std::int64_t tile_count = (row_count + tile_size - 1) / tile_size;
    const std::int64_t compute_units =
        queue.get_device().get_info<sycl::info::device::max_compute_units>();
    const std::int64_t group_count =
        std::max<std::int64_t>(1, std::min<std::int64_t>(tile_count, compute_units));
    const std::int64_t tiles_per_group = (tile_count + group_count - 1) / group_count;

    auto partials =
        pr::ndarray<summary_t, 1>::empty(queue, { group_count }, sycl::usm::alloc::device);
    summary_t* partials_ptr = partials.get_mutable_data();

    // Each work-group summarizes one contiguous run of tiles, so partials stay in sorted order.
    auto partial_event = queue.submit([&](sycl::handler& h) {
        h.depends_on(sort_event);
        sycl::local_accessor<Float, 1> local_keys{ sycl::range<1>(tile_size), h };
        sycl::local_accessor<std::uint32_t, 1> local_labels{ sycl::range<1>(tile_size), h };
        sycl::local_accessor<summary_t, 1> local_sums{ sycl::range<1>(wg_size), h };
        const sycl::nd_range<1> range{ sycl::range<1>(group_count * wg_size),
                                       sycl::range<1>(wg_size) };
        h.parallel_for(range, [=](sycl::nd_item<1> item) {
            const std::int64_t lid = item.get_local_id(0);
            const std::int64_t gid = item.get_group(0);
            const std::int64_t first_tile = gid * tiles_per_group;
            const std::int64_t last_tile = std::min(first_tile + tiles_per_group, tile_count);
            summary_t carry{};
            for (std::int64_t t = first_tile; t < last_tile; ++t) {
                const std::int64_t offset = t * tile_size;
                const std::int64_t count = std::min(tile_size, row_count - offset);
                for (std::int64_t j = lid; j < count; j += wg_size) {
                    local_keys[j] = keys_ptr[offset + j];
                    local_labels[j] = labels_ptr[offset + j];
                }
                sycl::group_barrier(item.get_group());

                const std::int64_t begin = std::min(lid * items_per_work_item, count);
                const std::int64_t end = std::min(begin + items_per_work_item, count);
                local_sums[lid] = summarize_range<Float>(local_keys, local_labels, begin, end);
                sycl::group_barrier(item.get_group());

                combine_in_order<Float>(item, local_sums, wg_size);
                if (lid == 0) {
                    carry = combine<Float>(carry, local_sums[0]);
                }
                sycl::group_barrier(item.get_group());
            }
            if (lid == 0) {
                partials_ptr[gid] = carry;
            }
        });
    });

    auto total = pr::ndarray<summary_t, 1>::empty(queue, { 1 }, sycl::usm::alloc::device);
    summary_t* total_ptr = total.get_mutable_data();
    auto total_event = queue.submit([&](sycl::handler& h) {
        h.depends_on(partial_event);
        sycl::local_accessor<summary_t, 1> local_sums{ sycl::range<1>(wg_size), h };
        const sycl::nd_range<1> range{ sycl::range<1>(wg_size), sycl::range<1>(wg_size) };
        h.parallel_for(range, [=](sycl::nd_item<1> item) {
            const std::int64_t lid = item.get_local_id(0);
            const std::int64_t per_item = (group_count + wg_size - 1) / wg_size;
            const std::int64_t begin = std::min(lid * per_item, group_count);
            const std::int64_t end = std::min(begin + per_item, group_count);
            summary_t s{};
            for (std::int64_t i = begin; i < end; ++i) {
                s = combine<Float>(s, partials_ptr[i]);
            }
            local_sums[lid] = s;
            sycl::group_barrier(item.get_group());
            combine_in_order<Float>(item, local_sums, wg_size);
            if (lid == 0) {
                total_ptr[0] = local_sums[0];
            }
        });
    });

    summary_t s;
    queue.memcpy(&s, total_ptr, sizeof(summary_t), total_event).wait_and_throw();

    const std::uint64_t positives = positive_count(s);
    const std::uint64_t negatives = negative_count(s);
    if (positives == 0 || negatives == 0) {
        throw domain_error(msg::input_responses_contain_only_one_unique_value_expect_two());
    }
    std::uint64_t doubled_area = s.ln * s.lp + s.acc;
    if (!s.single) {
        doubled_area += s.rn * (2 * (s.lp + s.mp) + s.rp);
    }
    return static_cast<double>(doubled_area) /
           (2.0 * static_cast<double>(positives) * static_cast<double>(negatives));
}

template <typename Float>
struct compute_kernel_gpu<Float, method::dense, task::compute> {
    result_t operator()(const context_gpu& ctx,
                        const descriptor_t& desc,
                        const input_t& input) const {
        auto& queue = ctx.get_queue();
        const auto y0 =
            pr::table2ndarray_1d<Float>(queue, input.get_y0(), sycl::usm::alloc::device);
        const auto y1 =
            pr::table2ndarray_1d<Float>(queue, input.get_y1(), sycl::usm::alloc::device);
        return result_t{}.set_score(compute_roc_auc_score(queue, y0, y1));
    }

#ifdef ONEDAL_DATA_PARALLEL
    void operator()(const context_gpu& ctx,
                    const descriptor_t& desc,
                    const table& y0_table,
                    const table& y1_table,
                    double& res) {
        auto& queue = ctx.get_queue();
        const auto y0 = pr::table2ndarray_1d<Float>(queue, y0_table, sycl::usm::alloc::device);
        const auto y1 = pr::table2ndarray_1d<Float>(queue, y1_table, sycl::usm::alloc::device);
        res = compute_roc_auc_score(queue, y0, y1);
    }
#endif
};

template struct compute_kernel_gpu<float, method::dense, task::compute>;
template struct compute_kernel_gpu<double, method::dense, task::compute>;

} // namespace oneapi::dal::roc_auc_score::backend
