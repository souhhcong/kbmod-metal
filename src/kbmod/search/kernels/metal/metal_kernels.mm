/*
 * metal_kernels.mm
 *
 * The Metal implementations of the functions that kernels.cu and image_kernels.cu provide for
 * CUDA: the ones that launch kernels, and the host versions of the evaluation functions.
 */

#include "metal_context.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "../../common.h"
#include "../../gpu_array.h"
#include "../../psi_phi_array_ds.h"
#include "../../trajectory_list.h"
#include "metal_shared.h"

namespace search {

static_assert(sizeof(Trajectory) == 28, "Trajectory must match the struct in search_kernels.metal");
static_assert(sizeof(MetalPsiPhiInfo) == 40, "MetalPsiPhiInfo must have no hidden padding");
static_assert(sizeof(MetalSearchParams) == 96, "MetalSearchParams must have no hidden padding");
static_assert(sizeof(MetalGatherParams) == 48, "MetalGatherParams must have no hidden padding");

namespace {

// macOS stops GPU work that runs for too long and the screen cannot update while a kernel is
// running, so large jobs are split into command buffers that aim for this many seconds.
constexpr double TARGET_SECONDS = 0.1;

// Limits for a single dispatch, used before there are timings to go by.
constexpr uint64_t MAX_BAND_READS = 1ULL << 26;          // Pixel reads per trajectory.
constexpr uint64_t FIRST_BATCH_READS = 1ULL << 28;       // Pixel reads in the first batch.
constexpr uint64_t MAX_CONVOLVE_READS = 1ULL << 30;      // Pixel reads per convolution band.
constexpr uint64_t MAX_GATHER_READS = 1ULL << 24;        // Pixel reads per batch of curves.
constexpr uint64_t MAX_BATCH_TRAJECTORIES = 4096;        // Bounds the size of the offset tables.
constexpr uint64_t BLOCK = KB_TRAJECTORY_BLOCK;
static_assert(MAX_BATCH_TRAJECTORIES % BLOCK == 0);

// The limit on how far a trajectory can move. It is far outside of any image but clear of overflow.
constexpr int32_t MAX_OFFSET = 1 << 29;

// Predict how many pixels a trajectory has moved from its start. This does the
// same double precision arithmetic as predict_index() in kernels.cu.
//
// The offset does not depend on the start pixel, except that adding the start can round a
// position up to a pixel boundary that it is within ~1e-12 pixels of. We resolve
// such ties using the middle of the search space for all of the starting pixels.
inline int32_t predict_offset(int start, float velocity, double time) {
    const double position = std::floor(start + velocity * time + 0.5f);
    return static_cast<int32_t>(std::clamp<double>(position - start, -MAX_OFFSET, MAX_OFFSET));
}

PsiPhi read_encoded_psi_phi(const PsiPhiArrayMeta& params, const void* psi_phi_vect, uint64_t time, int row,
                            int col) {
    if ((row < 0) || (col < 0) || (static_cast<uint64_t>(row) >= params.height) ||
        (static_cast<uint64_t>(col) >= params.width) || (time >= params.num_times)) {
        return {NO_DATA, NO_DATA};
    }
    const uint64_t index = 2 * (params.pixels_per_image * time + row * params.width + col);

    if (params.num_bytes == 4) {
        const float* data = static_cast<const float*>(psi_phi_vect);
        return {data[index], data[index + 1]};
    }
    float psi_value, phi_value;
    if (params.num_bytes == 1) {
        psi_value = static_cast<const uint8_t*>(psi_phi_vect)[index];
        phi_value = static_cast<const uint8_t*>(psi_phi_vect)[index + 1];
    } else {
        psi_value = static_cast<const uint16_t*>(psi_phi_vect)[index];
        phi_value = static_cast<const uint16_t*>(psi_phi_vect)[index + 1];
    }
    return {decode_uint_scalar(psi_value, params.psi_min_val, params.psi_scale),
            decode_uint_scalar(phi_value, params.phi_min_val, params.phi_scale)};
}

// Check that the psi/phi data and times are on the GPU.
void check_psi_phi_on_gpu(PsiPhiArray& psi_phi_array) {
    if (!psi_phi_array.on_gpu()) throw std::runtime_error("PsiPhi data is not on GPU.");
    if (psi_phi_array.get_gpu_array_ptr() == nullptr) {
        throw std::runtime_error("PsiPhi data has not been created.");
    }
    if (psi_phi_array.get_gpu_time_array_ptr() == nullptr) {
        throw std::runtime_error("GPU time data has not been created.");
    }
}

MetalPsiPhiInfo make_psi_phi_info(const PsiPhiArrayMeta& meta) {
    MetalPsiPhiInfo info = {};
    info.pixels_per_image = meta.pixels_per_image;
    info.num_times = static_cast<uint32_t>(meta.num_times);
    info.width = static_cast<uint32_t>(meta.width);
    info.height = static_cast<uint32_t>(meta.height);
    info.psi_min_val = meta.psi_min_val;
    info.psi_scale = meta.psi_scale;
    info.phi_min_val = meta.phi_min_val;
    info.phi_scale = meta.phi_scale;
    return info;
}

inline uint64_t round_up_to_block(uint64_t value) { return (value + BLOCK - 1) / BLOCK * BLOCK; }

// Put the indices of trajectories in an order where each block of them has similar velocities, by
// recursively splitting the list in half along the direction in which it is the most spread out.
//
// A block that is spread over rows reads from more places in memory than one that is spread over
// columns, because the pixels in a row are next to each other, both for the block and for the
// neighboring starting pixels that the GPU evaluates with it. So a distance in y counts for more.
// The speed does not depend much on the exact weight.
void group_by_velocity(const Trajectory* trajectories, uint32_t* first, uint32_t* last) {
    constexpr float ROW_WEIGHT = 4.0f;
    const uint64_t num_blocks = round_up_to_block(last - first) / BLOCK;
    if (num_blocks <= 1) return;

    // Values that are not finite cannot be ordered.
    auto get_vx = [trajectories](uint32_t i) {
        return std::isfinite(trajectories[i].vx) ? trajectories[i].vx : 0.0f;
    };
    auto get_vy = [trajectories](uint32_t i) {
        return std::isfinite(trajectories[i].vy) ? trajectories[i].vy : 0.0f;
    };
    auto split = [&](auto get_value) {
        uint32_t* middle = first + num_blocks / 2 * BLOCK;
        std::nth_element(first, middle, last, [&](uint32_t a, uint32_t b) {
            const float value_a = get_value(a);
            const float value_b = get_value(b);
            return (value_a != value_b) ? (value_a < value_b) : (a < b);
        });
        group_by_velocity(trajectories, first, middle);
        group_by_velocity(trajectories, middle, last);
    };

    float vx_min = INFINITY, vx_max = -INFINITY, vy_min = INFINITY, vy_max = -INFINITY;
    for (const uint32_t* i = first; i < last; ++i) {
        vx_min = std::min(vx_min, get_vx(*i));
        vx_max = std::max(vx_max, get_vx(*i));
        vy_min = std::min(vy_min, get_vy(*i));
        vy_max = std::max(vy_max, get_vy(*i));
    }
    if (vx_max - vx_min > ROW_WEIGHT * (vy_max - vy_min)) {
        split(get_vx);
    } else {
        split(get_vy);
    }
}

// Fill in the tables of pixel offsets for a batch of trajectories, in the layout
// that search_trajectories describes.
void fill_offset_tables(const Trajectory* trajectories, uint64_t count, const double* times, uint64_t num_times,
                        int x_start, int y_start, uint64_t width, MetalBlockPixels* pixels,
                        MetalBlockOffsets* offsets) {
    for (uint64_t first = 0; first < count; first += BLOCK) {
        for (uint64_t i = 0; i < num_times; ++i, ++pixels, ++offsets) {
            for (uint64_t k = 0; k < BLOCK; ++k) {
                // Fill up the last block by repeating a trajectory. The kernel ignores the extra ones.
                const Trajectory& trj = trajectories[std::min(first + k, count - 1)];
                const int32_t x = predict_offset(x_start, trj.vx, times[i]);
                const int32_t y = predict_offset(y_start, trj.vy, times[i]);
                offsets->x[k] = x;
                offsets->y[k] = y;
                pixels->pixel[k] = static_cast<int32_t>(y * static_cast<int64_t>(width) + x);
            }
            const auto [x_min, x_max] = std::minmax_element(offsets->x, offsets->x + BLOCK);
            const auto [y_min, y_max] = std::minmax_element(offsets->y, offsets->y + BLOCK);
            pixels->x_min = *x_min;
            pixels->x_max = *x_max;
            pixels->y_min = *y_min;
            pixels->y_max = *y_max;
        }
    }
}

// Use threadgroups that are wide, since neighboring pixels in a row are next to each other in memory.
MTLSize choose_threadgroup(id<MTLComputePipelineState> pipeline) {
    const NSUInteger width = pipeline.threadExecutionWidth;
    const NSUInteger height = std::min<NSUInteger>(pipeline.maxTotalThreadsPerThreadgroup / width, 4);
    return MTLSizeMake(width, std::max<NSUInteger>(height, 1), 1);
}

}  // namespace

// ---------------------------------------
// --- Host Evaluation Functions ---------
// ---------------------------------------

/*
 * The host version of the sigma-G filter. See SigmaGFilteredIndicesCU in kernels.cu.
 */
extern "C" void SigmaGFilteredIndicesCU(float* values, int num_values, float sgl0, float sgl1,
                                        float sigmag_coeff, float width, int* idx_array, int* min_keep_idx,
                                        int* max_keep_idx) {
    if ((idx_array == nullptr) || (min_keep_idx == nullptr) || (max_keep_idx == nullptr)) return;
    if (num_values == 0) {
        *min_keep_idx = 0;
        *max_keep_idx = -1;
        return;
    }

    // Clip the percentiles to [0.01, 99.99] to avoid invalid array accesses.
    sgl0 = std::max(sgl0, 0.0001f);
    sgl1 = std::min(sgl1, 0.9999f);

    // Sort the the indexes (idx_array) of values in ascending order. This has to order ties in
    // the same way as the kernel, because callers sum the values in this order.
    for (int j = 0; j < num_values; j++) idx_array[j] = j;
    for (int j = 0; j < num_values; j++) {
        for (int k = j + 1; k < num_values; k++) {
            if (values[idx_array[j]] > values[idx_array[k]]) std::swap(idx_array[j], idx_array[k]);
        }
    }

    // Compute the index of each of the percentiles and make sure they are valid.
    auto percentile_index = [num_values](float percentile) {
        return std::clamp(static_cast<int>(std::ceil(num_values * percentile)) - 1, 0, num_values - 1);
    };
    const int pct_L = percentile_index(sgl0);
    const int pct_H = percentile_index(sgl1);
    const int median_ind = percentile_index(0.5f);

    // Compute the values that are +/- (width * sigma_g) from the median.
    const float sigma_g = sigmag_coeff * (values[idx_array[pct_H]] - values[idx_array[pct_L]]);
    const float min_value = values[idx_array[median_ind]] - width * sigma_g;
    const float max_value = values[idx_array[median_ind]] + width * sigma_g;

    // Find the index of the first value >= min_value.
    int start = 0;
    while ((start < median_ind) && (values[idx_array[start]] < min_value)) ++start;
    *min_keep_idx = start;

    // Find the index of the last value <= max_value.
    int end = median_ind + 1;
    while ((end < num_values) && (values[idx_array[end]] <= max_value)) ++end;
    *max_keep_idx = end - 1;
}

/*
 * The host version of the per-trajectory evaluation in search_trajectories. See
 * evaluateTrajectory in kernels.cu.
 */
extern "C" void evaluateTrajectory(PsiPhiArrayMeta psi_phi_meta, void* psi_phi_vect, double* image_times,
                                   SearchParameters params, Trajectory* candidate) {
    if ((psi_phi_vect == nullptr) || (image_times == nullptr) || (candidate == nullptr)) return;
    if (psi_phi_meta.num_times > MAX_NUM_IMAGES) return;

    float psi_array[MAX_NUM_IMAGES];
    float phi_array[MAX_NUM_IMAGES];
    float psi_sum = 0.0f;
    float phi_sum = 0.0f;
    int num_seen = 0;
    for (uint64_t i = 0; i < psi_phi_meta.num_times; ++i) {
        const int x = candidate->x + predict_offset(candidate->x, candidate->vx, image_times[i]);
        const int y = candidate->y + predict_offset(candidate->y, candidate->vy, image_times[i]);
        const PsiPhi vals = read_encoded_psi_phi(psi_phi_meta, psi_phi_vect, i, y, x);
        if (pixel_value_valid(vals.psi) && pixel_value_valid(vals.phi)) {
            psi_sum += vals.psi;
            phi_sum += vals.phi;
            psi_array[num_seen] = vals.psi;
            phi_array[num_seen] = vals.phi;
            ++num_seen;
        }
    }
    candidate->obs_count = num_seen;
    candidate->lh = (phi_sum > 0) ? (psi_sum / std::sqrt(phi_sum)) : -1.0f;
    candidate->flux = (phi_sum > 0) ? (psi_sum / phi_sum) : -1.0f;

    if ((num_seen < params.min_observations) || (num_seen == 0) || !params.do_sigmag_filter ||
        (candidate->lh < params.min_lh)) {
        return;
    }

    float values[MAX_NUM_IMAGES];
    int idx_array[MAX_NUM_IMAGES];
    for (int i = 0; i < num_seen; ++i) {
        values[i] = (phi_array[i] != 0) ? (psi_array[i] / phi_array[i]) : 0;
    }
    int min_keep_idx = 0;
    int max_keep_idx = num_seen - 1;
    SigmaGFilteredIndicesCU(values, num_seen, params.sgl_L, params.sgl_H, params.sigmag_coeff, 2.0,
                            idx_array, &min_keep_idx, &max_keep_idx);

    float new_psi_sum = 0.0f;
    float new_phi_sum = 0.0f;
    for (int i = min_keep_idx; i <= max_keep_idx; i++) {
        new_psi_sum += psi_array[idx_array[i]];
        new_phi_sum += phi_array[idx_array[i]];
    }
    candidate->lh = (new_phi_sum > 0) ? (new_psi_sum / std::sqrt(new_phi_sum)) : -1.0f;
    candidate->flux = (new_phi_sum > 0) ? (new_psi_sum / new_phi_sum) : -1.0f;
}

// ---------------------------------------
// --- Kernel Launchers ------------------
// ---------------------------------------

extern "C" void deviceSearchFilter(PsiPhiArray& psi_phi_array, SearchParameters params,
                                   TrajectoryList& trj_to_search, TrajectoryList& results) {
    const uint64_t num_times = psi_phi_array.get_num_times();
    if (num_times > MAX_NUM_IMAGES) {
        throw std::runtime_error("Number of images exceeds GPU maximum " + std::to_string(MAX_NUM_IMAGES));
    }
    check_psi_phi_on_gpu(psi_phi_array);

    // Make sure the trajectory data is allocated on the GPU.
    if (!trj_to_search.on_gpu()) trj_to_search.move_to_gpu();
    if (!results.on_gpu()) results.move_to_gpu();
    const uint64_t num_trajectories = trj_to_search.get_size();
    if (num_trajectories > static_cast<uint64_t>(INT32_MAX)) {
        throw std::runtime_error("Too many trajectories for the GPU search: " +
                                 std::to_string(num_trajectories));
    }
    const Trajectory* candidates = trj_to_search.get_gpu_list_ptr();
    if (candidates == nullptr) throw std::runtime_error("Invalid test list pointer.");
    if (results.get_gpu_list_ptr() == nullptr) throw std::runtime_error("Invalid result list pointer.");

    const int64_t search_width = static_cast<int64_t>(params.x_start_max) - params.x_start_min;
    const int64_t search_height = static_cast<int64_t>(params.y_start_max) - params.y_start_min;
    if ((search_width <= 0) || (search_height <= 0)) {
        throw std::runtime_error("Invalid search bounds x=[" + std::to_string(params.x_start_min) + ", " +
                                 std::to_string(params.x_start_max) + "] y=[" +
                                 std::to_string(params.y_start_min) + ", " +
                                 std::to_string(params.y_start_max) + "]");
    }

    // Check that we have enough result space allocated.
    const uint64_t expected_results =
            static_cast<uint64_t>(params.results_per_pixel) * search_width * search_height;
    if (results.get_size() < expected_results) {
        throw std::runtime_error("Not enough space allocated for results. Requires: " +
                                 std::to_string(expected_results) +
                                 ". Received: " + std::to_string(results.get_size()));
    }

    const PsiPhiArrayMeta& meta = psi_phi_array.get_meta_data();
    if (meta.pixels_per_image > static_cast<uint64_t>(INT32_MAX)) {
        throw std::runtime_error("The images have too many pixels for the GPU search: " +
                                 std::to_string(meta.pixels_per_image));
    }
    const metal::BufferRef psi_phi =
            metal::find_buffer(psi_phi_array.get_gpu_array_ptr(), meta.total_array_size);
    const metal::BufferRef result_list =
            metal::find_buffer(results.get_gpu_list_ptr(), expected_results * sizeof(Trajectory));

    std::vector<uint32_t> order(num_trajectories);
    std::iota(order.begin(), order.end(), 0);
    group_by_velocity(candidates, order.data(), order.data() + num_trajectories);

    // The current batch of trajectories and its tables of pixel offsets, which the host refills
    // between dispatches.
    const uint64_t max_batch = std::min(num_trajectories, MAX_BATCH_TRAJECTORIES);
    GPUArray<Trajectory> batch(max_batch, true);
    const uint64_t table_size = round_up_to_block(max_batch) / BLOCK * num_times;
    GPUArray<MetalBlockPixels> pixels(table_size, true);
    GPUArray<MetalBlockOffsets> offsets(table_size, true);
    const metal::BufferRef batch_list = metal::find_buffer(batch.get_ptr(), batch.get_memory_size());
    const metal::BufferRef pixel_table = metal::find_buffer(pixels.get_ptr(), pixels.get_memory_size());
    const metal::BufferRef offset_table = metal::find_buffer(offsets.get_ptr(), offsets.get_memory_size());
    const double* times = psi_phi_array.get_gpu_time_array_ptr();
    const int x_middle = params.x_start_min + static_cast<int>(search_width / 2);
    const int y_middle = params.y_start_min + static_cast<int>(search_height / 2);

    MetalSearchParams args = {};
    args.image = make_psi_phi_info(meta);
    args.x_start_min = params.x_start_min;
    args.y_start_min = params.y_start_min;
    args.search_width = static_cast<uint32_t>(search_width);
    args.results_per_pixel = params.results_per_pixel;
    args.min_observations = params.min_observations;
    args.min_lh = params.min_lh;
    args.sgl_L = params.sgl_L;
    args.sgl_H = params.sgl_H;
    args.sigmag_coeff = params.sigmag_coeff;

    id<MTLComputePipelineState> pipeline =
            metal::get_pipeline("search_trajectories", meta.num_bytes, params.do_sigmag_filter);
    const MTLSize threadgroup = choose_threadgroup(pipeline);

    // Split the search into bands of rows and the bands into batches of trajectories. The size of
    // the batches follows how long the previous ones took.
    const uint64_t reads_per_row = static_cast<uint64_t>(search_width) * num_times;
    const uint64_t band_rows =
            std::clamp<uint64_t>(MAX_BAND_READS / reads_per_row, 1, static_cast<uint64_t>(search_height));
    uint64_t batch_size =
            std::clamp<uint64_t>(FIRST_BATCH_READS / (band_rows * reads_per_row), 1, max_batch);

    for (uint64_t row = 0; row < static_cast<uint64_t>(search_height); row += band_rows) {
        const uint64_t rows = std::min(band_rows, search_height - row);
        args.first_row = static_cast<uint32_t>(row);

        for (uint64_t first = 0; first < num_trajectories;) {
            const uint64_t count = std::min(round_up_to_block(batch_size), num_trajectories - first);
            args.num_trajectories = static_cast<uint32_t>(count);
            args.is_first_batch = (first == 0);
            args.is_last_batch = (first + count == num_trajectories);

            for (uint64_t i = 0; i < count; ++i) {
                Trajectory& trj = batch.get_ptr()[i];
                trj = candidates[order[first + i]];
                trj.x = static_cast<int>(order[first + i]);  // The kernel uses this to break ties.
            }
            fill_offset_tables(batch.get_ptr(), count, times, num_times, x_middle, y_middle, meta.width,
                               pixels.get_ptr(), offsets.get_ptr());

            const double seconds = metal::run_kernel(
                    "search", pipeline, MTLSizeMake(search_width, rows, 1), threadgroup,
                    ^(id<MTLComputeCommandEncoder> encoder) {
                      [encoder setBytes:&args length:sizeof(args) atIndex:0];
                      [encoder setBuffer:psi_phi.buffer offset:psi_phi.offset atIndex:1];
                      [encoder setBuffer:pixel_table.buffer offset:pixel_table.offset atIndex:2];
                      [encoder setBuffer:offset_table.buffer offset:offset_table.offset atIndex:3];
                      [encoder setBuffer:batch_list.buffer offset:batch_list.offset atIndex:4];
                      [encoder setBuffer:result_list.buffer offset:result_list.offset atIndex:5];
                    });
            first += count;

            // Change by at most a factor of 4 at a time, in case a batch was not typical.
            const double scale = std::clamp(TARGET_SECONDS / std::max(seconds, 1e-6), 0.25, 4.0);
            batch_size = std::clamp<uint64_t>(static_cast<uint64_t>(count * scale), 1, max_batch);
        }
    }
}

/*
 * Extract psi/phi curves and/or per-time validity reasons for a list of trajectories from
 * a PsiPhiArray that is on the GPU. Either output pointer may be null to skip it.
 */
extern "C" void deviceGatherCurves(PsiPhiArray& psi_phi_array, Trajectory* trajectories,
                                   uint64_t num_trajectories, float* curves_out, int* validity_out) {
    check_psi_phi_on_gpu(psi_phi_array);
    if (num_trajectories == 0) return;
    if (trajectories == nullptr) throw std::runtime_error("Invalid trajectory pointer.");
    if ((curves_out == nullptr) && (validity_out == nullptr)) return;

    const PsiPhiArrayMeta& meta = psi_phi_array.get_meta_data();
    const uint64_t num_times = meta.num_times;
    const metal::BufferRef psi_phi =
            metal::find_buffer(psi_phi_array.get_gpu_array_ptr(), meta.total_array_size);
    const metal::BufferRef times =
            metal::find_buffer(psi_phi_array.get_gpu_time_array_ptr(), num_times * sizeof(double));

    // Work in batches so that the extra copy of the output stays small.
    const uint64_t max_batch = std::clamp<uint64_t>(MAX_GATHER_READS / num_times, 1, num_trajectories);
    const uint64_t values_per_trj = (curves_out != nullptr) ? 2 * num_times : num_times;
    GPUArray<Trajectory> device_trjs(max_batch, true);
    GPUArray<float> device_output(max_batch * values_per_trj, true);  // Also used for the validity.
    const metal::BufferRef batch = metal::find_buffer(device_trjs.get_ptr(), device_trjs.get_memory_size());
    const metal::BufferRef output =
            metal::find_buffer(device_output.get_ptr(), device_output.get_memory_size());

    MetalGatherParams args = {};
    args.image = make_psi_phi_info(meta);
    id<MTLComputePipelineState> pipeline = metal::get_pipeline("gather_curves", meta.num_bytes);
    const MTLSize threadgroup = choose_threadgroup(pipeline);

    for (uint64_t first = 0; first < num_trajectories; first += max_batch) {
        const uint64_t count = std::min(max_batch, num_trajectories - first);
        device_trjs.copy_array_into_subset_of_gpu(trajectories + first, 0, count);

        for (const bool write_validity : {false, true}) {
            if ((write_validity ? static_cast<void*>(validity_out) : curves_out) == nullptr) continue;
            args.write_validity = write_validity;
            metal::run_kernel("gather", pipeline, MTLSizeMake(num_times, count, 1), threadgroup,
                              ^(id<MTLComputeCommandEncoder> encoder) {
                                [encoder setBytes:&args length:sizeof(args) atIndex:0];
                                [encoder setBuffer:psi_phi.buffer offset:psi_phi.offset atIndex:1];
                                [encoder setBuffer:times.buffer offset:times.offset atIndex:2];
                                [encoder setBuffer:batch.buffer offset:batch.offset atIndex:3];
                                [encoder setBuffer:output.buffer offset:output.offset atIndex:4];
                                [encoder setBuffer:output.buffer offset:output.offset atIndex:5];
                              });
            static_assert(sizeof(int) == sizeof(float));
            if (write_validity) {
                copy_block_to_cpu(validity_out + first * num_times, device_output.get_ptr(),
                                  count * num_times * sizeof(int));
            } else {
                copy_block_to_cpu(curves_out + 2 * first * num_times, device_output.get_ptr(),
                                  2 * count * num_times * sizeof(float));
            }
        }
    }
}

extern "C" void deviceConvolve(float* source_img, float* result_img, int width, int height, float* psf_kernel,
                               int psf_radius) {
    if (width <= 0) throw std::runtime_error("Invalid width = " + std::to_string(width));
    if (height <= 0) throw std::runtime_error("Invalid height = " + std::to_string(height));
    if (psf_radius < 0) throw std::runtime_error("Invalid PSF radius = " + std::to_string(psf_radius));
    if (source_img == nullptr) throw std::runtime_error("Invalid source image pointer.");
    if (result_img == nullptr) throw std::runtime_error("Invalid result image pointer.");
    if (psf_kernel == nullptr) throw std::runtime_error("Invalid PSF kernel pointer.");

    const uint64_t n_pixels = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    const int psf_dim = 2 * psf_radius + 1;
    const uint64_t psf_size = static_cast<uint64_t>(psf_dim) * psf_dim;

    float psf_sum = 0.0;
    for (uint64_t i = 0; i < psf_size; ++i) psf_sum += psf_kernel[i];

    GPUArray<float> device_source(n_pixels, true);
    GPUArray<float> device_result(n_pixels, true);
    GPUArray<float> device_psf(psf_size, true);
    device_source.copy_array_into_subset_of_gpu(source_img, 0, n_pixels);
    device_psf.copy_array_into_subset_of_gpu(psf_kernel, 0, psf_size);

    const metal::BufferRef source = metal::find_buffer(device_source.get_ptr(), device_source.get_memory_size());
    const metal::BufferRef result = metal::find_buffer(device_result.get_ptr(), device_result.get_memory_size());
    const metal::BufferRef psf = metal::find_buffer(device_psf.get_ptr(), device_psf.get_memory_size());

    MetalConvolveParams args = {width, height, 0, psf_radius, psf_dim, psf_sum};
    id<MTLComputePipelineState> pipeline = metal::get_pipeline("convolve_psf");
    const MTLSize threadgroup = choose_threadgroup(pipeline);

    const uint64_t band_rows = std::clamp<uint64_t>(MAX_CONVOLVE_READS / (width * psf_size), 1, height);
    for (uint64_t row = 0; row < static_cast<uint64_t>(height); row += band_rows) {
        args.first_row = static_cast<int32_t>(row);
        metal::run_kernel("convolution", pipeline, MTLSizeMake(width, std::min(band_rows, height - row), 1),
                          threadgroup, ^(id<MTLComputeCommandEncoder> encoder) {
                            [encoder setBytes:&args length:sizeof(args) atIndex:0];
                            [encoder setBuffer:source.buffer offset:source.offset atIndex:1];
                            [encoder setBuffer:result.buffer offset:result.offset atIndex:2];
                            [encoder setBuffer:psf.buffer offset:psf.offset atIndex:3];
                          });
    }
    device_result.copy_subset_of_gpu_into_array(result_img, 0, n_pixels);
}

} /* namespace search */
