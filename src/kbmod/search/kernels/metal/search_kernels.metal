/*
 * search_kernels.metal
 *
 * The Metal versions of the kernels in kernels.cu and image_kernels.cu. CMake embeds this file
 * (after metal_shared.h) in the library and it is compiled when it is first used, so building
 * KBMOD does not need the offline Metal compiler that only ships with Xcode.
 *
 * Results are meant to match the host code bit for bit:
 *  - The library is compiled with the safe math mode and precise functions, for which the Metal
 *    specification requires correctly rounded +, -, *, /, sqrt and fma.
 *  - Contraction is off, so a fused multiply-add happens only where fma() is written.
 *  - Metal has no double type. The one step that needs it is predicting the pixel that a
 *    trajectory is in. For the search the host does this and passes in a table of integer offsets.
 *    gather_curves does it with the software implementation of doubles below.
 */

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp contract(off)

// Must match MAX_NUM_IMAGES in common.h (passed in when the library is compiled).
#ifndef KBMOD_MAX_NUM_IMAGES
#error "KBMOD_MAX_NUM_IMAGES is not defined"
#endif

// Set when the pipeline is created, so the hot loop has no branches on them.
constant int NUM_BYTES [[function_constant(0)]];
constant bool DO_SIGMAG [[function_constant(1)]];

// The same layout as Trajectory in common.h.
struct Trajectory {
    float vx;
    float vy;
    float lh;
    float flux;
    int x;
    int y;
    int obs_count;
};

// False for NaN and infinities. This relies on the library being compiled with the safe math mode.
inline bool pixel_valid(float value) { return fabs(value) < INFINITY; }

// Both operands of the product are exact (at most 16 and 24 bits), so fma() gives the correctly
// rounded result of the double precision expression in read_encoded_psi_phi().
inline float decode_value(uint value, float scale, float min_val) {
    return (value == 0) ? NAN : fma(float(value) - 1.0f, scale, min_val);
}

inline float2 read_psi_phi(constant MetalPsiPhiInfo& image, device const uchar* psi_phi, long pixel) {
    if (NUM_BYTES == 4) return reinterpret_cast<device const float2*>(psi_phi)[pixel];

    const uint2 raw = (NUM_BYTES == 1) ? uint2(reinterpret_cast<device const uchar2*>(psi_phi)[pixel])
                                       : uint2(reinterpret_cast<device const ushort2*>(psi_phi)[pixel]);
    return float2(decode_value(raw.x, image.psi_scale, image.psi_min_val),
                  decode_value(raw.y, image.phi_scale, image.phi_min_val));
}

// ---------------------------------------
// --- Software Double Precision ---------
// ---------------------------------------

// IEEE 754 double precision arithmetic (round to nearest even) on the bits of the values, using
// the algorithms of Berkeley SoftFloat. Values too small to be a normal number become zero, and the
// inputs must be finite.
constant ulong F64_SIGN = 1ul << 63;
constant ulong F64_FRACTION = (1ul << 52) - 1;
constant ulong F64_HIDDEN = 1ul << 52;
constant ulong F64_INFINITY = 0x7FFul << 52;

inline long f64_exponent(ulong a) { return long((a >> 52) & 0x7FF); }
inline bool f64_is_zero(ulong a) { return (a << 1) == 0; }

// Shift right and set the lowest bit if any of the bits that were lost are set.
inline ulong shift_right_jam(ulong value, long count) {
    if (count == 0) return value;
    if (count >= 64) return ulong(value != 0);
    return (value >> count) | ulong((value << (64 - count)) != 0);
}

// Build a double from a significand that has its leading bit at 62, so 10 extra bits to round.
// The leading bit is added to the exponent, so exponent must be one less than the final one.
inline ulong f64_round_pack(ulong sign, long exponent, ulong significand) {
    if (exponent < 0) return sign;
    if (exponent >= 0x7FD) return sign | F64_INFINITY;
    const bool is_tie = (significand & 0x3FF) == 0x200;
    significand = (significand + 0x200) >> 10;
    if (is_tie) significand &= ~1ul;
    return sign + (ulong(exponent) << 52) + significand;
}

inline ulong f64_from_float(float value) {
    const uint bits = as_type<uint>(value);
    const ulong sign = ulong(bits & 0x80000000u) << 32;
    const uint exponent = (bits >> 23) & 0xFF;
    if (exponent == 0) return sign;
    return sign | (ulong(exponent + 896) << 52) | (ulong(bits & 0x7FFFFFu) << 29);
}

inline ulong f64_from_int(int value) {
    if (value == 0) return 0;
    const ulong magnitude = ulong(abs(long(value)));
    const long lead = 63 - long(clz(magnitude));
    return ((value < 0) ? F64_SIGN : 0) | (ulong(lead + 0x3FF) << 52) |
           ((magnitude << (52 - lead)) & F64_FRACTION);
}

inline float f64_to_float(ulong a) {
    const uint sign = uint((a & F64_SIGN) >> 32);
    const long exponent = f64_exponent(a) - 896;
    if (exponent <= 0) return as_type<float>(sign);
    if (exponent >= 0xFF) return as_type<float>(sign | 0x7F800000u);
    uint bits = (uint(exponent) << 23) | uint((a & F64_FRACTION) >> 29);
    const ulong rest = a & 0x1FFFFFFF;
    if (rest > 0x10000000 || (rest == 0x10000000 && (bits & 1))) ++bits;
    return as_type<float>(sign | bits);
}

inline ulong f64_mul(ulong a, ulong b) {
    const ulong sign = (a ^ b) & F64_SIGN;
    if (f64_is_zero(a) || f64_is_zero(b)) return sign;
    long exponent = f64_exponent(a) + f64_exponent(b) - 0x3FF;
    const ulong sig_a = ((a & F64_FRACTION) | F64_HIDDEN) << 10;
    const ulong sig_b = ((b & F64_FRACTION) | F64_HIDDEN) << 11;
    ulong product = mulhi(sig_a, sig_b) | ulong((sig_a * sig_b) != 0);
    if ((product >> 62) == 0) {
        product <<= 1;
        --exponent;
    }
    return f64_round_pack(sign, exponent, product);
}

inline ulong f64_add(ulong a, ulong b) {
    if (f64_is_zero(a)) return b;
    if (f64_is_zero(b)) return a;
    if ((a & ~F64_SIGN) < (b & ~F64_SIGN)) {
        const ulong temp = a;
        a = b;
        b = temp;
    }
    const long exponent = f64_exponent(a);
    const ulong sig_a = ((a & F64_FRACTION) | F64_HIDDEN) << 10;
    const ulong sig_b = shift_right_jam(((b & F64_FRACTION) | F64_HIDDEN) << 10, exponent - f64_exponent(b));
    const ulong sign = a & F64_SIGN;
    if (((a ^ b) & F64_SIGN) == 0) {
        const ulong sum = sig_a + sig_b;
        return (sum >> 63) ? f64_round_pack(sign, exponent, shift_right_jam(sum, 1))
                           : f64_round_pack(sign, exponent - 1, sum);
    }
    const ulong difference = sig_a - sig_b;
    if (difference == 0) return 0;
    const long shift = long(clz(difference)) - 1;
    return f64_round_pack(sign, exponent - shift - 1, difference << shift);
}

// ---------------------------------------
// --- Kernels ---------------------------
// ---------------------------------------

// Convert a percentile to an index in a sorted list, as SigmaGFilteredIndicesCU does.
inline int percentile_index(int num_values, float percentile) {
    return clamp(int(ceil(float(num_values) * percentile)) - 1, 0, num_values - 1);
}

// Sort the indices of a list of values with the same steps as SigmaGFilteredIndicesCU.
void exchange_sort(thread const float* values, int num_values, thread ushort* idx_array) {
    for (int j = 0; j < num_values; ++j) idx_array[j] = ushort(j);
    for (int j = 0; j < num_values; ++j) {
        ushort idx_j = idx_array[j];
        float value_j = values[idx_j];
        for (int k = j + 1; k < num_values; ++k) {
            const ushort idx_k = idx_array[k];
            const float value_k = values[idx_k];
            if (value_j > value_k) {
                idx_array[k] = idx_j;
                idx_j = idx_k;
                value_j = value_k;
            }
        }
        idx_array[j] = idx_j;
    }
}

// Sort the indices of a list of values. Returns whichever of the two buffers has the result.
thread ushort* merge_sort(thread const float* values, int num_values, thread ushort* from, thread ushort* to) {
    for (int i = 0; i < num_values; ++i) from[i] = ushort(i);
    for (int width = 1; width < num_values; width *= 2) {
        for (int first = 0; first < num_values; first += 2 * width) {
            const int middle = min(first + width, num_values);
            const int last = min(first + 2 * width, num_values);
            int left = first;
            int right = middle;
            for (int i = first; i < last; ++i) {
                const bool use_left =
                        (right >= last) || (left < middle && values[from[left]] <= values[from[right]]);
                to[i] = use_left ? from[left++] : from[right++];
            }
        }
        thread ushort* temp = from;
        from = to;
        to = temp;
    }
    return from;
}

/*
 * Recompute the likelihood and flux of a trajectory after sigma-G clipping its light curve. This
 * reads the pixels again instead of having the main loop save them: few trajectories get
 * here, and it keeps the large arrays out of the main loop. The trajectory is number k in its block.
 */
void apply_sigmag_filter(constant MetalSearchParams& params, device const uchar* psi_phi,
                         device const MetalBlockOffsets* offsets, uint k, thread Trajectory& trj) {
    float psi_array[KBMOD_MAX_NUM_IMAGES];
    float phi_array[KBMOD_MAX_NUM_IMAGES];
    float values[KBMOD_MAX_NUM_IMAGES];
    ushort idx_buffer_a[KBMOD_MAX_NUM_IMAGES];
    ushort idx_buffer_b[KBMOD_MAX_NUM_IMAGES];

    int num_seen = 0;
    ulong image_start = 0;
    for (uint i = 0; i < params.image.num_times; ++i, image_start += params.image.pixels_per_image) {
        const int2 pos = int2(trj.x + offsets[i].x[k], trj.y + offsets[i].y[k]);
        if (uint(pos.x) >= params.image.width || uint(pos.y) >= params.image.height) continue;
        const float2 vals =
                read_psi_phi(params.image, psi_phi, image_start + ulong(pos.y) * params.image.width + ulong(pos.x));
        if (!pixel_valid(vals.x) || !pixel_valid(vals.y)) continue;
        psi_array[num_seen] = vals.x;
        phi_array[num_seen] = vals.y;
        values[num_seen] = (vals.y != 0.0f) ? (vals.x / vals.y) : 0.0f;
        ++num_seen;
    }
    if (num_seen == 0) return;

    // SigmaGFilteredIndicesCU uses an exchange sort, which is slow but decides the order of equal
    // values. That matters because the psi and phi values are summed in this order, so a different
    // one could change the last bits of the sums. A merge sort can only give another result
    // if there are equal values with a different psi or phi, and then we have to do the same sort.
    thread ushort* idx_array = merge_sort(values, num_seen, idx_buffer_a, idx_buffer_b);
    for (int i = 1; i < num_seen; ++i) {
        const ushort a = idx_array[i - 1];
        const ushort b = idx_array[i];
        if (values[a] == values[b] && (psi_array[a] != psi_array[b] || phi_array[a] != phi_array[b])) {
            exchange_sort(values, num_seen, idx_array);
            break;
        }
    }

    // Clip the percentiles to [0.01, 99.99] and find the bounds around the median.
    const int pct_L = percentile_index(num_seen, max(params.sgl_L, 0.0001f));
    const int pct_H = percentile_index(num_seen, min(params.sgl_H, 0.9999f));
    const int median_ind = percentile_index(num_seen, 0.5f);
    const float sigma_g = params.sigmag_coeff * (values[idx_array[pct_H]] - values[idx_array[pct_L]]);
    const float median = values[idx_array[median_ind]];
    const float min_value = median - 2.0f * sigma_g;
    const float max_value = median + 2.0f * sigma_g;

    int start = 0;
    while ((start < median_ind) && (values[idx_array[start]] < min_value)) ++start;
    int end = median_ind + 1;
    while ((end < num_seen) && (values[idx_array[end]] <= max_value)) ++end;

    float psi_sum = 0.0f;
    float phi_sum = 0.0f;
    for (int i = start; i < end; ++i) {
        psi_sum += psi_array[idx_array[i]];
        phi_sum += phi_array[idx_array[i]];
    }
    trj.lh = (phi_sum > 0.0f) ? (psi_sum / sqrt(phi_sum)) : -1.0f;
    trj.flux = (phi_sum > 0.0f) ? (psi_sum / phi_sum) : -1.0f;
}

inline void add_if_valid(float2 vals, thread float2& sum, thread int& count) {
    if (pixel_valid(vals.x) && pixel_valid(vals.y)) {
        sum += vals;
        ++count;
    }
}

/*
 * Sum the psi and phi values, and count the valid ones, along each trajectory in a block. The
 * values of each trajectory are added in time order, as the host does.
 */
inline void sum_trajectory_block(constant MetalPsiPhiInfo& image, device const uchar* psi_phi,
                                 device const MetalBlockPixels* pixels, device const MetalBlockOffsets* offsets,
                                 int2 start, thread float2* sums, thread int* counts) {
    // These have to stay in registers to be fast, which needs the loops over them to be unrolled.
    float2 block_sums[KB_TRAJECTORY_BLOCK];
    int block_counts[KB_TRAJECTORY_BLOCK];
#pragma clang loop unroll(full)
    for (int k = 0; k < KB_TRAJECTORY_BLOCK; ++k) {
        block_sums[k] = 0.0f;
        block_counts[k] = 0;
    }

    const int2 size = int2(image.width, image.height);
    const long start_pixel = long(start.y) * long(image.width) + long(start.x);
    const ulong bytes_per_image = image.pixels_per_image * 2 * NUM_BYTES;
    for (uint i = 0; i < image.num_times; ++i, psi_phi += bytes_per_image) {
        device const MetalBlockPixels& block = pixels[i];
        const int2 box_min = start + int2(block.x_min, block.y_min);
        const int2 box_max = start + int2(block.x_max, block.y_max);
        if (any(box_max < 0) || any(box_min >= size)) continue;

        // This is two loops because a test inside of the first one makes it take twice as long.
        if (all(box_min >= 0) && all(box_max < size)) {
#pragma clang loop unroll(full)
            for (int k = 0; k < KB_TRAJECTORY_BLOCK; ++k) {
                add_if_valid(read_psi_phi(image, psi_phi, start_pixel + block.pixel[k]), block_sums[k],
                             block_counts[k]);
            }
        } else {
#pragma clang loop unroll(full)
            for (int k = 0; k < KB_TRAJECTORY_BLOCK; ++k) {
                const int2 pos = start + int2(offsets[i].x[k], offsets[i].y[k]);
                if (any(pos < 0) || any(pos >= size)) continue;
                add_if_valid(read_psi_phi(image, psi_phi, start_pixel + block.pixel[k]), block_sums[k],
                             block_counts[k]);
            }
        }
    }

#pragma clang loop unroll(full)
    for (int k = 0; k < KB_TRAJECTORY_BLOCK; ++k) {
        sums[k] = block_sums[k];
        counts[k] = block_counts[k];
    }
}

// Whether a result should be listed before another one. The host reorders the trajectories, so among
// equal likelihoods this picks the one that came first in the caller's list. While the search is
// running, the x of a result is its place in that list.
inline bool is_better(thread const Trajectory& a, float other_lh, int other_index) {
    return a.lh > other_lh || (a.lh == other_lh && a.x < other_index);
}

/*
 * Evaluate a batch of trajectories from each starting pixel in a band of rows, and merge them
 * into the sorted list of the best results for that pixel. One thread per starting pixel. The
 * host calls this repeatedly until all of the trajectories and rows are done. The x of each
 * trajectory is its place in the caller's list.
 *
 * There is one entry in pixels and in offsets for each time in the first block of
 * KB_TRAJECTORY_BLOCK trajectories, then for each time in the second one, and so on.
 */
kernel void search_trajectories(constant MetalSearchParams& params [[buffer(0)]],
                                device const uchar* psi_phi [[buffer(1)]],
                                device const MetalBlockPixels* pixels [[buffer(2)]],
                                device const MetalBlockOffsets* offsets [[buffer(3)]],
                                device const Trajectory* trajectories [[buffer(4)]],
                                device Trajectory* results [[buffer(5)]],
                                uint2 gid [[thread_position_in_grid]]) {
    const uint num_results = params.results_per_pixel;
    const uint row = gid.y + params.first_row;
    const int2 start = int2(params.x_start_min + int(gid.x), params.y_start_min + int(row));
    device Trajectory* best =
            results + (ulong(row) * params.search_width + ulong(gid.x)) * ulong(num_results);

    if (params.is_first_batch) {
        for (uint r = 0; r < num_results; ++r) {
            best[r] = Trajectory{0.0f, 0.0f, -FLT_MAX, 0.0f, INT_MAX, start.y, 0};
        }
    }

    // The list is sorted, so a trajectory has to beat the last entry to be added.
    float worst_lh = best[num_results - 1].lh;
    int worst_index = best[num_results - 1].x;

    float2 sums[KB_TRAJECTORY_BLOCK];
    int counts[KB_TRAJECTORY_BLOCK];

    for (uint t = 0; t < params.num_trajectories; ++t) {
        const uint k = t % KB_TRAJECTORY_BLOCK;
        const ulong block_start = ulong(t / KB_TRAJECTORY_BLOCK) * params.image.num_times;
        if (k == 0) {
            sum_trajectory_block(params.image, psi_phi, pixels + block_start, offsets + block_start, start, sums,
                                 counts);
        }
        const float psi_sum = sums[k].x;
        const float phi_sum = sums[k].y;
        const int num_seen = counts[k];
        if (num_seen < params.min_observations) continue;

        Trajectory trj;
        trj.vx = trajectories[t].vx;
        trj.vy = trajectories[t].vy;
        trj.lh = (phi_sum > 0.0f) ? (psi_sum / sqrt(phi_sum)) : -1.0f;
        trj.flux = (phi_sum > 0.0f) ? (psi_sum / phi_sum) : -1.0f;
        trj.x = start.x;  // Changed to the place in the list below.
        trj.y = start.y;
        trj.obs_count = num_seen;

        if (DO_SIGMAG) {
            if (trj.lh < params.min_lh) continue;
            apply_sigmag_filter(params, psi_phi, offsets + block_start, k, trj);
            if (trj.lh < params.min_lh) continue;
        }

        trj.x = trajectories[t].x;
        if (!is_better(trj, worst_lh, worst_index)) continue;
        for (uint r = 0; r < num_results; ++r) {
            if (is_better(trj, best[r].lh, best[r].x)) {
                const Trajectory displaced = best[r];
                best[r] = trj;
                trj = displaced;
            }
        }
        worst_lh = best[num_results - 1].lh;
        worst_index = best[num_results - 1].x;
    }

    if (params.is_last_batch) {
        for (uint r = 0; r < num_results; ++r) best[r].x = start.x;
    }
}

// Predict a pixel index exactly like Trajectory::get_x_index(): the position is computed in double
// precision, narrowed to float, and then floored. Returns -1 if it is far outside of any image.
inline int predict_index(int start, float velocity, ulong time) {
    if (!pixel_valid(velocity)) return -1;
    const ulong position = f64_add(f64_from_int(start), f64_mul(time, f64_from_float(velocity)));
    const float index = floor(f64_to_float(f64_add(position, f64_from_float(0.5f))));
    return (abs(index) < 1e9f) ? int(index) : -1;
}

/*
 * Read the psi and phi values, or why they are missing, along each trajectory at each time. One
 * thread per (time, trajectory). The times are the bits of doubles. The output has all of the psi
 * values and then all of the phi values of each trajectory, or one validity reason per time.
 */
kernel void gather_curves(constant MetalGatherParams& params [[buffer(0)]],
                          device const uchar* psi_phi [[buffer(1)]],
                          device const ulong* times [[buffer(2)]],
                          device const Trajectory* trajectories [[buffer(3)]],
                          device float* curves [[buffer(4)]],
                          device int* validity [[buffer(5)]],
                          uint2 gid [[thread_position_in_grid]]) {
    // These match InvalidPixelReason in common.h.
    constexpr int VALID = 0;
    constexpr int INVALID_BOUNDS = 1;
    constexpr int INVALID_MASK = 2;

    const ulong num_times = params.image.num_times;
    const ulong time_idx = gid.x;
    const ulong trj_idx = gid.y;
    const Trajectory trj = trajectories[trj_idx];
    const int x = predict_index(trj.x, trj.vx, times[time_idx]);
    const int y = predict_index(trj.y, trj.vy, times[time_idx]);

    float2 vals = float2(NAN);
    const bool in_bounds = uint(x) < params.image.width && uint(y) < params.image.height;
    if (in_bounds) {
        vals = read_psi_phi(params.image, psi_phi,
                            params.image.pixels_per_image * time_idx + ulong(y) * params.image.width + ulong(x));
    }
    const bool psi_valid = pixel_valid(vals.x);
    const bool phi_valid = pixel_valid(vals.y);

    if (params.write_validity) {
        validity[trj_idx * num_times + time_idx] =
                !in_bounds ? INVALID_BOUNDS : ((psi_valid && phi_valid) ? VALID : INVALID_MASK);
    } else {
        curves[2 * trj_idx * num_times + time_idx] = psi_valid ? vals.x : 0.0f;
        curves[(2 * trj_idx + 1) * num_times + time_idx] = phi_valid ? vals.y : 0.0f;
    }
}

/*
 * Compute the autocorrelation of the PSF and a band of rows of the image. Although we call this
 * convolve (by astronomy conventions) autocorrelation is a flipped version of convolution.
 */
kernel void convolve_psf(constant MetalConvolveParams& params [[buffer(0)]],
                         device const float* source_img [[buffer(1)]],
                         device float* result_img [[buffer(2)]],
                         device const float* psf [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
    const int x = int(gid.x);
    const int y = int(gid.y) + params.first_row;
    const ulong result_index = ulong(y) * ulong(params.width) + ulong(x);
    const float center = source_img[result_index];
    if (!pixel_valid(center)) {
        result_img[result_index] = center;  // Leave masked and NaN pixels alone.
        return;
    }

    // The part of the PSF that is inside of the image.
    const int radius = params.psf_radius;
    const int i_min = max(-radius, -x);
    const int i_max = min(radius, params.width - 1 - x);
    const int j_min = max(-radius, -y);
    const int j_max = min(radius, params.height - 1 - y);

    float sum = 0.0f;
    float psf_portion = 0.0f;
    for (int j = j_min; j <= j_max; ++j) {
        device const float* source_row = source_img + ulong(y + j) * ulong(params.width) + ulong(x + i_min);
        device const float* psf_row = psf + (j + radius) * params.psf_dim + (i_min + radius);
        for (int i = 0; i <= i_max - i_min; ++i) {
            const float current_pix = source_row[i];
            if (pixel_valid(current_pix)) {
                psf_portion += psf_row[i];
                sum += current_pix * psf_row[i];
            }
        }
    }
    result_img[result_index] = (psf_portion != 0.0f) ? (sum * params.psf_sum) / psf_portion : NAN;
}
