/*
 * metal_shared.h
 *
 * The parameter blocks passed from the host to the Metal kernels. This file is compiled twice:
 * as C++ by the host code and as Metal Shading Language, where CMake pastes it in front of
 * search_kernels.metal. Use only fixed-size 4 and 8 byte scalars, with the 8 byte ones first, so
 * that both compilers give the structs the same layout.
 */

#ifndef KBMOD_METAL_SHARED_H_
#define KBMOD_METAL_SHARED_H_

#ifdef __METAL_VERSION__
typedef ulong kb_u64;
typedef uint kb_u32;
typedef int kb_i32;
#else
#include <cstdint>
typedef uint64_t kb_u64;
typedef uint32_t kb_u32;
typedef int32_t kb_i32;
#endif

// The number of trajectories that the search evaluates together, one image at a time. The host puts
// trajectories with similar velocities in the same block, so that they read the same part of an
// image, which then comes from the cache. Their sums all have to fit in registers.
#define KB_TRAJECTORY_BLOCK 8

// How far each trajectory in a block has moved from its start, in pixels, at the time of one image.
// This is in two tables, because only MetalBlockPixels is needed when all of the pixels are in the
// image. That is most of the time, and reading less data makes the search faster.
struct MetalBlockPixels {
    // The bounding box of the offsets, so that a single test can show that all of them are in the
    // image or that none of them are.
    kb_i32 x_min;
    kb_i32 y_min;
    kb_i32 x_max;
    kb_i32 y_max;
    kb_i32 pixel[KB_TRAJECTORY_BLOCK];  // y * width + x. Only valid if the pixel is in the image.
};

struct MetalBlockOffsets {
    kb_i32 x[KB_TRAJECTORY_BLOCK];
    kb_i32 y[KB_TRAJECTORY_BLOCK];
};

// The layout and encoding of the psi/phi array.
struct MetalPsiPhiInfo {
    kb_u64 pixels_per_image;
    kb_u32 num_times;
    kb_u32 width;
    kb_u32 height;
    float psi_min_val;
    float psi_scale;
    float phi_min_val;
    float phi_scale;
    kb_u32 padding;
};

// The parameters of one dispatch of search_trajectories, which evaluates a batch of
// trajectories for a band of rows of the search space.
struct MetalSearchParams {
    MetalPsiPhiInfo image;

    // The search space. Rows are relative to y_start_min.
    kb_i32 x_start_min;
    kb_i32 y_start_min;
    kb_u32 search_width;
    kb_u32 first_row;

    // The trajectory batch.
    kb_u32 num_trajectories;
    kb_u32 is_first_batch;  // Non-zero if the results need to be initialized.
    kb_u32 is_last_batch;   // Non-zero if the results need to be finished.
    kb_u32 padding;

    // Filtering.
    kb_u32 results_per_pixel;
    kb_i32 min_observations;
    float min_lh;
    float sgl_L;
    float sgl_H;
    float sigmag_coeff;
};

// The parameters of one dispatch of gather_curves.
struct MetalGatherParams {
    MetalPsiPhiInfo image;
    kb_u32 write_validity;  // Non-zero to write the validity reasons instead of the curves.
    kb_u32 padding;
};

// The parameters of one dispatch of convolve_psf, which computes a band of rows.
struct MetalConvolveParams {
    kb_i32 width;
    kb_i32 height;
    kb_i32 first_row;
    kb_i32 psf_radius;
    kb_i32 psf_dim;
    float psf_sum;
};

#endif /* KBMOD_METAL_SHARED_H_ */
