/*
 * metal_context.h
 *
 * Access to the Metal device, shared by the Objective-C++ files of the Metal backend. The rest of
 * the code uses kernel_memory.h, which has no Objective-C in it.
 */

#ifndef KBMOD_METAL_CONTEXT_H_
#define KBMOD_METAL_CONTEXT_H_

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <string>

namespace search {
namespace metal {

// A location inside of a Metal buffer.
struct BufferRef {
    id<MTLBuffer> buffer;
    NSUInteger offset;
};

// The GPU, or nil if there is none that this backend supports.
id<MTLDevice> get_device();

// Get the pipeline for a kernel function, compiling it the first time. The last two parameters
// set the kernel's function constants. Throws std::runtime_error on failure.
id<MTLComputePipelineState> get_pipeline(const std::string& name, int num_bytes = 4, bool do_sigmag = false);

// Find the buffer that holds the memory [ptr, ptr + num_bytes), which must
// have come from allocate_gpu_block(). Throws std::runtime_error if there is none.
BufferRef find_buffer(const void* ptr, uint64_t num_bytes);

// Encode and run one compute dispatch and wait for it to finish. Returns the time it took on
// the GPU in seconds. Throws std::runtime_error (with the description) if it fails.
double run_kernel(const std::string& description, id<MTLComputePipelineState> pipeline, MTLSize grid,
                  MTLSize threadgroup, void (^bind)(id<MTLComputeCommandEncoder>));

} /* namespace metal */
} /* namespace search */

#endif /* KBMOD_METAL_CONTEXT_H_ */
