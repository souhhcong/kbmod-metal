/*
 * metal_memory.mm
 *
 * The Metal device handling and the Metal implementation of kernel_memory.h.
 *
 * The rest of the code handles GPU memory as raw pointers, including pointers into the middle of
 * a block. A "GPU pointer" here is the host address of a shared MTLBuffer, and a table
 * of the live buffers maps it back to the buffer when a kernel needs it. Apple silicon has a single
 * memory for the CPU and GPU, so shared buffers cost the GPU nothing.
 */

#include "metal_context.h"

#include <cstring>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>

#include "../../common.h"
#include "../kernel_memory.h"
#include "metal_source.h"

namespace search {
namespace metal {

namespace {

struct Context {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    std::mutex mutex;  // Guards everything below.
    id<MTLLibrary> library = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    std::map<uintptr_t, id<MTLBuffer>> buffers;  // Keyed by the start address.

    Context() {
        @autoreleasepool {
            id<MTLDevice> candidate = MTLCreateSystemDefaultDevice();
            // Only Apple silicon (M1 and later) is supported.
            if (candidate == nil || ![candidate supportsFamily:MTLGPUFamilyApple7]) return;
            queue = [candidate newCommandQueue];
            if (queue != nil) device = candidate;
        }
    }
};

// Never destroyed, because Python can free GPU arrays after static destructors have run.
Context& context() {
    static Context* instance = new Context();
    return *instance;
}

std::string error_text(NSError* error) {
    return (error == nil) ? "unknown error" : std::string(error.localizedDescription.UTF8String);
}

// Call with the context's mutex held.
id<MTLLibrary> get_library(Context& ctx) {
    if (ctx.library != nil) return ctx.library;

    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
    options.languageVersion = MTLLanguageVersion3_0;
    options.preprocessorMacros = @{@"KBMOD_MAX_NUM_IMAGES" : @(MAX_NUM_IMAGES)};
    // The kernels need NaN support and exact rounding. See search_kernels.metal.
    if (@available(macOS 15.0, *)) {
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
    } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        options.fastMathEnabled = NO;
#pragma clang diagnostic pop
    }

    NSError* error = nil;
    ctx.library = [ctx.device newLibraryWithSource:@(KBMOD_METAL_SOURCE) options:options error:&error];
    if (ctx.library == nil) {
        throw std::runtime_error("Unable to compile the Metal kernels: " + error_text(error));
    }
    return ctx.library;
}

}  // namespace

id<MTLDevice> get_device() { return context().device; }

id<MTLComputePipelineState> get_pipeline(const std::string& name, int num_bytes, bool do_sigmag) {
    Context& ctx = context();
    if (ctx.device == nil) throw std::runtime_error("No supported Metal GPU found.");

    std::lock_guard<std::mutex> lock(ctx.mutex);
    const std::string key = name + "/" + std::to_string(num_bytes) + "/" + std::to_string(do_sigmag);
    auto found = ctx.pipelines.find(key);
    if (found != ctx.pipelines.end()) return found->second;

    @autoreleasepool {
        id<MTLLibrary> library = get_library(ctx);
        MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
        [constants setConstantValue:&num_bytes type:MTLDataTypeInt atIndex:0];
        [constants setConstantValue:&do_sigmag type:MTLDataTypeBool atIndex:1];

        NSError* error = nil;
        id<MTLFunction> function = [library newFunctionWithName:@(name.c_str())
                                                 constantValues:constants
                                                          error:&error];
        if (function == nil) {
            throw std::runtime_error("Unable to load Metal kernel " + name + ": " + error_text(error));
        }
        id<MTLComputePipelineState> pipeline = [ctx.device newComputePipelineStateWithFunction:function
                                                                                         error:&error];
        if (pipeline == nil) {
            throw std::runtime_error("Unable to build Metal kernel " + name + ": " + error_text(error));
        }
        ctx.pipelines[key] = pipeline;
        return pipeline;
    }
}

BufferRef find_buffer(const void* ptr, uint64_t num_bytes) {
    Context& ctx = context();
    const uintptr_t address = reinterpret_cast<uintptr_t>(ptr);

    std::lock_guard<std::mutex> lock(ctx.mutex);
    auto next = ctx.buffers.upper_bound(address);
    if (next != ctx.buffers.begin()) {
        auto found = std::prev(next);
        const uint64_t offset = address - found->first;
        const uint64_t length = found->second.length;
        if (offset <= length && num_bytes <= length - offset) return {found->second, (NSUInteger)offset};
    }
    throw std::runtime_error("Memory was not allocated on the GPU.");
}

double run_kernel(const std::string& description, id<MTLComputePipelineState> pipeline, MTLSize grid,
                  MTLSize threadgroup, void (^bind)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> commands = [context().queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        if (encoder == nil) throw std::runtime_error("GPU " + description + " launch failed.");

        [encoder setComputePipelineState:pipeline];
        bind(encoder);
        [encoder dispatchThreads:grid threadsPerThreadgroup:threadgroup];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];

        if (commands.status != MTLCommandBufferStatusCompleted) {
            throw std::runtime_error("GPU " + description + " failed: " + error_text(commands.error));
        }
        return commands.GPUEndTime - commands.GPUStartTime;
    }
}

} /* namespace metal */

// ---------------------------------------
// --- Device Information ----------------
// ---------------------------------------

int metal_device_count() { return (metal::get_device() == nil) ? 0 : 1; }

size_t gpu_total_memory() {
    // The GPU shares the system's memory. This is how much of it Metal recommends using.
    id<MTLDevice> device = metal::get_device();
    return (device == nil) ? 0 : device.recommendedMaxWorkingSetSize;
}

size_t gpu_free_memory() {
    id<MTLDevice> device = metal::get_device();
    if (device == nil) return 0;
    const size_t total = device.recommendedMaxWorkingSetSize;
    const size_t used = device.currentAllocatedSize;  // Only counts this process.
    return (used < total) ? (total - used) : 0;
}

void metal_print_stats() {
    std::cout << "\n----- Metal Debugging Log -----\n";
    id<MTLDevice> device = metal::get_device();
    if (device == nil) {
        std::cout << "No supported Metal GPU found.\n";
        return;
    }
    const double total_mb = gpu_total_memory() / 1048576.0;
    const double free_mb = gpu_free_memory() / 1048576.0;
    std::cout << "Device: " << device.name.UTF8String << "\n";
    std::cout << "Total Memory: " << total_mb << " MB\n";
    std::cout << "Used Memory: " << (total_mb - free_mb) << " MB\n";
    std::cout << "Free Memory: " << free_mb << " MB\n";
    std::cout << "Largest Allocation: " << device.maxBufferLength / 1048576.0 << " MB\n";
}

bool metal_check_gpu(size_t req_memory) {
    if (metal::get_device() == nil) {
        std::cout << "Unable to find a supported Metal GPU.\n";
        return false;
    }
    const size_t free_mem = gpu_free_memory();
    if (free_mem < req_memory) {
        std::cout << "Insufficient GPU memory free: " << free_mem / 1048576.0 << " MB\n";
        return false;
    }
    return true;
}

// ---------------------------------------
// --- Basic Memory Functions ------------
// ---------------------------------------

extern "C" void* allocate_gpu_block(uint64_t memory_size) {
    metal::Context& ctx = metal::context();
    if (ctx.device == nil) throw std::runtime_error("No supported Metal GPU found.");
    if (memory_size == 0) throw std::runtime_error("Unable to allocate an empty block of GPU memory.");
    if (memory_size > ctx.device.maxBufferLength) {
        throw std::runtime_error("Unable to allocate GPU memory (" + std::to_string(memory_size) +
                                 " bytes). The largest block that this GPU supports is " +
                                 std::to_string(ctx.device.maxBufferLength) + " bytes.");
    }

    @autoreleasepool {
        id<MTLBuffer> buffer = [ctx.device newBufferWithLength:memory_size
                                                       options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            metal_print_stats();
            throw std::runtime_error("Unable to allocate GPU memory (" + std::to_string(memory_size) +
                                     " bytes).");
        }
        std::lock_guard<std::mutex> lock(ctx.mutex);
        ctx.buffers[reinterpret_cast<uintptr_t>(buffer.contents)] = buffer;
        return buffer.contents;
    }
}

extern "C" void free_gpu_block(void* gpu_ptr) {
    if (gpu_ptr == nullptr) return;  // Nothing to free if the pointer is null.
    metal::Context& ctx = metal::context();
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(ctx.mutex);
        if (ctx.buffers.erase(reinterpret_cast<uintptr_t>(gpu_ptr)) == 0) {
            // Print an error message instead of throwing an exception, since we are
            // often calling this from a destructor.
            std::cout << "Unable to free GPU memory: unknown block.\n";
        }
    }
}

extern "C" void copy_block_to_gpu(void* cpu_ptr, void* gpu_ptr, uint64_t memory_size) {
    if (cpu_ptr == nullptr) throw std::runtime_error("Invalid CPU pointer");
    if (gpu_ptr == nullptr) throw std::runtime_error("Invalid GPU pointer");
    metal::find_buffer(gpu_ptr, memory_size);  // Checks the bounds.
    std::memcpy(gpu_ptr, cpu_ptr, memory_size);
}

extern "C" void copy_block_to_cpu(void* cpu_ptr, void* gpu_ptr, uint64_t memory_size) {
    if (cpu_ptr == nullptr) throw std::runtime_error("Invalid CPU pointer");
    if (gpu_ptr == nullptr) throw std::runtime_error("Invalid GPU pointer");
    metal::find_buffer(gpu_ptr, memory_size);  // Checks the bounds.
    std::memcpy(cpu_ptr, gpu_ptr, memory_size);
}

} /* namespace search */
