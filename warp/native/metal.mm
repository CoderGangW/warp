// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Metal (Apple GPU) runtime: shared-memory allocation, runtime compilation of generated
// Metal Shading Language modules, and kernel launches.

#include "warp.h"

#include "error.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <map>
#include <mutex>
#include <vector>

namespace {

struct MetalState {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;

    // Live allocations keyed by host address. Kernel arguments carry host addresses, so a
    // launch looks up the buffer containing each one to get the address the GPU uses.
    std::mutex mutex;
    std::map<uintptr_t, id<MTLBuffer>> buffers;
};

struct MetalModule {
    id<MTLLibrary> library;
    std::vector<id<MTLComputePipelineState>> kernels;
};

// Arguments up to this size are copied into the command buffer, the limit Metal documents for setBytes.
const size_t INLINE_ARGS_MAX_BYTES = 4096;

// Returns null where the backend cannot run. Kernels receive their arrays as GPU addresses
// stored in the argument struct, which needs Metal 3 (macOS 13).
MetalState* metal_state()
{
    static MetalState* state = []() -> MetalState* {
        if (@available(macOS 13.0, *)) {
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            if (device && [device supportsFamily:MTLGPUFamilyMetal3]) {
                id<MTLCommandQueue> queue = [device newCommandQueue];
                if (queue) {
                    MetalState* s = new MetalState();
                    s->device = device;
                    s->queue = queue;
                    return s;
                }
            }
        }
        return nullptr;
    }();
    return state;
}

// Returns the buffer containing host_address and the matching GPU address, or nil.
id<MTLBuffer> find_buffer(MetalState* state, uintptr_t host_address, uint64_t* gpu_address)
{
    std::lock_guard<std::mutex> lock(state->mutex);

    auto it = state->buffers.upper_bound(host_address);
    if (it == state->buffers.begin())
        return nil;
    --it;

    id<MTLBuffer> buffer = it->second;
    const uintptr_t offset = host_address - it->first;
    if (offset >= buffer.length)
        return nil;

    if (@available(macOS 13.0, *))
        *gpu_address = buffer.gpuAddress + offset;
    return buffer;
}

}  // namespace

void* wp_metal_get_context() { return metal_state(); }

const char* wp_metal_device_name()
{
    static char name[256] = "";
    if (MetalState* state = metal_state())
        snprintf(name, sizeof(name), "%s", state->device.name.UTF8String);
    return name;
}

// ponytail: one MTLBuffer per allocation, each at least a page. Sub-allocate from a heap if
// many small arrays make allocation time or memory use matter.
void* wp_metal_alloc(size_t s)
{
    MetalState* state = metal_state();
    if (!state || s == 0)
        return nullptr;

    @autoreleasepool {
        id<MTLBuffer> buffer = [state->device newBufferWithLength:s options:MTLResourceStorageModeShared];
        if (!buffer)
            return nullptr;

        void* ptr = buffer.contents;
        std::lock_guard<std::mutex> lock(state->mutex);
        state->buffers[(uintptr_t)ptr] = buffer;
        return ptr;
    }
}

void wp_metal_free(void* ptr)
{
    MetalState* state = metal_state();
    if (!state || !ptr)
        return;

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->buffers.erase((uintptr_t)ptr);
    }
}

void* wp_metal_load_module(const char* source_path, int fast_math)
{
    MetalState* state = metal_state();
    if (!state) {
        wp::set_error_string("Metal is not available");
        return nullptr;
    }

    @autoreleasepool {
        NSError* error = nil;
        NSString* source = [NSString stringWithContentsOfFile:@(source_path) encoding:NSUTF8StringEncoding error:&error];
        if (!source) {
            wp::set_error_string("Failed to read Metal source '%s'", source_path);
            return nullptr;
        }

        // Pin the language version: the default follows the SDK that the host executable was
        // linked against, so the same module would otherwise compile differently per Python build.
        // Metal enables fast math unless told otherwise, which would break Warp's default of
        // IEEE-compliant results that match the CPU.
        MTLCompileOptions* options = [MTLCompileOptions new];
        if (@available(macOS 13.0, *))
            options.languageVersion = MTLLanguageVersion3_0;
        if (@available(macOS 15.0, *))
            options.mathMode = fast_math ? MTLMathModeFast : MTLMathModeSafe;
        else
            options.fastMathEnabled = fast_math != 0;

        id<MTLLibrary> library = [state->device newLibraryWithSource:source options:options error:&error];
        if (!library) {
            wp::set_error_string("%s", error.localizedDescription.UTF8String);
            return nullptr;
        }

        MetalModule* module = new MetalModule();
        module->library = library;
        return module;
    }
}

void wp_metal_unload_module(void* module)
{
    @autoreleasepool {
        delete (MetalModule*)module;
    }
}

void* wp_metal_get_kernel(void* module, const char* name)
{
    MetalState* state = metal_state();
    if (!state || !module)
        return nullptr;

    @autoreleasepool {
        MetalModule* m = (MetalModule*)module;

        id<MTLFunction> function = [m->library newFunctionWithName:@(name)];
        if (!function) {
            wp::set_error_string("Metal kernel '%s' was not found in its module", name);
            return nullptr;
        }

        NSError* error = nil;
        id<MTLComputePipelineState> kernel = [state->device newComputePipelineStateWithFunction:function error:&error];
        if (!kernel) {
            wp::set_error_string(
                "Failed to create a Metal pipeline for kernel '%s': %s", name, error.localizedDescription.UTF8String
            );
            return nullptr;
        }

        m->kernels.push_back(kernel);
        return (__bridge void*)kernel;
    }
}

// ponytail: each launch commits its own command buffer and waits for it, so host code always
// sees finished results. Batch launches and synchronize on host access when launch overhead matters.
bool wp_metal_launch_kernel(
    void* kernel,
    size_t dim,
    const void* bounds,
    size_t bounds_size,
    const void* args,
    size_t args_size,
    const int* pointer_offsets,
    int pointer_count
)
{
    MetalState* state = metal_state();
    if (!state || !kernel) {
        wp::set_error_string("Metal is not available");
        return false;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel;

        // Rewrite the host addresses in a copy of the arguments with the addresses the GPU uses.
        std::vector<uint8_t> gpu_args((const uint8_t*)args, (const uint8_t*)args + args_size);
        std::vector<id<MTLBuffer>> used;
        for (int i = 0; i < pointer_count; ++i) {
            uint64_t address;
            memcpy(&address, gpu_args.data() + pointer_offsets[i], sizeof(address));
            if (!address)
                continue;

            uint64_t gpu_address = 0;
            id<MTLBuffer> buffer = find_buffer(state, (uintptr_t)address, &gpu_address);
            if (!buffer) {
                wp::set_error_string(
                    "Kernel argument pointer %p is not memory allocated on the Metal device", (void*)address
                );
                return false;
            }
            memcpy(gpu_args.data() + pointer_offsets[i], &gpu_address, sizeof(gpu_address));

            bool seen = false;
            for (id<MTLBuffer> b : used)
                seen = seen || b == buffer;
            if (!seen)
                used.push_back(buffer);
        }

        // The entry point always declares the argument buffer, so bind one even without arguments.
        if (gpu_args.empty())
            gpu_args.resize(8);

        id<MTLCommandBuffer> commands = [state->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
        [encoder setComputePipelineState:pipeline];
        [encoder setBytes:bounds length:bounds_size atIndex:0];
        if (gpu_args.size() <= INLINE_ARGS_MAX_BYTES) {
            [encoder setBytes:gpu_args.data() length:gpu_args.size() atIndex:1];
        } else {
            id<MTLBuffer> args_buffer = [state->device newBufferWithBytes:gpu_args.data()
                                                                    length:gpu_args.size()
                                                                   options:MTLResourceStorageModeShared];
            [encoder setBuffer:args_buffer offset:0 atIndex:1];
        }

        // Buffers reached through addresses in the arguments are not bound, so declare them.
        for (id<MTLBuffer> buffer : used)
            [encoder useResource:buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];

        [encoder dispatchThreads:MTLSizeMake(dim, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(pipeline.maxTotalThreadsPerThreadgroup, 1, 1)];
        [encoder endEncoding];
        [commands commit];
        [commands waitUntilCompleted];

        if (commands.error) {
            wp::set_error_string("Metal kernel launch failed: %s", commands.error.localizedDescription.UTF8String);
            return false;
        }
        return true;
    }
}
