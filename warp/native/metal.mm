// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Metal (Apple GPU) runtime: shared-memory allocation, runtime compilation of generated
// Metal Shading Language modules, and kernel launches.
//
// Launches do not wait for the GPU: they are encoded into a command buffer that is committed
// in batches. Arrays live in memory that the host reads and writes directly, so host code that
// is about to touch array memory calls wp_metal_synchronize() first, which the Python side does
// for every such operation.

#include "warp.h"

#include "error.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace {

struct MetalState {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;

    // Guards everything below.
    std::mutex mutex;

    // Live allocations keyed by host address. Kernel arguments carry host addresses, so a
    // launch looks up the buffer containing each one to get the address the GPU uses.
    std::map<uintptr_t, id<MTLBuffer>> buffers;

    // Launches and fills are encoded into this command buffer until it is committed, see
    // commit_if_due(). The GPU starts on a command buffer only once it is committed.
    id<MTLCommandBuffer> open;
    id<MTLComputeCommandEncoder> compute;  // the compute pass of the open command buffer, if one is open
    NSMutableArray<id<MTLBuffer>>* open_buffers;  // what the open command buffer uses, kept alive until it has run
    int open_commands;

    // The last command buffer committed, or nil when the GPU is known to be idle. The queue
    // runs command buffers in the order they were committed, so waiting for this one waits
    // for all of them.
    id<MTLCommandBuffer> pending;

    // The first error of a command buffer since the last synchronization, which reports it.
    std::string pending_error;

    // The kernel that fills memory with a value, see fill_pipeline().
    id<MTLComputePipelineState> fill;
    bool fill_failed = false;
};

struct MetalModule {
    id<MTLLibrary> library;
    std::vector<id<MTLComputePipelineState>> kernels;
};

// The most commands that one command buffer collects while the GPU is busy.
const int BATCH_MAX_COMMANDS = 64;

// The most threads that form one threadgroup in a launch whose blocks are single threads. Such a
// launch uses no threadgroup memory, so the size only affects scheduling: a launch of few, large
// groups runs slower than the same launch in more groups, and much smaller groups cost more to
// schedule. The environment variable WARP_METAL_THREADGROUP_SIZE replaces it, since the best size
// depends on the GPU. A launch with larger blocks makes each block a threadgroup instead.
const NSUInteger THREADGROUP_SIZE = 128;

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

// Returns the buffer that holds the n bytes from host_address, and their offset in it, or nil.
id<MTLBuffer> find_range(MetalState* state, const void* host_address, size_t n, size_t* offset)
{
    std::lock_guard<std::mutex> lock(state->mutex);

    auto it = state->buffers.upper_bound((uintptr_t)host_address);
    if (it == state->buffers.begin())
        return nil;
    --it;

    *offset = (uintptr_t)host_address - it->first;
    return *offset + n <= it->second.length ? it->second : nil;
}

NSUInteger threadgroup_size(id<MTLComputePipelineState> pipeline)
{
    static const NSUInteger size = []() -> NSUInteger {
        const char* value = getenv("WARP_METAL_THREADGROUP_SIZE");
        const long requested = value ? atol(value) : 0;
        return requested > 0 ? (NSUInteger)requested : THREADGROUP_SIZE;
    }();
    return std::min(size, pipeline.maxTotalThreadsPerThreadgroup);
}

// Makes sure a command buffer is open for encoding. The caller holds the mutex.
void begin_commands(MetalState* state)
{
    if (state->open)
        return;

    state->open = [state->queue commandBuffer];
    state->open_buffers = [NSMutableArray array];
    state->open_commands = 0;

    // The handler keeps the buffers alive until the commands have run, which may be after the
    // arrays were freed, and records a failure for the next synchronization to report.
    NSMutableArray<id<MTLBuffer>>* retained = state->open_buffers;
    [state->open addCompletedHandler:^(id<MTLCommandBuffer> completed) {
        (void)retained;
        if (completed.error) {
            std::lock_guard<std::mutex> lock(state->mutex);
            if (state->pending_error.empty())
                state->pending_error = completed.error.localizedDescription.UTF8String;
        }
    }];
}

// Hands the open command buffer to the GPU. The caller holds the mutex.
void commit_commands(MetalState* state)
{
    if (!state->open)
        return;

    if (state->compute) {
        [state->compute endEncoding];
        state->compute = nil;
    }
    [state->open commit];
    state->pending = state->open;
    state->open = nil;
    state->open_buffers = nil;
    state->open_commands = 0;
}

// Commits the open command buffer if the GPU has nothing left to do, so that it starts right
// away, or if the batch is full. While the GPU is busy, commands collect in one command buffer,
// which costs less than committing each. The caller holds the mutex.
void commit_if_due(MetalState* state)
{
    const bool idle = !state->pending || state->pending.status >= MTLCommandBufferStatusCompleted;
    if (idle || ++state->open_commands >= BATCH_MAX_COMMANDS)
        commit_commands(state);
}

// Starts a blit pass in the open command buffer, after the compute pass that may be open in it.
// The caller holds the mutex and ends the pass.
id<MTLBlitCommandEncoder> begin_blit(MetalState* state)
{
    begin_commands(state);
    if (state->compute) {
        [state->compute endEncoding];
        state->compute = nil;
    }
    return [state->open blitCommandEncoder];
}

// Returns the kernel that repeats a pattern of 4-byte words over a buffer, or nil if it does not
// compile, in which case the host fills. The caller holds the mutex.
id<MTLComputePipelineState> fill_pipeline(MetalState* state)
{
    if (state->fill || state->fill_failed)
        return state->fill;

    NSString* source = @"kernel void wp_fill(device uint* dest [[buffer(0)]], constant uint* pattern [[buffer(1)]],\n"
                        "                    constant uint& words [[buffer(2)]], uint i [[thread_position_in_grid]])\n"
                        "{\n"
                        "    dest[i] = pattern[i % words];\n"
                        "}\n";
    MTLCompileOptions* options = [MTLCompileOptions new];
    if (@available(macOS 13.0, *))
        options.languageVersion = MTLLanguageVersion3_0;

    NSError* error = nil;
    id<MTLLibrary> library = [state->device newLibraryWithSource:source options:options error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"wp_fill"];
    if (function)
        state->fill = [state->device newComputePipelineStateWithFunction:function error:&error];
    state->fill_failed = !state->fill;
    return state->fill;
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

size_t wp_metal_max_threadgroup_memory()
{
    MetalState* state = metal_state();
    return state ? state->device.maxThreadgroupMemoryLength : 0;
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

// Kernels that were launched may still use the memory. Each launch keeps the buffers it uses
// alive until it has run, so the memory is released once the GPU is done with it.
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

// Fills array memory with a byte value, in order with the kernels that were launched. The GPU
// does the fill so that the host does not have to wait for those kernels first. Metal fills
// ranges of whole 4-byte words, so other ranges are filled by the host after it has waited.
bool wp_metal_memset(void* dest, int value, size_t n)
{
    MetalState* state = metal_state();
    if (!state || !dest || n == 0)
        return true;

    @autoreleasepool {
        size_t offset = 0;
        id<MTLBuffer> buffer = find_range(state, dest, n, &offset);
        if (!buffer || offset % 4 != 0 || n % 4 != 0) {
            if (!wp_metal_synchronize())
                return false;
            memset(dest, value, n);
            return true;
        }

        std::lock_guard<std::mutex> lock(state->mutex);
        id<MTLBlitCommandEncoder> encoder = begin_blit(state);
        [encoder fillBuffer:buffer range:NSMakeRange(offset, n) value:(uint8_t)value];
        [encoder endEncoding];
        [state->open_buffers addObject:buffer];
        commit_if_due(state);
        return true;
    }
}

// Fills array memory with copies of a value, in order with the kernels that were launched. A
// kernel repeats the value over ranges of whole 4-byte words. The host fills other ranges after
// it has waited.
bool wp_metal_memtile(void* dest, const void* value, size_t value_size, size_t count)
{
    MetalState* state = metal_state();
    if (!state || !dest || !value || value_size == 0 || count == 0)
        return true;

    const uint8_t* bytes = (const uint8_t*)value;
    bool uniform = true;
    for (size_t i = 1; i < value_size; ++i)
        uniform = uniform && bytes[i] == bytes[0];
    const size_t n = value_size * count;
    if (uniform)
        return wp_metal_memset(dest, bytes[0], n);

    @autoreleasepool {
        // the shortest run of whole words that holds whole values
        std::vector<uint8_t> pattern(value_size % 4 == 0 ? value_size : value_size % 2 == 0 ? 2 * value_size : 4 * value_size);
        for (size_t i = 0; i < pattern.size(); ++i)
            pattern[i] = bytes[i % value_size];
        const uint32_t words = (uint32_t)(pattern.size() / 4);

        size_t offset = 0;
        id<MTLBuffer> buffer = find_range(state, dest, n, &offset);
        id<MTLComputePipelineState> pipeline = nil;
        if (buffer && offset % 4 == 0 && n % 4 == 0 && n / 4 <= UINT32_MAX && pattern.size() <= INLINE_ARGS_MAX_BYTES) {
            std::lock_guard<std::mutex> lock(state->mutex);
            pipeline = fill_pipeline(state);
        }
        if (!pipeline) {
            if (!wp_metal_synchronize())
                return false;
            wp_memtile_host(dest, value, value_size, count);
            return true;
        }

        std::lock_guard<std::mutex> lock(state->mutex);
        begin_commands(state);
        if (!state->compute)
            state->compute = [state->open computeCommandEncoder];

        id<MTLComputeCommandEncoder> encoder = state->compute;
        [encoder setComputePipelineState:pipeline];
        [encoder setBuffer:buffer offset:offset atIndex:0];
        [encoder setBytes:pattern.data() length:pattern.size() atIndex:1];
        [encoder setBytes:&words length:sizeof(words) atIndex:2];
        [encoder dispatchThreads:MTLSizeMake(n / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(threadgroup_size(pipeline), 1, 1)];
        [state->open_buffers addObject:buffer];
        commit_if_due(state);
        return true;
    }
}

// Copies array memory, in order with the kernels that were launched. The GPU copies ranges of
// whole 4-byte words. The host copies other ranges, and ranges that overlap, after it has waited.
bool wp_metal_memcpy(void* dest, const void* src, size_t n)
{
    MetalState* state = metal_state();
    if (!state || !dest || !src || n == 0)
        return true;

    @autoreleasepool {
        size_t dest_offset = 0;
        size_t src_offset = 0;
        id<MTLBuffer> dest_buffer = find_range(state, dest, n, &dest_offset);
        id<MTLBuffer> src_buffer = find_range(state, src, n, &src_offset);

        const bool words = dest_offset % 4 == 0 && src_offset % 4 == 0 && n % 4 == 0;
        const bool overlap = dest_buffer == src_buffer && dest_offset < src_offset + n && src_offset < dest_offset + n;
        if (!dest_buffer || !src_buffer || !words || overlap) {
            if (!wp_metal_synchronize())
                return false;
            memmove(dest, src, n);
            return true;
        }

        std::lock_guard<std::mutex> lock(state->mutex);
        id<MTLBlitCommandEncoder> encoder = begin_blit(state);
        [encoder copyFromBuffer:src_buffer sourceOffset:src_offset toBuffer:dest_buffer destinationOffset:dest_offset size:n];
        [encoder endEncoding];
        [state->open_buffers addObject:src_buffer];
        [state->open_buffers addObject:dest_buffer];
        commit_if_due(state);
        return true;
    }
}

bool wp_metal_synchronize()
{
    MetalState* state = metal_state();
    if (!state)
        return true;

    @autoreleasepool {
        // The completion handler takes the mutex, so the wait happens without it.
        id<MTLCommandBuffer> pending;
        {
            std::lock_guard<std::mutex> lock(state->mutex);
            commit_commands(state);
            pending = state->pending;
        }
        if (pending)
            [pending waitUntilCompleted];

        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->pending == pending)
            state->pending = nil;
        if (state->pending_error.empty())
            return true;

        wp::set_error_string("Metal kernel launch failed: %s", state->pending_error.c_str());
        state->pending_error.clear();
        return false;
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

bool wp_metal_launch_kernel(
    void* kernel,
    size_t dim,
    const void* bounds,
    size_t bounds_size,
    const void* args,
    size_t args_size,
    const int* pointer_offsets,
    int pointer_count,
    int block_dim
)
{
    MetalState* state = metal_state();
    if (!state || !kernel) {
        wp::set_error_string("Metal is not available");
        return false;
    }

    @autoreleasepool {
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel;

        // The threads of a block cooperate through threadgroup memory and barriers, so a block is a threadgroup.
        NSUInteger group_size = threadgroup_size(pipeline);
        if (block_dim > 1) {
            if ((NSUInteger)block_dim > pipeline.maxTotalThreadsPerThreadgroup) {
                wp::set_error_string(
                    "block_dim=%d exceeds the %lu threads that a threadgroup of this kernel can have", block_dim,
                    (unsigned long)pipeline.maxTotalThreadsPerThreadgroup
                );
                return false;
            }
            group_size = (NSUInteger)block_dim;
        }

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

        std::lock_guard<std::mutex> lock(state->mutex);
        begin_commands(state);
        if (!state->compute)
            state->compute = [state->open computeCommandEncoder];

        id<MTLComputeCommandEncoder> encoder = state->compute;
        [encoder setComputePipelineState:pipeline];
        [encoder setBytes:bounds length:bounds_size atIndex:0];
        if (gpu_args.size() <= INLINE_ARGS_MAX_BYTES) {
            [encoder setBytes:gpu_args.data() length:gpu_args.size() atIndex:1];
        } else {
            id<MTLBuffer> args_buffer = [state->device newBufferWithBytes:gpu_args.data()
                                                                    length:gpu_args.size()
                                                                   options:MTLResourceStorageModeShared];
            [encoder setBuffer:args_buffer offset:0 atIndex:1];
            [state->open_buffers addObject:args_buffer];
        }

        // Buffers reached through addresses in the arguments are not bound, so declare them.
        for (id<MTLBuffer> buffer : used) {
            [encoder useResource:buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [state->open_buffers addObject:buffer];
        }

        [encoder dispatchThreads:MTLSizeMake(dim, 1, 1) threadsPerThreadgroup:MTLSizeMake(group_size, 1, 1)];
        commit_if_due(state);
        return true;
    }
}
