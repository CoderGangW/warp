// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Metal (Apple GPU) runtime: shared-memory allocation, runtime compilation of generated
// Metal Shading Language modules, and kernel launches.
//
// Launches do not wait for the GPU: they are encoded into a command buffer that is committed
// in batches. Arrays live in memory that the host reads and writes directly, so host code that
// is about to touch array memory calls wp_metal_synchronize() first, which the Python side does
// for every such operation.
//
// A graph capture records the launches, fills and copies instead of encoding them. Launching the
// graph encodes what it recorded, without the work that Python does for every launch.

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

// What a launch, a fill or a copy encodes for the GPU. A graph keeps the commands that were
// issued while it was captured.
struct MetalCommand {
    enum Kind {
        KERNEL,  // runs a kernel
        PATTERN,  // repeats a value over a range, with a kernel of fill_pipeline()
        FILL,  // sets the bytes of a range to a value
        COPY,  // copies a range
    };
    Kind kind;

    // KERNEL and PATTERN
    id<MTLComputePipelineState> pipeline;
    NSUInteger threads = 0;
    NSUInteger group_size = 0;
    std::vector<uint8_t> bounds;  // the launch bounds of a KERNEL
    std::vector<uint8_t> args;  // the arguments of a KERNEL, with the addresses the GPU uses, or the value of a PATTERN
    uint32_t count = 0;  // the words or the bytes of the value of a PATTERN, whichever its kernel writes
    id<MTLBuffer> args_buffer;  // holds arguments that are too large to copy into the command buffer

    // The buffers that a KERNEL reaches through the addresses in its arguments, the destination of
    // a PATTERN or a FILL, or the destination and the source of a COPY.
    std::vector<id<MTLBuffer>> buffers;
    size_t offset = 0;  // of the range in the destination
    size_t source_offset = 0;
    size_t size = 0;  // bytes of a FILL or a COPY
    uint8_t value = 0;  // of a FILL
};

struct MetalGraph {
    std::vector<MetalCommand> commands;
};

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

    // The kernels that fill memory with a value, see fill_pipeline().
    id<MTLComputePipelineState> fill[2];
    bool fill_compiled = false;

    // The graph that records commands instead of the GPU running them, between
    // wp_metal_capture_begin() and wp_metal_capture_end().
    MetalGraph* capture = nullptr;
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

// Returns the kernel that repeats a pattern over a buffer, of which each thread writes a 4-byte
// word or else a byte, or nil if it does not compile, in which case the host fills. The caller
// holds the mutex.
id<MTLComputePipelineState> fill_pipeline(MetalState* state, bool bytes)
{
    if (!state->fill_compiled) {
        state->fill_compiled = true;

        NSString* source = @"#define FILL(name, type) \\\n"
                            "    kernel void name(device type* dest [[buffer(0)]], constant type* pattern [[buffer(1)]], \\\n"
                            "                     constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) \\\n"
                            "    { \\\n"
                            "        dest[i] = pattern[i % count]; \\\n"
                            "    }\n"
                            "FILL(wp_fill_words, uint)\n"
                            "FILL(wp_fill_bytes, uchar)\n";
        MTLCompileOptions* options = [MTLCompileOptions new];
        if (@available(macOS 13.0, *))
            options.languageVersion = MTLLanguageVersion3_0;

        NSError* error = nil;
        id<MTLLibrary> library = [state->device newLibraryWithSource:source options:options error:&error];
        for (int i = 0; i < 2; ++i) {
            id<MTLFunction> function = [library newFunctionWithName:i ? @"wp_fill_bytes" : @"wp_fill_words"];
            if (function)
                state->fill[i] = [state->device newComputePipelineStateWithFunction:function error:&error];
        }
    }
    return state->fill[bytes];
}

// Encodes a command into the open command buffer, after the commands before it, and commits the
// command buffer when that is due. The caller holds the mutex.
void encode(MetalState* state, const MetalCommand& command)
{
    if (command.kind == MetalCommand::FILL || command.kind == MetalCommand::COPY) {
        id<MTLBlitCommandEncoder> encoder = begin_blit(state);
        if (command.kind == MetalCommand::FILL) {
            [encoder fillBuffer:command.buffers[0] range:NSMakeRange(command.offset, command.size) value:command.value];
        } else {
            [encoder copyFromBuffer:command.buffers[1]
                       sourceOffset:command.source_offset
                           toBuffer:command.buffers[0]
                  destinationOffset:command.offset
                               size:command.size];
        }
        [encoder endEncoding];
    } else {
        begin_commands(state);
        if (!state->compute)
            state->compute = [state->open computeCommandEncoder];

        id<MTLComputeCommandEncoder> encoder = state->compute;
        [encoder setComputePipelineState:command.pipeline];
        if (command.kind == MetalCommand::KERNEL) {
            [encoder setBytes:command.bounds.data() length:command.bounds.size() atIndex:0];
            if (command.args_buffer)
                [encoder setBuffer:command.args_buffer offset:0 atIndex:1];
            else
                [encoder setBytes:command.args.data() length:command.args.size() atIndex:1];

            // Buffers reached through addresses in the arguments are not bound, so declare them.
            for (id<MTLBuffer> buffer : command.buffers)
                [encoder useResource:buffer usage:MTLResourceUsageRead | MTLResourceUsageWrite];
        } else {
            [encoder setBuffer:command.buffers[0] offset:command.offset atIndex:0];
            [encoder setBytes:command.args.data() length:command.args.size() atIndex:1];
            [encoder setBytes:&command.count length:sizeof(command.count) atIndex:2];
        }
        [encoder dispatchThreads:MTLSizeMake(command.threads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(command.group_size, 1, 1)];
    }

    for (id<MTLBuffer> buffer : command.buffers)
        [state->open_buffers addObject:buffer];
    if (command.args_buffer)
        [state->open_buffers addObject:command.args_buffer];
    commit_if_due(state);
}

// Records the command in the graph that is being captured, or else encodes it for the GPU.
void submit(MetalState* state, MetalCommand&& command)
{
    std::lock_guard<std::mutex> lock(state->mutex);
    if (state->capture)
        state->capture->commands.push_back(std::move(command));
    else
        encode(state, command);
}

// Waits for the kernels that were launched, before the host does a fill or a copy that the GPU
// cannot do. A graph records only what the GPU does, so such an operation fails during a capture,
// where it would be missing from every launch of the graph.
bool wait_for_host(MetalState* state, const char* operation)
{
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        if (state->capture) {
            wp::set_error_string(
                "Graph capture cannot record this %s, which the host has to do: the GPU fills with values of up to "
                "%d bytes, and copies ranges of whole 4-byte words that do not overlap",
                operation, (int)INLINE_ARGS_MAX_BYTES
            );
            return false;
        }
    }
    return wp_metal_synchronize();
}

// Queues a kernel that fills array memory with copies of a value. Returns false where the host
// has to fill instead: the memory is not that of an array, the value does not fit into a command
// buffer, or the kernel does not compile.
bool fill_with_kernel(MetalState* state, void* dest, const uint8_t* value, size_t value_size, size_t count)
{
    const size_t n = value_size * count;

    MetalCommand command;
    command.kind = MetalCommand::PATTERN;
    id<MTLBuffer> buffer = find_range(state, dest, n, &command.offset);
    if (!buffer)
        return false;

    // A thread writes a word where the range is made of whole words, and a byte elsewhere.
    const size_t unit = command.offset % 4 == 0 && n % 4 == 0 ? 4 : 1;

    // the shortest run of whole units that holds whole values
    size_t pattern_size = value_size;
    while (pattern_size % unit != 0)
        pattern_size += value_size;
    if (pattern_size > INLINE_ARGS_MAX_BYTES || n / unit > UINT32_MAX)
        return false;

    command.args.resize(pattern_size);
    for (size_t i = 0; i < pattern_size; ++i)
        command.args[i] = value[i % value_size];
    command.count = (uint32_t)(pattern_size / unit);
    {
        std::lock_guard<std::mutex> lock(state->mutex);
        command.pipeline = fill_pipeline(state, unit == 1);
    }
    if (!command.pipeline)
        return false;

    command.threads = n / unit;
    command.group_size = threadgroup_size(command.pipeline);
    command.buffers.push_back(buffer);
    submit(state, std::move(command));
    return true;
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
// ranges of whole 4-byte words, and a kernel fills the others.
bool wp_metal_memset(void* dest, int value, size_t n)
{
    MetalState* state = metal_state();
    if (!state || !dest || n == 0)
        return true;

    @autoreleasepool {
        MetalCommand command;
        command.kind = MetalCommand::FILL;
        command.size = n;
        command.value = (uint8_t)value;

        id<MTLBuffer> buffer = find_range(state, dest, n, &command.offset);
        if (buffer && command.offset % 4 == 0 && n % 4 == 0) {
            command.buffers.push_back(buffer);
            submit(state, std::move(command));
            return true;
        }

        if (fill_with_kernel(state, dest, &command.value, 1, n))
            return true;
        if (!wait_for_host(state, "fill"))
            return false;
        memset(dest, value, n);
        return true;
    }
}

// Fills array memory with copies of a value, in order with the kernels that were launched. A
// kernel repeats the value over the range. The host fills after it has waited where the kernel
// cannot, see fill_with_kernel().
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
        if (fill_with_kernel(state, dest, bytes, value_size, count))
            return true;
        if (!wait_for_host(state, "fill"))
            return false;
        wp_memtile_host(dest, value, value_size, count);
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
        MetalCommand command;
        command.kind = MetalCommand::COPY;
        command.size = n;

        id<MTLBuffer> dest_buffer = find_range(state, dest, n, &command.offset);
        id<MTLBuffer> src_buffer = find_range(state, src, n, &command.source_offset);

        const bool words = command.offset % 4 == 0 && command.source_offset % 4 == 0 && n % 4 == 0;
        const bool overlap = dest_buffer == src_buffer && command.offset < command.source_offset + n
            && command.source_offset < command.offset + n;
        if (!dest_buffer || !src_buffer || !words || overlap) {
            if (!wait_for_host(state, "copy"))
                return false;
            memmove(dest, src, n);
            return true;
        }

        command.buffers.push_back(dest_buffer);
        command.buffers.push_back(src_buffer);
        submit(state, std::move(command));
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
        MetalCommand command;
        command.kind = MetalCommand::KERNEL;
        command.pipeline = (__bridge id<MTLComputePipelineState>)kernel;
        command.threads = dim;

        // The threads of a block cooperate through threadgroup memory and barriers, so a block is a threadgroup.
        command.group_size = threadgroup_size(command.pipeline);
        if (block_dim > 1) {
            if ((NSUInteger)block_dim > command.pipeline.maxTotalThreadsPerThreadgroup) {
                wp::set_error_string(
                    "block_dim=%d exceeds the %lu threads that a threadgroup of this kernel can have", block_dim,
                    (unsigned long)command.pipeline.maxTotalThreadsPerThreadgroup
                );
                return false;
            }
            command.group_size = (NSUInteger)block_dim;
        }

        // Rewrite the host addresses in a copy of the arguments with the addresses the GPU uses.
        command.bounds.assign((const uint8_t*)bounds, (const uint8_t*)bounds + bounds_size);
        command.args.assign((const uint8_t*)args, (const uint8_t*)args + args_size);
        for (int i = 0; i < pointer_count; ++i) {
            uint64_t address;
            memcpy(&address, command.args.data() + pointer_offsets[i], sizeof(address));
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
            memcpy(command.args.data() + pointer_offsets[i], &gpu_address, sizeof(gpu_address));

            bool seen = false;
            for (id<MTLBuffer> b : command.buffers)
                seen = seen || b == buffer;
            if (!seen)
                command.buffers.push_back(buffer);
        }

        // The entry point always declares the argument buffer, so bind one even without arguments.
        if (command.args.empty())
            command.args.resize(8);
        if (command.args.size() > INLINE_ARGS_MAX_BYTES) {
            command.args_buffer = [state->device newBufferWithBytes:command.args.data()
                                                             length:command.args.size()
                                                            options:MTLResourceStorageModeShared];
        }

        submit(state, std::move(command));
        return true;
    }
}

void* wp_metal_capture_begin()
{
    MetalState* state = metal_state();
    if (!state)
        return nullptr;

    std::lock_guard<std::mutex> lock(state->mutex);
    state->capture = new MetalGraph();
    return state->capture;
}

void wp_metal_capture_end()
{
    if (MetalState* state = metal_state()) {
        std::lock_guard<std::mutex> lock(state->mutex);
        state->capture = nullptr;
    }
}

// Queues the commands of a graph like the launches, fills and copies that it recorded.
bool wp_metal_graph_launch(void* graph)
{
    MetalState* state = metal_state();
    if (!state || !graph) {
        wp::set_error_string("Metal is not available");
        return false;
    }

    @autoreleasepool {
        std::lock_guard<std::mutex> lock(state->mutex);
        for (const MetalCommand& command : ((MetalGraph*)graph)->commands)
            encode(state, command);
        return true;
    }
}

// Commands of the graph that are queued keep the buffers that they use.
void wp_metal_graph_destroy(void* graph)
{
    @autoreleasepool {
        delete (MetalGraph*)graph;
    }
}
