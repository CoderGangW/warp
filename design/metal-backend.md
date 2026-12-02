# Metal Backend

**Status**: In Progress

## Motivation

Warp runs kernels on CPUs and on CUDA GPUs. On Apple Silicon only the CPU device exists, so
simulation stacks built on Warp, such as MuJoCo Warp and mjlab, cannot use the GPU of the
machines many developers work on.

The Metal backend adds a `"metal"` device that compiles kernels to Metal Shading Language (MSL)
and runs them on the Apple GPU. It is built in stages. This document covers the first five:
the first runs kernels over scalars end to end, the second adds vectors, matrices, quaternions,
and structs, which is most of what MuJoCo Warp's kernels use, the third adds tiles and native
snippets, which lets a whole MuJoCo Warp simulation step run on the device, the fourth stops
launches from waiting for the GPU, and the fifth shares arrays with PyTorch, which lets mjlab
train a policy with its simulation on the device. It also records the analysis of Warp's code
generator that the later stages build on.

## Requirements

| ID  | Requirement | Priority | Notes |
| --- | --- | --- | --- |
| R1  | `wp.get_device("metal")` returns a device on Apple Silicon | Must | macOS 13 or newer |
| R2  | Arrays can be created, filled, copied, and read back on the device | Must | |
| R3  | Forward kernels run on the GPU | Must | Scalars, vectors, matrices, quaternions, structs, tiles, `@wp.func` |
| R4  | Results match the CPU device | Must | Exact for integers, within rounding for floats |
| R5  | Features the backend lacks fail with an error that names them | Must | See [Unsupported features](#unsupported-features) |
| R6  | A kernel that Metal cannot run does not stop the other kernels of its module | Must | See [Partial modules](#partial-modules) |
| R7  | CPU and CUDA behavior is unchanged | Must | The device is opt-in |
| R8  | Builds without Metal still load | Must | Native stubs on other platforms |
| R9  | `mjw.step()` of MuJoCo Warp runs on the device and follows the CPU trajectory | Must | Humanoid and Unitree G1 models |
| R10 | An mjlab task trains with its simulation on the device | Must | Unitree G1 velocity task, with a patch to mjlab, see [PyTorch and mjlab](#pytorch-and-mjlab) |

**Non-goals** so far: reverse-mode differentiation, acceleration structures, and graph capture.

## Design

### Where code generation is device-specific

A kernel goes through these steps. Most of the work is shared between devices, which is what
makes a new backend tractable.

1. `Adjoint.build()` in `warp/_src/codegen.py` walks the Python AST and emits lists of C++
   statements (`body_forward`, `body_replay`, `body_reverse`). The statements call functions in
   the `wp::` namespace, such as `wp::add()` and `wp::address()`, and do not depend on the device.
2. `codegen_kernel()`, `codegen_func()`, and `codegen_struct()` wrap those statements in
   templates chosen by a `device` string.
3. `ModuleBuilder.codegen(device)` in `warp/_src/context.py` concatenates the pieces and
   prepends a module header, which brings in the `wp::` runtime.
4. `Module._compile()` builds the source, `Module.load()` loads the result,
   `ModuleExec.get_kernel_hooks()` looks up entry points, and `launch()` packs arguments and runs
   a kernel.

The Metal backend adds a `"metal"` case at each point where steps 2 to 4 branch on the device:

| Step | Where | CPU and CUDA | Metal |
| --- | --- | --- | --- |
| Statements | `Adjoint.build()` | Shared | Shared, unchanged |
| Local declarations | `codegen_func_forward()` | `T*` for references | `device T*` or `thread T*`, see [References](#references) |
| Loops | `codegen_func_forward()` | `goto` between labels | `metal_structured_loops()` rewrites them |
| Element accessors | `codegen_func_forward()` | Methods such as `.component_ref()` | `metal_element_accessors()` turns them into functions |
| Tile operations that take a function | `codegen_func_forward()` | Calls that wrap the function in a lambda | `metal_tile_function_calls()` writes them as loops, see [Tiles](#tiles) |
| Function wrapper | `codegen_func()` | CPU or CUDA template | CPU template, `thread` on output references, forward only |
| Native snippets | `codegen_snippet()` | The snippet as written | `metal_native_snippet()` replaces type spellings, see [Native snippets](#native-snippets) |
| Block size of tiled launches | `_resolve_launch_block_dim()` | Requested size (CUDA), 1 by default (CPU) | Always 1 |
| Structs | `codegen_struct()` | Fields, constructor, adjoint and tile helpers | Fields and a constructor that takes values |
| Kernel entry point | `codegen_kernel()` | Arguments struct (CPU) or parameters (CUDA) | Arguments struct and `metal_kernel_template_forward` |
| Runtime library | Module header | `#include "builtin.h"` | Text of `warp/native/metal_builtin.h` |
| Module assembly | `ModuleBuilder.codegen()` | Forward, adjoint, and `wp.grad()` passes | `ModuleBuilder._codegen_metal()`, see [Partial modules](#partial-modules) |
| Compile | `Module._compile()` | Object file, PTX, or CUBIN | The source file is the cached artifact |
| Load | `Module.load()` | LLVM JIT or CUDA module | `wp_metal_load_module()` compiles the source |
| Entry points | `ModuleExec.get_kernel_hooks()` | Symbol lookup | One compute pipeline per kernel |
| Launch | `launch()` | `invoke()` or `wp_cuda_launch_kernel()` | `_launch_metal()` |

The native side is `warp/native/metal.mm`, an Objective-C++ file that `build_lib.py` compiles
into the core library on macOS. Other builds get stubs from `warp.cpp`, so the Python bindings
load everywhere.

### Memory model

Apple Silicon GPUs share physical memory with the CPU. An array on the Metal device is a
`MTLBuffer` in shared storage mode, and the array's `ptr` is the buffer's host address.

Host code can therefore read and write Metal arrays directly. A Metal device reports
`is_cpu == False` and `is_cuda == False`, and the code paths that copy, fill, and convert
arrays already treat every non-CUDA device as host memory, so they work unchanged. The array
utilities in `warp/_src/utils.py`, such as `array_sum()` and `radix_sort_pairs()`, run their
host implementations on Metal arrays for the same reason.

This is only correct while no GPU work is pending when host code touches the memory. Every
host operation on a Metal array waits for the GPU first for that reason, see [Launch](#launch).

### Argument passing

Warp passes an array to a kernel as an `array_t` descriptor that holds a data pointer. Metal
kernels cannot dereference host addresses, but Metal 3 lets a kernel dereference a GPU address
stored inside a bound buffer.

A launch packs the arguments into the same struct a CPU launch uses. The native launch then
replaces each array's host address with the GPU address of the same byte, which is
`buffer.gpuAddress` plus the offset into the buffer, and declares the buffer to the command
encoder with `useResource`. It finds the buffer by looking up the host address in an ordered
map of live allocations, so views into the middle of an allocation work. Arrays inside struct
arguments are found by walking the fields of the argument types.

This keeps the layout of `array_t` identical on every device. A launch that is given memory the
Metal device did not allocate, such as a CPU array, fails with an error instead of reading
invalid memory.

### Launch

A launch does not wait for the GPU. It encodes the kernel into a command buffer and returns,
and the wait moves to the places where host code touches array memory. A simulation step is one
to two hundred launches with about a dozen such places between them, most of which are fills
that the GPU can do itself, so waiting after each launch was most of the time of a step for
small problems.

**Batching.** Launches are encoded into one command buffer, which the GPU only starts on once
it is committed. The buffer is committed at once if the GPU has nothing left to do, so that it
never idles while work is queued, and otherwise when it holds 64 commands or when host code
needs the results. Committing every launch costs more per launch. Committing only full batches
costs less per launch but delays the GPU, which made large problems slower.

**Where the host waits.** `_synchronize_host_memory()` waits for the last command buffer that
was committed, which the queue completes after all earlier ones. It is called by every host
operation on memory of the Metal device: `wp.copy()`, which `numpy()`, `list()`, `assign()`,
and device transfers go through, fills, the array utilities that run their host
implementation, the condition that `wp.capture_while()` and `wp.capture_if()` read,
`wp.to_torch()`, and `wp.synchronize()` and `wp.synchronize_device()`. A place that is missed
would read results that are not there yet, without an error: the two capture functions were
such places until the fifth stage, and a solver loop built on them ran more iterations than it
needed. Setting the environment variable `WARP_METAL_SYNCHRONOUS=1` makes every launch wait,
which tells such a gap apart from a wrong kernel.

**Fills on the GPU.** `zero_()` is the host operation that simulation code calls most. The
device's `memset` therefore encodes a fill into the command buffer, in order with the launches,
and nothing waits. Metal fills whole 4-byte words, so other ranges are filled by the host after
it has waited, as `fill_()` with a nonzero value is.

**Freed arrays.** An array can be freed while kernels that use it are queued. Each command
buffer holds the buffers that its commands use until it has run, so the memory outlives the
array for as long as the GPU needs it.

**Errors.** A command buffer that fails reports it when it completes. The first such error is
kept and raised by the next synchronization, which may be in a later, unrelated host operation.

### Constraints of Metal Shading Language

MSL is a C++ dialect with restrictions that shape the generated code. These were confirmed by
compiling test programs.

| Constraint | Consequence |
| --- | --- |
| No `double` | `float64` is rejected |
| No `goto` or labels | Dynamic loops are rewritten as `for (;;)` with `break` and `continue` |
| Pointers and references need an address space before MSL 4.1 | The header and the generated code spell out `thread` and `device` |
| Methods cannot be called on values in device memory | Element accessors become functions that take a `device` reference |
| No lambdas | In-place updates of part of an array element are rejected, and tile maps and reductions are written as loops |
| No `long long` spelling of the 64-bit integers | Native snippets have it replaced by `long` |
| Built-in vector types are padded, a `float3` takes 16 bytes | `vec_t` stores its components in an array |
| Program-scope variables must be constants | The header uses an enumerator for `ARRAY_MAX_DIMS` |
| No include path at run time | The runtime header is prepended to each module |
| No `printf` | `wp.printf()` compiles to nothing |
| Atomic add exists for `int`, `uint`, and `float` | `atomic_add` and `atomic_sub` are native for those types |
| No atomic `min` or `max` for `float` | Emulated by compare-and-swap on the bits |
| No 64-bit atomics | `atomic_*` on 64-bit elements is rejected |

The language version is pinned to MSL 3.0, the version that ships with the macOS 13 the backend
already needs. Without the pin, Metal picks a default from the SDK the host executable was
linked against, so the same module compiled under one Python build and failed under another.
MSL 4.1 would lift the address space requirement on references, but it needs the newest macOS
and still does not deduce a template argument through a pointer to device memory.

Reverse-mode code relies on `goto` for early returns and reversed loops, which is why Metal
modules are forward only for now.

### Vectors, matrices, quaternions, and structs

`metal_builtin.h` defines `vec_t`, `mat_t`, and `quat_t` as templates with the layout and the
semantics of the native headers, including the order in which sums accumulate and the fused
multiply-add of the matrix product, so that results stay within rounding of the CPU. Functions
take these values by copy, which avoids an address space on most parameters.

Which functions the header needs was decided by compiling the kernels of MuJoCo Warp, not by
porting the native headers wholesale, see [Alternatives Considered](#alternatives-considered).

Structs get a reduced template on Metal: the fields and a constructor. The helpers that the CPU
and CUDA templates add serve reverse mode and tiles.

### Tiles

On CUDA the threads of a block cooperate on a tile that lives in shared memory. On the CPU a
block has one thread by default, and each tile operation is a loop over the elements. Metal
follows the CPU: `wp.launch_tiled()` always runs one GPU thread per block, whatever
`block_dim` asks for, so a tile is an array local to that thread and no barriers are needed.
The tile functions of `metal_builtin.h` are therefore plain loops, written for one thread, not
ports of the cooperative native headers.

A tile type carries a layout that maps the row-major index of an element to its place in the
tile's storage. Dense tiles map an index to itself. The views that `wp.tile_transpose()`,
`wp.tile_broadcast()`, and `wp.tile_reshape()` return point at the storage of the tile they
were made from and differ in the layout only, as they do natively.

`wp.tile_map()` and `wp.tile_reduce()` take a function, which the native headers call through
a lambda. `metal_tile_function_calls()` rewrites those statements as loops that call the
function on `wp::tile_operand()` of each argument, which is the element of a tile or the value
itself where a map broadcasts a scalar.

The header covers the tile operations that MuJoCo Warp uses: loading and storing with
`wp.tile_load()`, `wp.tile_load_indexed()`, and `wp.tile_store()`, construction, the views
above, element access, maps and reductions, `wp.tile_matmul()`, `wp.tile_scan_inclusive()`,
`wp.tile_sort()`, and the Cholesky factorization and solve in both fill modes. Tiles have one or
two dimensions. A kernel that uses any other tile operation is left out of its module like any
kernel that uses a builtin the header lacks.

`wp.tile_sort()` is an insertion sort. The other devices use bitonic and radix sorts, which
pay off for tiles far larger than the tens of elements that MuJoCo Warp sorts.

### Native snippets

A `@wp.func_native` snippet is C++ that the author wrote for the CPU and CUDA compilers. Metal
compiles it as written, after `long long` is replaced by `long`, with macros standing in for
what portable snippets use: `CUDA_CALLABLE`, `WP_TILE_SYNC()`, and the 64-bit bit scans
`__builtin_ctzll()` and `__builtin_clzll()`. A snippet that Metal still cannot compile is
handled by the second step of [Partial modules](#partial-modules): the function and the
kernels that call it are left out.

### PyTorch and mjlab

`wp.to_torch()` returns a CPU tensor over the memory of a Metal array, without a copy, because
that memory has a host address. `wp.device_to_torch()` accordingly maps the device to `"cpu"`.
PyTorch then computes on the CPU cores and Warp kernels on the GPU, over the same arrays.
Warp cannot see when PyTorch touches the memory, so the caller has to order the two: after
launching kernels on an array, it calls `wp.synchronize_device()` before PyTorch reads or
writes the tensor. `wp.to_torch()` itself waits once, when it creates the tensor.
`wp.from_torch()` is unchanged: a CPU tensor becomes a CPU array, and an MPS tensor is rejected.

mjlab wraps every array of a MuJoCo Warp model and its data in such tensors, and computes
observations, rewards, and resets on them between simulation steps. It runs on the device with
a patch to its simulation class, which is kept outside this repository:

- **Two devices.** mjlab uses one device name for PyTorch and for Warp. A setting names the
  Warp device separately, so that the tensors stay on `"cpu"` while the simulation runs on
  `"metal"`.
- **No graph capture.** mjlab captures a step as a graph and replays it, also on the CPU. On
  Metal it calls the step directly, and the batching of [Launch](#launch) groups the launches.
- **Waiting after simulation calls.** Each call that launches kernels, such as a step or a
  reset, ends with `wp.synchronize_device()`, so that the tensors are settled whenever mjlab's
  own code runs.
- **A fixed number of solver iterations.** MuJoCo Warp's solver ends early through
  `wp.capture_while()`, which without a graph reads a flag on the host, and so waits, in every
  iteration. Its other mode runs all iterations and skips the worlds that have converged.
- **Sensing on the CPU.** Ray casts need a BVH, which the device does not have. The patch
  makes CPU arrays over the memory of the model and data arrays, and runs the BVH refit and the
  ray casts as CPU kernels on them, in place.

### GPU compiler defects

Metal compiles a kernel twice. The front end turns the source into an intermediate form when
the library is created, and the GPU compiler turns that into machine code when a pipeline is
created. The front end does little optimization: it neither unrolls loops nor inlines large
functions. On the Apple M3 Max under macOS 27.3 the GPU compiler mishandles thread-local arrays
in the ways listed below. The wrong results are silent. That the front end is not at fault was
checked by running its output for the failing kernels on the CPU, where it computes the right
values. Each defect was reduced to a Metal program that does not involve Warp.

The defects look like one cause seen from several sides: a thread-local array seems to have two
representations, one that loops use and one that code with constant indices or a callee uses,
and the compiler does not keep them consistent.

**Unrolled loop nests lose stores.** When the GPU compiler unrolls a loop nest in which a
later iteration reads what an earlier one stored in a thread-local array, the values read
inside the nest are right, but the array can hold stale elements afterwards. This kernel
returns a zero in the last column of every row but the last for `N` from 6 to 9:

```cpp
kernel void probe(const device float* a [[buffer(0)]], device float* out [[buffer(1)]])
{
    float d[N * N];
    for (int i = 0; i < N * N; ++i) d[i] = a[i];
    for (int j = 0; j < N; ++j) {
        float diagonal = d[j * N + j];
        for (int k = 0; k < j; ++k) diagonal -= d[k * N + j] * d[k * N + j] * 0.01f;
        d[j * N + j] = diagonal;
        for (int i = j + 1; i < N; ++i) d[j * N + i] = d[j * N + i] * 0.5f;
    }
    for (int i = 0; i < N * N; ++i) out[i] = d[i];
}
```

It is right for larger `N`, which the compiler does not unroll, when `N` is known only at run
time, when the array is in device memory, and with `#pragma clang loop unroll(disable)` on the
outer loop. The Cholesky factorization of a tile has this shape, and it lost a column of the
factor at those sizes.

**Functions that are not inlined see stale arrays.** A function that the front end left out of
line reads the initial contents of an array that its caller filled in a loop. Here the caller's
sum is right and the callee's is 0, for every `K` from 2:

```cpp
struct block { float c[K]; };

__attribute__((noinline)) float sum(const thread block& x)
{
    float s = 0.0f;
    for (uint i = 0; i < K; ++i) s += x.c[i];
    return s;
}

kernel void probe(const device float* in [[buffer(0)]], device float* out [[buffer(1)]])
{
    const uint n = uint(in[K]);   // K, read at run time
    block b = {};
    for (uint i = 0; i < n; ++i) b.c[i] = in[i];
    float in_caller = 0.0f;
    for (uint i = 0; i < n; ++i) in_caller += b.c[i];
    out[0] = in_caller;
    out[1] = sum(b);
}
```

It needs the caller's loop to stay a loop: a run-time trip count as above, a constant one that
the compiler does not unroll, or one that carries the pragma. An array passed by value is
affected once it no longer fits in registers, from 33 elements in this program and from 17 in
others. A reference that the callee only writes through is not affected. This is what made
chains of 7x7 matrix products wrong: their functions stayed out of line and took the matrices
by value.

**Reads with a constant index miss what a loop stored.** No call is needed for arrays of more
than 32 elements. `b[0]` is 0 here, while a loop that sums `b` returns the right value:

```cpp
const uint n = uint(in[K]);   // K, read at run time
float b[K] = {};
for (uint i = 0; i < n; ++i) b[i] = in[i];
out[0] = b[0];
```

In generated code the same showed for a local vector of 47 or more components that is filled
in a run-time loop and then stored into an array.

**The compiler service crashes** for one chain of out-of-line 6x6 matrix functions.

The backend keeps generated code away from these cases:

- Loops that read back what they stored carry `#pragma clang loop unroll(disable)`: the loops
  over tile elements and the sweeps of `wp.eig3()` in `metal_builtin.h`, and all loops of
  generated code, through the `WP_NO_UNROLL` macro. The other loops of the vector and matrix
  functions write a result that they do not read back, and unrolling is what turns loops that
  short into straight-line code.
- No function receives a thread-local array through memory. `#pragma clang attribute
  push(__attribute__((always_inline)), apply_to = function)` covers `metal_builtin.h`, and
  `ModuleBuilder._codegen_metal()` wraps in the same pragma each generated function that takes or
  returns a tile, or a vector or matrix of more than 16 components, directly or inside a struct.
  A struct of many small members is not affected: one with 24 three-component vectors arrives
  intact by value however it was written. `WP_NOINLINE` expands to nothing so that
  `@wp.func(inline=False)` cannot conflict with the pragma. Generated functions return several
  values through references that they only write, which is not affected either.
- Vectors and matrices of more than 32 components are rejected. Tiles are larger, and are read
  and written through the loops of `metal_builtin.h`, whose trip counts are constant.

These avoid the conditions under which the defects were seen, not a known root cause. Neither
the loop pragma nor the inlining changes the step time of the MuJoCo Warp models measurably.

### References

A reference variable in generated code is a pointer, and its address space depends on what it
points at: `device` for array elements and anything derived from them, `thread` for kernel
locals such as struct fields, vector components, and the shape of an array descriptor.

`Adjoint` creates references along several paths and does not record this uniformly, so
`metal_reference_address_spaces()` infers it from the statements: the first variable in the
expression assigned to a reference is an array, another reference whose address space it then
shares, or a local value. A wrong guess cannot produce wrong results, because assigning between
address spaces is a compile error.

### Partial modules

Warp builds a module as one unit, so a kernel that fails to build fails every kernel in its
module. That rule would make the backend unusable while it is incomplete: MuJoCo Warp keeps
dozens of kernels per module, and one unsupported builtin in any of them would disable the rest.

`ModuleBuilder._codegen_metal()` therefore leaves out what Metal cannot run, in two steps:

1. A function or kernel is left out if its generated code uses a `wp::` name that
   `metal_builtin.h` does not mention, or one of a few constructs known not to translate.
   Whatever calls a function that was left out is left out too.
2. The remaining source is compiled. If the Metal compiler reports errors, the functions and
   kernels that the errors and their notes point into are left out, and the step repeats. This
   catches gaps that names cannot show, such as a missing overload for some argument types.

The first line of the generated source lists the kernels that were left out and why. Loading
the module reads it, and launching one of those kernels raises the recorded reason. The record
travels with the source rather than with the module metadata because it depends on the runtime
header the source was built with, and the header's hash is part of the source's cached name.

### Alternatives Considered

**GPU-private buffers with explicit transfers.** This is how the CUDA backend works. On unified
memory it would add a transfer for every host access and a second set of memory operations,
with no benefit.

**One buffer binding per array.** Metal limits a kernel to 31 buffer bindings, which large
kernels exceed, and arrays inside structs could not be bound at all.

**Changing `Adjoint` to emit structured loops for every device.** This would touch the code
generation of the CPU and CUDA backends. The rewrite is a Metal-only pass over the emitted
statements, in the same place where CUDA grid-stride kernels already rewrite `return`.

**Cooperative tiles in threadgroup memory.** This is the CUDA design, and Metal has the
pieces: `threadgroup` memory and a barrier. It would need the cooperative tile headers ported,
with a third address space on every tile reference, to speed up operations whose tiles are a
few dozen elements wide in MuJoCo Warp. One thread per block reuses the semantics the CPU
already defines.

**Tiles in device memory.** Keeping tile storage in a scratch buffer would also avoid the
first compiler defect, since it does not occur there. It needs a per-thread allocation that
every tiled launch sizes and binds, where the loop pragma is one macro.

**Inlining every generated function.** This removes out-of-line calls altogether. The collision
kernels of MuJoCo Warp call large functions from many places, and with all of them inlined the
GPU compiler took up to fifteen minutes for a module.

**MPS tensors.** PyTorch's own GPU device on Apple hardware is MPS, and it exchanges MPS
tensors through DLPack with the Metal device type, so a tensor on the GPU could share a buffer
with a Warp array. PyTorch and Warp encode into different command queues, and Metal does not
order work between queues, so every hand-over would still wait on the host, in both directions.
The tensors that mjlab computes on between steps are also small, a few hundred values per
world, which the CPU handles without the per-operation cost of a GPU. Importing a buffer that
PyTorch did not allocate was not tried.

**Graph capture for mjlab.** Recording the launches of a step and replaying them natively would
remove the Python cost of each launch, which is what mjlab uses capture for on the CPU. It is
the larger change, and the batching already gives the GPU one command buffer per group of
launches, so it is left for a later stage.

**Sharing the native headers with Metal.** `builtin.h` and the headers it includes were given
to the Metal compiler to measure the gap. Under MSL 3.0 they produce about 8,000 errors, 5,000
of them for missing address spaces and 470 for `double`. Under MSL 4.1 about 2,900 remain. The
vector, matrix, and quaternion headers alone hold about 1,200 references and pointers, so a
mechanical conversion was not attempted, and the header is written by hand instead.

## Unsupported features

Each of these raises an error on the Metal device. A kernel that uses one is left out of its
module, and the error is raised when that kernel is launched.

| Feature | Reported by |
| --- | --- |
| `float64` | Code generation |
| `float16`, `bfloat16` | Code generation |
| Transform types | Code generation |
| Vectors and matrices with more than 32 components | Code generation |
| Reverse mode: `adjoint=True`, `wp.Tape.backward()` | `launch()` |
| `wp.grad()` inside kernels | Code generation |
| Tile operations outside `metal_builtin.h`, including `wp.tile_fft()`, `wp.tile_lu()`, the triangular solves, `wp.tile_view()`, and `wp.tile_assign()` | Code generation or Metal compiler |
| Tiles with more than two dimensions | Metal compiler |
| Indexed and Fabric arrays | Code generation |
| Arrays created inside kernels | Code generation |
| Array views that take a slice | Metal compiler |
| In-place updates of part of an array element, such as `a[i][0] += x` | Code generation |
| Builtins outside `metal_builtin.h`, including `wp.rand*`, noise, `wp.inverse()`, `wp.quat_slerp()`, `wp.cbrt()`, `wp.erf()`, `print()`, and `wp.atomic_cas()` | Code generation |
| `wp.atomic_*` on elements other than `int32`, `uint32`, and `float32`, or their vectors and matrices for `atomic_add` | Metal compiler, through a `static_assert` |
| `@wp.func_native` snippets that are not portable to Metal | Metal compiler |
| `wp.ref` parameters | Code generation |
| Deterministic mode | Code generation |
| Graph capture | `wp.capture_begin()` |
| Streams, events, and memory pools | Existing CUDA-only checks |
| `record_cmd=True` | `launch()` |
| `wp.Bvh`, `wp.Mesh`, `wp.HashGrid`, `wp.Volume`, and textures | Their constructors |
| Launches of more than 2^32 - 1 threads | `launch()` |
| DLPack export | `to_dlpack()` |

`wp.printf()` is not an error: it compiles to nothing, so its output is lost on Metal. Two
options are accepted and ignored: `block_dim` of a tiled launch, because a block always has one
thread, and `@wp.func(inline=False)`, see [GPU compiler defects](#gpu-compiler-defects).

The device is not listed by `wp.get_devices()` and is never the default device, so existing
programs and the test suite are unaffected until the backend covers more of Warp.

## Testing Strategy

`warp/tests/test_metal.py` runs each kernel on the CPU and on the Metal device with the same
inputs and compares the outputs. Integer results must be equal. Floating-point results that go
through math functions are compared with a tolerance, and sums reduced through atomics use
integer-valued floats so that they are exact in any order.

The tests cover array transfers, every supported scalar type, vectors, matrices, quaternions,
structs, branches, loops, reductions, atomics, multidimensional launches, user functions, array
views, argument blocks larger than the inline limit, tiles, native snippets, and one test per
class of unsupported feature. The unsupported kernels share a module with the others, which
checks that they are left out alone. The class is skipped where no Metal device exists.

The workarounds for the [GPU compiler defects](#gpu-compiler-defects) have tests of their own.
The Cholesky factorization and solve run at tile sizes that the compiler unrolls, which fails
without the loop pragma. A chain of matrix products runs once with operators and once through
user functions that take the matrices by value, and a 7x7 matrix is checked to be rejected.

The second stage was also checked against MuJoCo Warp by replaying every kernel launch of a CPU
simulation step on the Metal device, with the inputs the CPU run produced, and comparing the
outputs. Kernels that claim output slots through an atomic counter fill them in a different
order on the GPU, so those outputs are compared after sorting.

The third stage was checked the same way, and by running whole steps: `mjw.step()` on the
Metal device and on the CPU from the same state, comparing the positions and velocities after
each step. Simulation with contacts is chaotic, so the two trajectories agree to rounding at
first and drift apart slowly.

For the fourth stage a test interleaves launches with fills, copies, and reductions and
compares the arrays with the CPU, and another frees arrays while launches on them are queued.
The replay and the whole steps were repeated with launches that do not wait.

For the fifth stage a test writes an array through its tensor, launches kernels on it, and
reads the results through the tensor, another runs `wp.capture_while()` and `wp.capture_if()`
on conditions that queued kernels write, and another sorts tiles.

mjlab's Unitree G1 velocity task on flat terrain was stepped with the same seed and the same
random actions with its simulation on the CPU and on the device, comparing the observations
of every environment after each step. Over 1,024 environments the median difference stays near
1e-5 and the 99th percentile near 1e-4, with single environments further apart for a few
steps. A CPU run whose actions differ in the sixth decimal drifts from the plain CPU run by the
same amounts, so this is the sensitivity of the simulation and not an error of the device. The
same task then ran PPO training iterations with 4,096 environments.

With that task the device steps about seven times as many environments per second as the CPU
at 4,096 environments and twice as many at 1,024. The two are level near 256, and the CPU is
faster below, where the Python cost of some hundreds of launches per step is most of the time.

## Later stages

- **More host operations on the GPU.** `wp.full()` and `fill_()` with a value and copies between
  Metal arrays still wait for the GPU and run on the host. A MuJoCo Warp step under mjlab waits
  about eight times for them.
- **Graph capture.** Replaying a recorded step natively would remove the Python cost of its
  launches, which decides the speed of small simulations.
- **A BVH on the device.** Ray casts and rendering run on the CPU until then.
- **Larger models.** Above 48 degrees of freedom MuJoCo Warp factors in blocks, which needs
  `wp.tile_view()`, `wp.tile_assign()`, and the in-place triangular solves.
- **Compiler errors per kernel.** Step 2 of [Partial modules](#partial-modules) compiles the
  module once for every round of rejected kernels.
- **GPU compiler defects.** Drop the workarounds and the size limit once the systems that the
  backend supports no longer have the defects.
- **More of the tile library.** The remaining tile operations, and tiles of more dimensions.
- **Allocation.** Sub-allocate small arrays from a heap, since each buffer takes at least a page.
- **Reverse mode.** Needs structured replacements for the `goto` in replay and reverse code.
- **Build.** The CMake build does not compile `metal.mm` yet and gets the stubs.
