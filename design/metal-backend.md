# Metal Backend

**Status**: In Progress

## Motivation

Warp runs kernels on CPUs and on CUDA GPUs. On Apple Silicon only the CPU device exists, so
simulation stacks built on Warp, such as MuJoCo Warp and mjlab, cannot use the GPU of the
machines many developers work on.

The Metal backend adds a `"metal"` device that compiles kernels to Metal Shading Language (MSL)
and runs them on the Apple GPU. It is built in stages. This document covers the first two: the
first runs kernels over scalars end to end, and the second adds vectors, matrices, quaternions,
and structs, which is most of what MuJoCo Warp's kernels use. It also records the analysis of
Warp's code generator that the later stages build on.

## Requirements

| ID  | Requirement | Priority | Notes |
| --- | --- | --- | --- |
| R1  | `wp.get_device("metal")` returns a device on Apple Silicon | Must | macOS 13 or newer |
| R2  | Arrays can be created, filled, copied, and read back on the device | Must | |
| R3  | Forward kernels run on the GPU | Must | Scalars, vectors, matrices, quaternions, structs, `@wp.func` |
| R4  | Results match the CPU device | Must | Exact for integers, within rounding for floats |
| R5  | Features the backend lacks fail with an error that names them | Must | See [Unsupported features](#unsupported-features) |
| R6  | A kernel that Metal cannot run does not stop the other kernels of its module | Must | See [Partial modules](#partial-modules) |
| R7  | CPU and CUDA behavior is unchanged | Must | The device is opt-in |
| R8  | Builds without Metal still load | Must | Native stubs on other platforms |

**Non-goals** so far: reverse-mode differentiation, tiles, acceleration structures, graph
capture, asynchronous launches, and performance tuning.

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
| Function wrapper | `codegen_func()` | CPU or CUDA template | CPU template, `thread` on output references, forward only |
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

This is only correct while no GPU work is pending when host code touches the memory. Launches
are synchronous for that reason, see [Launch](#launch).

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

Each launch commits one command buffer and waits for it. This makes host access to Metal arrays
trivially safe and keeps the backend small. Batching launches, and synchronizing only when
host code touches the memory, is left to a later stage.

### Constraints of Metal Shading Language

MSL is a C++ dialect with restrictions that shape the generated code. These were confirmed by
compiling test programs.

| Constraint | Consequence |
| --- | --- |
| No `double` | `float64` is rejected |
| No `goto` or labels | Dynamic loops are rewritten as `for (;;)` with `break` and `continue` |
| Pointers and references need an address space before MSL 4.1 | The header and the generated code spell out `thread` and `device` |
| Methods cannot be called on values in device memory | Element accessors become functions that take a `device` reference |
| No lambdas | In-place updates of part of an array element are rejected |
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
| Reverse mode: `adjoint=True`, `wp.Tape.backward()` | `launch()` |
| `wp.grad()` inside kernels | Code generation |
| Tiles and `wp.launch_tiled()` | Code generation |
| Indexed and Fabric arrays | Code generation |
| Arrays created inside kernels | Code generation |
| Array views that take a slice | Metal compiler |
| In-place updates of part of an array element, such as `a[i][0] += x` | Code generation |
| Builtins outside `metal_builtin.h`, including `wp.rand*`, noise, `wp.inverse()`, `wp.quat_slerp()`, `wp.cbrt()`, `wp.erf()`, `print()`, and `wp.atomic_cas()` | Code generation |
| `wp.atomic_*` on elements other than `int32`, `uint32`, and `float32`, or their vectors and matrices for `atomic_add` | Metal compiler, through a `static_assert` |
| `@wp.func_native` snippets and `wp.ref` parameters | Code generation |
| Deterministic mode | Code generation |
| Graph capture | `wp.capture_begin()` |
| Streams, events, and memory pools | Existing CUDA-only checks |
| `record_cmd=True` | `launch()` |
| `wp.Bvh`, `wp.Mesh`, `wp.HashGrid`, `wp.Volume`, and textures | Their constructors |
| Launches of more than 2^32 - 1 threads | `launch()` |
| DLPack export | `to_dlpack()` |

`wp.printf()` is not an error: it compiles to nothing, so its output is lost on Metal.

The device is not listed by `wp.get_devices()` and is never the default device, so existing
programs and the test suite are unaffected until the backend covers more of Warp.

## Testing Strategy

`warp/tests/test_metal.py` runs each kernel on the CPU and on the Metal device with the same
inputs and compares the outputs. Integer results must be equal. Floating-point results that go
through math functions are compared with a tolerance, and sums reduced through atomics use
integer-valued floats so that they are exact in any order.

The tests cover array transfers, every supported scalar type, vectors, matrices, quaternions,
structs, branches, loops, reductions, atomics, multidimensional launches, user functions, array
views, argument blocks larger than the inline limit, and one test per class of unsupported
feature. The unsupported kernels share a module with the others, which checks that they are
left out alone. The class is skipped where no Metal device exists.

The second stage was also checked against MuJoCo Warp by replaying every kernel launch of a CPU
simulation step on the Metal device, with the inputs the CPU run produced, and comparing the
outputs. Kernels that claim output slots through an atomic counter fill them in a different
order on the GPU, so those outputs are compared after sorting.

## Later stages

- **Tiles.** MuJoCo Warp's dense solver and its Cholesky factorization are tile kernels, along
  with the bit-scan native snippets they use. They are what a full simulation step still needs.
- **Compiler errors per kernel.** Step 2 of [Partial modules](#partial-modules) compiles the
  module once for every round of rejected kernels.
- **Launch overhead.** Batch launches into one command buffer and synchronize on host access.
- **Allocation.** Sub-allocate small arrays from a heap, since each buffer takes at least a page.
- **Reverse mode.** Needs structured replacements for the `goto` in replay and reverse code.
- **Build.** The CMake build does not compile `metal.mm` yet and gets the stubs.
