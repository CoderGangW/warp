# Metal Backend

**Status**: In Progress

## Motivation

Warp runs kernels on CPUs and on CUDA GPUs. On Apple Silicon only the CPU device exists, so
simulation stacks built on Warp, such as MuJoCo Warp and mjlab, cannot use the GPU of the
machines many developers work on.

The Metal backend adds a `"metal"` device that compiles kernels to Metal Shading Language (MSL)
and runs them on the Apple GPU. It is built in stages. This document covers the first stage,
which runs simple kernels end to end, and records the analysis of Warp's code generator that
the later stages build on.

## Requirements

| ID  | Requirement | Priority | Notes |
| --- | --- | --- | --- |
| R1  | `wp.get_device("metal")` returns a device on Apple Silicon | Must | macOS 13 or newer |
| R2  | Arrays can be created, filled, copied, and read back on the device | Must | |
| R3  | Forward kernels over scalar types run on the GPU | Must | Element-wise math, loops, atomics, `@wp.func` |
| R4  | Results match the CPU device | Must | Exact for integers, within rounding for floats |
| R5  | Features the backend lacks fail with an error that names them | Must | See [Unsupported features](#unsupported-features) |
| R6  | CPU and CUDA behavior is unchanged | Must | The device is opt-in |
| R7  | Builds without Metal still load | Must | Native stubs on other platforms |

**Non-goals** for this stage: reverse-mode differentiation, vector, matrix, quaternion, and
struct types, tiles, acceleration structures, graph capture, asynchronous launches, and
performance tuning.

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
| Local declarations | `codegen_func_forward()` | `T*` for references | `device T*` for array elements, `thread T*` for other references |
| Loops | `codegen_func_forward()` | `goto` between labels | `metal_structured_loops()` rewrites them |
| Function wrapper | `codegen_func()` | CPU or CUDA template | CPU template, `thread` on output references, forward only |
| Kernel entry point | `codegen_kernel()` | Arguments struct (CPU) or parameters (CUDA) | Arguments struct and `metal_kernel_template_forward` |
| Runtime library | Module header | `#include "builtin.h"` | Text of `warp/native/metal_builtin.h` |
| Module assembly | `ModuleBuilder.codegen()` | Forward, adjoint, and `wp.grad()` passes | Forward pass and support checks |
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
map of live allocations, so views into the middle of an allocation work.

This keeps the layout of `array_t` identical on every device. A launch that is given memory the
Metal device did not allocate, such as a CPU array, fails with an error instead of reading
invalid memory.

### Launch

Each launch commits one command buffer and waits for it. This makes host access to Metal arrays
trivially safe and keeps the first stage small. Batching launches, and synchronizing only when
host code touches the memory, is left to a later stage.

### Constraints of Metal Shading Language

MSL is a C++ dialect with restrictions that shape the generated code. These were confirmed by
compiling test programs.

| Constraint | Consequence |
| --- | --- |
| No `double` | `float64` is rejected |
| No `goto` or labels | Dynamic loops are rewritten as `for (;;)` with `break` and `continue` |
| Pointers and references need an address space before MSL 4.1 | The header and the generated code spell out `thread` and `device` |
| Program-scope variables must be constants | The header uses an enumerator for `ARRAY_MAX_DIMS` |
| No include path at run time | The runtime header is prepended to each module |
| Atomic add exists for `int`, `uint`, and `float` | `atomic_add` and `atomic_sub` are native for those types |
| No atomic `min` or `max` for `float` | Emulated by compare-and-swap on the bits |
| No 64-bit atomics | `atomic_*` on 64-bit elements is rejected |

The language version is pinned to MSL 3.0, the version that ships with the macOS 13 the backend
already needs. Without the pin, Metal picks a default from the SDK the host executable was
linked against, so the same module compiled under one Python build and failed under another.

Reverse-mode code relies on `goto` for early returns and reversed loops, which is why Metal
modules are forward only for now.

### Unsupported feature reporting

Two checks run during code generation, before the Metal compiler sees the source:

- `ModuleBuilder._check_metal_support()` rejects module contents that have no Metal
  counterpart: structs, native snippets, `wp.grad()`, reference parameters, and deterministic
  mode.
- `metal_check_support()` compares every `wp::` name in the generated code against the
  identifiers in `metal_builtin.h`. A name the header does not mention is reported as an
  unsupported type or builtin. Adding a builtin to the header is what makes it available.

Limits that depend on a template argument, such as the element type of an atomic operation,
are reported by a `static_assert` in the header, whose message reaches the user through the
Metal compiler's diagnostics.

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
of them for missing address spaces and 470 for `double`. Under MSL 4.1, which accepts
unqualified references, about 2,900 remain. A separate header was the faster route to running
kernels. See [Later stages](#later-stages).

## Unsupported features

Each of these raises an error on the Metal device.

| Feature | Reported by |
| --- | --- |
| `float64` | Code generation |
| `float16`, `bfloat16` | Code generation |
| Vector, matrix, quaternion, transform, and spatial types | Code generation |
| Structs | Code generation |
| Reverse mode: `adjoint=True`, `wp.Tape.backward()` | `launch()` |
| `wp.grad()` inside kernels | Code generation |
| Tiles and `wp.launch_tiled()` | Code generation |
| Indexed and Fabric arrays | Code generation |
| Arrays created inside kernels | Code generation |
| Builtins outside `metal_builtin.h`, including `wp.rand*`, noise, `wp.cbrt()`, `wp.erf()`, `print()`, and `wp.atomic_cas()` | Code generation |
| `wp.atomic_*` on elements other than `int32`, `uint32`, and `float32` | Metal compiler, through a `static_assert` |
| `@wp.func_native` snippets and `wp.ref` parameters | Code generation |
| Deterministic mode | Code generation |
| Graph capture | `wp.capture_begin()` |
| Streams, events, and memory pools | Existing CUDA-only checks |
| `record_cmd=True` | `launch()` |
| `wp.Bvh`, `wp.Mesh`, `wp.HashGrid`, `wp.Volume`, and textures | Their constructors |
| Launches of more than 2^32 - 1 threads | `launch()` |
| DLPack export | `to_dlpack()` |

The device is not listed by `wp.get_devices()` and is never the default device, so existing
programs and the test suite are unaffected until the backend covers more of Warp.

## Testing Strategy

`warp/tests/test_metal.py` runs each kernel on the CPU and on the Metal device with the same
inputs and compares the outputs. Integer results must be equal. Floating-point results that go
through math functions are compared with a tolerance, and sums reduced through atomics use
integer-valued floats so that they are exact in any order.

The tests cover array transfers, every supported scalar type, branches, loops, reductions,
atomics, multidimensional launches, user functions, array views, argument blocks larger than
the inline limit, and one test per class of unsupported feature. The class is skipped where no
Metal device exists.

## Later stages

- **Types.** Vector, matrix, and quaternion types, then structs, are what MuJoCo Warp needs
  first. `Var.ref_origin` records where a reference points, which can pick `thread` or `device`
  for references into composite values.
- **Runtime library.** The choice is between growing `metal_builtin.h` and making the native
  headers compile as MSL. The measurements above favor growing the header while macOS versions
  before MSL 4.1 are supported.
- **Launch overhead.** Batch launches into one command buffer and synchronize on host access.
- **Allocation.** Sub-allocate small arrays from a heap, since each buffer takes at least a page.
- **Reverse mode.** Needs structured replacements for the `goto` in replay and reverse code.
- **Build.** The CMake build does not compile `metal.mm` yet and gets the stubs.
