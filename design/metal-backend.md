# Metal Backend

**Status**: In Progress

## Motivation

Warp runs kernels on CPUs and on CUDA GPUs. On Apple Silicon only the CPU device exists, so
simulation stacks built on Warp, such as MuJoCo Warp and mjlab, cannot use the GPU of the
machines many developers work on.

The Metal backend adds a `"metal"` device that compiles kernels to Metal Shading Language (MSL)
and runs them on the Apple GPU. It is built in stages. This document covers the first eleven:
the first runs kernels over scalars end to end, the second adds vectors, matrices, quaternions,
and structs, which is most of what MuJoCo Warp's kernels use, the third adds tiles and native
snippets, which lets a whole MuJoCo Warp simulation step run on the device, the fourth stops
launches from waiting for the GPU, the fifth shares arrays with PyTorch, which lets mjlab
train a policy with its simulation on the device, the sixth reuses the memory of freed
arrays, the seventh has the GPU fill and copy arrays and run launches in smaller
threadgroups, the eighth has the threads of a block work on a tile together, the ninth
records the launches of a simulation step as a graph and replays them, and the tenth divides
the factorization of a matrix evenly among the threads of a block and keeps tiles out of
threadgroup memory where the threads can hold them. The eleventh changes nothing in Warp: it
measures what an environment step of an mjlab task spends outside the kernels of its physics
steps, and changes the settings of the task and the patches to mjlab and MuJoCo Warp
accordingly. A training run of that task to its end followed, which showed a quarter of its
time in the logging of the trainer. The document also records the analysis of Warp's code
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

**Non-goals** so far: reverse-mode differentiation and acceleration structures.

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
| Tile statements in blocks of several threads | `codegen_func_forward()` | As emitted | `metal_cooperative_tile_call()` passes the lane and the tile that is assigned, and the kernel declares threadgroup memory for the shared tiles that `metal_thread_tiles()` does not leave to the threads, see [Tiles](#tiles) |
| Function wrapper | `codegen_func()` | CPU or CUDA template | CPU template, `thread` on output references, forward only |
| Native snippets | `codegen_snippet()` | The snippet as written | `metal_native_snippet()` replaces type spellings, see [Native snippets](#native-snippets) |
| Block size of a launch | `_resolve_launch_block_dim()` | Requested size (CUDA), 1 by default (CPU) | `_load_metal_kernel()`: the requested size if the threads can cooperate on the kernel's tiles, and 1 otherwise |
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

This is only correct while no GPU work is pending when host code touches the memory. Host code
waits for the GPU before it does, and the fills and copies that the GPU can do itself are
handed to it instead, see [Launch](#launch).

`MetalAllocator` keeps the buffers of freed arrays and hands them out again to allocations of
the same size. The system fills a new buffer with zeros and maps it for the GPU when it is
first used, which takes far longer than the allocation call, and that time shows up in
whichever kernel touches the buffer first. MuJoCo Warp 3.8.1 makes its temporary arrays anew
in every step, about 13 GiB for a step of 4,096 MicroDuck environments, and most of the step
went there. Three things make the reuse safe:

- A reused buffer holds what its last array left there. `wp.empty()` promises nothing about
  the contents, and `wp.zeros()` fills its array after it is allocated.
- Kernels that were launched on the last array run before the kernels, fills, and copies of
  the next one, because the GPU runs them in the order they were issued.
- Host code waits for all launched kernels before it touches either array. That includes
  the bytes that `wp.array()` copies from host data into the array that it has just made,
  which Warp writes without the general copy: the new array may have the buffer of an array
  that queued kernels still read, see [Testing Strategy](#testing-strategy). A capture
  starts by waiting, since the arrays that are made from data during it are filled without.

The allocator keeps at most `idle_limit` bytes of idle buffers, a quarter of the system's
memory unless set, and beyond that releases the buffers of the sizes that went unused the
longest. When the system refuses an allocation it releases all of them and tries again.
Buffers are matched by their exact size, which fits code that repeats its allocations and
gains nothing for code whose sizes keep changing.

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
operation on memory of the Metal device: the copies between the device and the CPU that
`numpy()`, `list()`, `assign()`, and device transfers make, fills and copies of arrays that
are not contiguous, the array utilities that run their host implementation, the condition
that `wp.capture_while()` and `wp.capture_if()` read, `wp.to_torch()`, and `wp.synchronize()`
and `wp.synchronize_device()`. A place that is missed would read results that are not there
yet, without an error: the two capture functions were such places until the fifth stage, and
a solver loop built on them ran more iterations than it needed. Setting the environment
variable `WARP_METAL_SYNCHRONOUS=1` makes every launch wait, which tells such a gap apart from
a wrong kernel.

**Fills and copies on the GPU.** Simulation code fills and copies arrays between its launches,
and each of those operations would wait for everything that was launched before it. The device
therefore encodes them into the command buffer, in order with the launches, and nothing waits:

- `zero_()`, and a fill with a value whose bytes are all equal, becomes a blit fill.
- A fill with any other value runs a kernel of the backend that writes the array word by word
  from a pattern, which is the value repeated until it ends on a word.
- `wp.copy()` between contiguous arrays of the device, which `wp.clone()` goes through,
  becomes a blit copy.

Metal documents its fills and copies for whole 4-byte words on macOS. Arrays of 8- and 16-bit
elements whose size is not a multiple of four bytes, and views into such arrays that start
inside a word, are ranges of another kind. A fill of such a range runs a second kernel, which
writes the pattern byte by byte. The host filled these ranges until the ninth stage, when a
graph had to record them: MuJoCo Warp 4.0.1 zeroes arrays of one `bool` for each world in every
step, which is not whole words unless the worlds are a multiple of four. The host does what
remains after it has waited: fills whose value is longer than the 4,096 bytes that a command
takes inline, copies of ranges that are not whole words, and copies between overlapping
ranges of one buffer, for which the host's `memmove()` gives the defined result.

**Threadgroups.** Metal runs the threads of a launch in threadgroups, and the launch chooses
how many threads form one. A launch whose blocks have several threads makes each block a
threadgroup, see [Tiles](#tiles). The rest of this paragraph is about the other launches,
whose kernels use neither threadgroup memory nor barriers, so that the size changes how the
GPU schedules the threads and nothing else. Until the seventh stage
launches used the largest group that a pipeline allows, up to 1,024 threads. On the Apple M3
Max a kernel that computes for a while in each thread takes two to three times as long in
groups of 1,024 threads as in groups of 128 when the launch has 1,024 or 4,096 threads, and
the difference fades as launches grow, to a tenth at 262,144 threads. Groups of 32 to 256
threads do not differ for that kernel beyond the variation between runs. Small groups cost
where threads do little: a launch of 16 million threads that each compute one element takes
0.47 ms in groups of 128 threads or more, 0.65 ms in groups of 64, and 1.24 ms in groups of
32. Launches therefore use groups of 128 threads, or the largest that the pipeline allows if
that is fewer. The times fit a GPU that
keeps the threads of a group on one of its cores, so that a launch of few groups leaves cores
idle, but this was not confirmed. The environment variable `WARP_METAL_THREADGROUP_SIZE` sets
another size, because the times come from one GPU.

**Freed arrays.** An array can be freed while kernels that use it are queued. Each command
buffer holds the buffers that its commands use until it has run, so the memory outlives the
array for as long as the GPU needs it.

**Errors.** A command buffer that fails reports it when it completes. The first such error is
kept and raised by the next synchronization, which may be in a later, unrelated host operation.

### Graph capture

A launch costs Python time before it reaches the GPU: `wp.launch()` checks the arguments, packs
them into a struct, and looks up the kernel for the device. A simulation step issues the same
few hundred launches every time, with the same arrays, so that work can be done once.
`wp.capture_begin()`, `wp.capture_end()`, `wp.capture_launch()`, and `wp.ScopedCapture` do
that on the device, as they do on the CPU and on CUDA devices.

**What a graph holds.** The native launch, the fills, and the copies each build a command:
the pipeline, the thread counts, the bytes of the launch bounds and of the arguments with the
GPU addresses already in place, and the buffers that the command uses. Outside a capture the
command is encoded into the command buffer at once. During a capture it is appended to the
graph instead, and nothing runs, which is what a capture means on the other devices too.
`wp.capture_launch()` encodes the commands of the graph in order through the function that
encodes a single launch, so the batching of [Launch](#launch) applies to them unchanged and
the call returns without waiting. Kernel arguments are fixed when they are recorded, scalars
and array addresses alike, as in a CUDA graph.

**What it saves.** A physics step of the MicroDuck task is 303 launches, 27 fills, and 3
copies. Issued through Python it takes 6.9 ms for one environment, and as a graph 2.0 to
2.6 ms, of which encoding the commands is 0.35 ms: the rest is the GPU running 333 small
commands. With 4,096 environments both take about 16 ms, because the GPU is busy throughout
and the Python work overlaps with it. Two variations of the launch were timed and dropped.
Committing a whole graph as one command buffer was slower for one environment, a median of
7.3 ms, and no faster for more. Declaring each buffer once in a compute pass, instead of with
every command that uses it, made no difference that could be measured.

**Memory.** Every command holds its buffers, so launching a graph never touches memory that
was returned to the system. That alone is not enough for the arrays that a capture makes,
such as the temporary arrays of a simulation step: when such an array is freed, the allocator
would hand its buffer to the next array of that size, and the graph would overwrite that
array with every launch. A buffer that is allocated during a capture therefore belongs to the
graph: when its array is freed, the allocator passes the buffer to the graph, and takes it
back when the graph is destroyed. Arrays that existed before the capture are the caller's to
keep alive for as long as the graph is launched, as with CUDA graphs.

A graph so keeps the temporary arrays of its capture for itself, where calls that are not
recorded share the idle buffers of the allocator. The temporary arrays of a physics step for
4,096 MicroDuck environments are 2.6 GB. mjlab records one graph of a step and one of the
forward computation, which hold 5.2 GB between them, twice what the two calls left idle when
they were issued directly. For the Unitree G1 task the graphs hold 181 MB against 94 MB.
All but 0.1 GB of the 2.6 GB is scratch memory of MuJoCo Warp's convex collisions, which a
simulation reserves for as many pairs of geoms as it has room for contacts unless it is told
a number: with room for 8 pairs in an environment instead of 35, the two graphs hold 1.3 GB,
see [Testing Strategy](#testing-strategy).

**What a capture rejects.** A graph holds only what the GPU does, and what it records has not
run when the capture ends. Host code would therefore read memory that the recorded kernels
have yet to write, and what the host does itself would happen once, at capture time, and be
missing from every launch of the graph. Each of these raises an error during a capture
instead:

- Host operations on arrays of the device. They all pass through
  `_synchronize_host_memory()`, which raises, as `wp.synchronize_device()` does on a CUDA
  device that is capturing.
- The fills and copies that the host does, see [Launch](#launch).
- `wp.capture_if()` and `wp.capture_while()`, which read their condition on the host. Outside
  a capture, both accept a graph as a branch or a loop body and launch it from the host.
- `wp.capture_launch()`, as on the other devices.
- `apic=True`, which asks for a graph that `wp.capture_save()` can write to a file.

A capture is a state of the device, so launches from every thread are recorded while it is
active, and only one capture can be active.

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
| Only a kernel function can declare `threadgroup` memory, and no constructor runs there | A kernel declares the storage of its shared tiles as words, and functions that it calls do not use tiles in blocks of several threads |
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

Two settings make the arithmetic of the header give the same bits as on the CPU. `#pragma STDC
FP_CONTRACT OFF` keeps a product and a sum two operations, as the compiler of CPU kernels does:
without it the sums of products in `wp.dot()` and `wp.cross()` were fused on Metal only.
`sqrt()` is `metal::precise::sqrt()`, since the default one was off by up to 2 ulp for a
quarter of 200,000 random arguments, and `wp.length()` and `wp.normalize()` with it. With both,
sums, products, quotients, square roots, `wp.dot()`, `wp.cross()`, `wp.length()`,
`wp.normalize()`, the product of a matrix and a vector, and `wp.quat_rotate()` gave equal bits
on both devices for 200,000 random arguments each. `sin`, `cos`, `acos`, `atan2`, and `exp`
still differ by up to 4 ulp and `pow` by up to 29. An environment step of the MicroDuck task
with 4,096 environments took 78.3 and 78.4 ms with the header as it was, 79.2 and 80.0 ms
with the precise square root and the constructors below, and 77.5 ms with contraction off as
well: differences within what two runs of one setting differ by.

The default constructors of `vec_t` and `mat_t` are defaulted. `vec_t()` is then still zero,
while a variable that generated code declares and assigns later is not filled with zeros
first, as its scalars never were, see [GPU compiler defects](#gpu-compiler-defects).

Which functions the header needs was decided by compiling the kernels of MuJoCo Warp, not by
porting the native headers wholesale, see [Alternatives Considered](#alternatives-considered).

Structs get a reduced template on Metal: the fields and a constructor. The helpers that the CPU
and CUDA templates add serve reverse mode and tiles.

### Tiles

On CUDA the threads of a block cooperate on a tile that lives in shared memory. On the CPU a
block has one thread by default, and each tile operation is a loop over the elements. Metal
has both. `metal_builtin.h` holds the tile functions twice, chosen by the `WP_TILE_BLOCK_DIM`
that the source of a module defines: loops written for one thread, and functions for the
threads of a larger block, which follow the design of the cooperative native headers and are
not ports of them. A module is built once for each block size that its launches use, as on
the other devices.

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
`wp.tile_sort()`, `wp.tile_assign()`, `wp.tile_diag_add()`, `wp.tile_argmin()` and
`wp.tile_argmax()`, and the Cholesky factorization, in place and into a new tile, and solve in
both fill modes. Tiles have one or two dimensions. A kernel that uses any other tile operation
is left out of its module like any kernel that uses a builtin the header lacks.

A function takes a tile through a template parameter and a reference, which gets the address
space `thread`, since the tile is a local variable of the caller.

`wp.tile_sort()` is an insertion sort. The other devices use bitonic and radix sorts, which
pay off for tiles far larger than the tens of elements that MuJoCo Warp sorts.

**Blocks of several threads.** A block is a threadgroup, and the index of a thread in its
group is its lane. The two kinds of tile are those of CUDA:

- A register tile is spread over the threads of the block. Each thread keeps the elements
  whose index leaves its lane as the remainder of a division by the block size, so the
  threads work on matching elements of register tiles without sharing memory.
- A shared tile is in threadgroup memory. A thread can read any of its elements once the
  threads that stored them have passed a barrier, which is why every function that stores
  into a shared tile ends in `tile_sync()`, a `threadgroup_barrier()`.

MSL lets only a kernel function declare threadgroup memory, and a thread learns its lane from
a parameter of the kernel function. The functions for larger blocks therefore take the lane
first and the tile that they fill next, and `metal_cooperative_tile_call()` rewrites the tile
statements of a kernel to match: `x = wp::tile_load<...>(a, i);` becomes
`wp::tile_load<...>(_wp_lane, x, a, i);`. The kernel declares the storage of each shared tile
that it owns. `metal_threadgroup_storage()` writes it as an array of 64-bit words with a
typed pointer to it, because Metal does not construct a vector or a matrix in threadgroup
memory, which a declaration of an array of them asks for.

Threadgroup memory costs time, see [what larger blocks gain](#tiles) below, so a shared tile
gets it only if a statement needs the tile shared. `metal_thread_tiles()` picks the shared
tiles whose statements are all tile functions in which a thread reads and stores only its own
elements: construction, loads, stores, maps, reductions, `+=`, the product with a scalar, and
the gather, for the tile that it fills and for its tile of indices. The kernel declares such a
tile as a register tile, and the functions, which are templates over the kind of tile, work on
it unchanged. The tile of indices of `wp.tile_load_indexed()` is the case that matters, because
Warp places it in shared storage whatever the kernel asks for, and it is as large as the tile
that it gathers. The functions are listed by name in `_METAL_THREAD_TILE_FUNCTIONS`. A function
that is missing there only keeps its tiles shared, where a wrong entry would let a thread read
an element that another thread holds.

The operations divide their work among the threads as follows:

- **Element by element**, for loads, stores, maps, `+=`, and `wp.tile_matmul()`: each thread
  computes the elements of the result that are its own. The operands of a matrix product are
  shared tiles, because a thread reads a whole row of one and a whole column of the other.
- **Reductions**: each thread folds its own elements and leaves the result in threadgroup
  memory that the kernel declares for the statement. After a barrier, every thread folds the
  results of all lanes in the order of the lanes. Every thread then holds the result, so
  reading its element needs no barrier and is valid in a branch that only some threads take.
  MuJoCo Warp reads it that way, in the one thread of each block that writes the output. The
  order of the operations is fixed, and it is that of the CPU when the tile has no more
  elements than the block has threads.
- **Cholesky factorization**: step `j` completes column `j` of the factor. Each thread divides
  the elements of the column in its rows by the square root of the diagonal element. After a
  barrier, the threads subtract the products of the elements of that column from the columns
  that are left. They count through the elements that are left, row by row, and a thread takes
  those whose number leaves its lane as the remainder of a division by the block size, so a
  step keeps every thread of the block busy however few rows are left. The row of element `t`
  follows from the square root of `8 t + 1`, with one comparison in case the root comes out
  just below a whole number. The square root of the diagonal element is stored after the
  barrier, because every thread reads the element before it. The threads of a block of more
  than 32 do not all run in step with each other, so one of them would otherwise read the root
  in place of the element.
- **Cholesky solve**: forward and back substitution go through the columns of the factor in
  the same way. A step subtracts the term of the element that was solved last from the
  elements that are still open, each thread for its rows.

A row of a matrix belongs to the thread whose lane is the remainder of the row index divided
by the block size, so a block with fewer threads than the matrix has rows gives a thread
several rows.

Every thread of a block has to reach a barrier, or none, as with `__syncthreads()` on CUDA.
Tile statements other than the read of an element therefore belong in code that all threads
of a block run alike.

**Which launches get larger blocks.** `_resolve_launch_block_dim()` cannot decide the block
size on Metal, because it depends on the kernel, so `_load_metal_kernel()` decides it for each
launch. A launch that asks for a `block_dim` above 1 gets it if `metal_kernel_cooperates()`
accepts the kernel:

- the kernel has tiles,
- each tile function that it calls has a version for larger blocks,
- it reads single elements only from shared tiles and from the results of reductions,
- the shared tiles that it keeps in threadgroup memory and the parts of its reductions fit
  there, in 32 KiB on the Apple M3 Max, and
- no function that it calls takes, returns, or creates a tile.

The module is then built for that block size, and the kernel has to compile in it. One that
does not is recorded like any kernel that is left out of a module, see
[Partial modules](#partial-modules), and later launches do not try again. Every other launch
runs the kernel with one thread in each block, from the module that is built for that. This
is slower and computes the same, so it is not an error: programs written for CUDA pass
`block_dim` to tune a launch. `wp.block_dim()` returns the size that a kernel runs with.

These have a version for larger blocks: `wp.tile_zeros()`, `wp.tile_ones()`, `wp.tile()`,
`wp.tile_arange()`, `wp.tile_load()`, `wp.tile_load_indexed()`, `wp.tile_store()`, the three
views, the read of an element, `+=` between tiles, the product with a scalar,
`wp.tile_map()` and the operators that map, `wp.tile_reduce()`, `wp.tile_matmul()`, and the
Cholesky factorization and solve. A kernel that uses `wp.tile_sort()`,
`wp.tile_scan_inclusive()`, `wp.tile_scatter_masked()`, `wp.tile_assign()`, or
`wp.tile_diag_add()` runs with one thread in each block.

`wp.launch_tiled()` adds the lane as a trailing dimension of the launch, whose extent is the
block size. On Metal it passes its request on as a `_TiledBlockDim`, and `launch()` adds the
dimension once the block size is known. The native launch dispatches threadgroups of
`block_dim` threads, and fails with an error if a threadgroup of the kernel cannot have that
many, which is 1,024 on the Apple M3 Max. `wp.launch()` with a `block_dim` works alike for a
kernel that builds a tile from the values of its threads with `wp.tile()`.

A `wp.launch()` whose last dimension is its `block_dim` is `wp.launch_tiled()` written out, as
the documentation of that function says. Its kernel then expects as many lanes as
`wp.block_dim()` returns, which one thread in each block does not give it: the sparse solver
of MuJoCo Warp for elliptic cones divides the entries of a matrix among `wp.block_dim()`
lanes, launches one lane on the CPU only, and added most entries several times on Metal. Such
a launch therefore gets a last dimension of 1 if its kernel runs with one thread in each block
and depends on its block, which `metal_kernel_depends_on_block()` decides: the kernel, or a
function that it calls, has a tile or reads `wp.block_dim()`. A launch of one dimension is left
as it is, since that dimension can count the data.

**What larger blocks gain.** One thread per block makes a tiled kernel as slow as one GPU
thread, which runs serial code far slower than a CPU core does, and that time hardly depends
on the number of blocks until they fill the GPU. The times below are those of launches that a
simulation step makes, repeated on their own without a wait in between, with one thread in
each block and with the block size that MuJoCo Warp asks for, as the eighth stage left them:

| Kernel | Blocks | One thread | Block size | Cooperating |
| --- | --- | --- | --- | --- |
| Factorization and solve of a 20x20 system, MicroDuck | 64 | 0.32 ms | 32 | 0.07 ms |
| | 4,096 | 0.47 ms | 32 | 0.25 ms |
| Contact rows of the constraint Jacobian, with maps and a reduction, MicroDuck | 64 | 1.30 ms | 32 | 0.20 ms |
| | 4,096 | 2.36 ms | 32 | 0.39 ms |
| Factorization and solve of a 35x35 system that is gathered through a tile of indices, Unitree G1 | 256 | 2.39 ms | 32 | 0.23 ms |
| | 4,096 | 3.26 ms | 32 | 1.58 ms |

The solver's product `J^T D J`, which for the 20 degrees of freedom and about 35 constraint
rows of a MicroDuck world took a single thread between 3.3 and 4.5 ms whatever the number of
worlds, cannot be repeated this way, because it returns early for worlds that have converged.
Timed in the step by waiting for the GPU before and after its launches, it went from 6.7 to
0.6 ms for 4,096 worlds in blocks of 96 threads, of which about 0.25 ms is the wait.

The gain shrinks as the launch grows. With a few hundred blocks the GPU has cores to spare,
and the threads of a block work at the same time for free. With 4,096 blocks of 32 threads
the GPU is full, and the time follows the arithmetic and the barriers of all blocks, and the
threadgroup memory that the kernel declares.

The 35x35 kernel shows both. Of its 1.6 ms, the factorization of the eighth stage was 1.1 ms,
measured by leaving parts of the kernel out, because its steps kept ever fewer threads busy,
see [Alternatives Considered](#alternatives-considered). The kernel also declared 10.1 KB of
threadgroup memory, half of it for its tile of indices. A kernel written after it, in 4,096
blocks of 32 threads, went from 1.67 to 1.06 ms with the factorization of the tenth stage, and
to 0.62 ms with the indices kept by the threads as well. The launches of a simulation step,
repeated on their own in pairs with the code of the ninth stage, went from 1.6 ms to between
0.6 and 0.7 ms for the 35x35 kernel, and from 0.25 to 0.18 ms for the 20x20 kernel of the
MicroDuck. In blocks of 64 threads the 35x35 kernel takes 0.6 ms for 4,096 blocks, and 0.12 ms
for 256 against 0.2 ms in blocks of 32.

**Threadgroup memory.** The more of it a kernel declares, the longer a launch of many blocks
takes, whether the kernel uses the memory or not. A kernel written in MSL by hand that factors
a 35x35 matrix in each of 4,096 blocks of 32 threads takes 0.34 ms with the 4.9 KB of the
matrix in threadgroup memory. With another 4.9 KB declared, of which one thread stores one
element, it takes 0.62 ms, with another 19.6 KB 1.59 ms, and with another 27.6 KB 2.37 ms. For
64 blocks the added memory changes nothing, and for 256 blocks another 19.6 KB takes the
kernel from 0.05 to 0.13 ms. The times fit a GPU that runs as many threadgroups at a time as
about 2.5 MB of threadgroup memory hold, 512 with 4.9 KB each and 100 with 24.5 KB. That is
an inference from these times and not a documented limit. It is the reason for
`metal_thread_tiles()`, with which the 35x35 kernel declares 5.2 KB. It would also explain
what blocks of 64 threads gain for that kernel, since a block then brings twice the threads
to the same memory.

### Native snippets

A `@wp.func_native` snippet is C++ that the author wrote for the CPU and CUDA compilers. Metal
compiles it as written, after `long long` is replaced by `long`, with macros standing in for
what portable snippets use: `CUDA_CALLABLE`, `WP_TILE_SYNC()`, which is a barrier in blocks of
several threads and nothing in others, and the 64-bit bit scans `__builtin_ctzll()` and
`__builtin_clzll()`. A snippet that Metal still cannot compile is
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
a patch to its simulation class, which is kept outside this repository, at
https://github.com/CoderGangW/metalwarp with the other patches and the scripts of this document:

- **Two devices.** mjlab uses one device name for PyTorch and for Warp. A setting names the
  Warp device separately, so that the tensors stay on `"cpu"` while the simulation runs on
  `"metal"`.
- **Graphs.** mjlab captures a step, a forward pass, and a reset as graphs and replays them,
  and the patch lets it do so on the device, see [Graph capture](#graph-capture). The graph of
  the sensing kernels is left out, because they run on the CPU.
- **Waiting after simulation calls.** Each call that launches kernels, such as a step or a
  reset, ends with `wp.synchronize_device()`, so that the tensors are settled whenever mjlab's
  own code runs.
- **A fixed number of solver iterations.** MuJoCo Warp's solver ends early through
  `wp.capture_while()`, which reads a flag on the host, and so waits, in every iteration, and
  which a graph on the device cannot record. Its other mode runs all iterations and skips the
  worlds that have converged.
- **Sensing on the CPU.** Ray casts need a BVH, which the device does not have. The patch
  makes CPU arrays over the memory of the model and data arrays, and runs the BVH refit and the
  ray casts as CPU kernels on them, in place.
- **Larger blocks for larger systems.** MuJoCo Warp launches its Cholesky kernels in blocks
  of 32 threads. For a model with more than 32 degrees of freedom the patch sets 64 in the
  `block_dim` of the model, see [Testing Strategy](#testing-strategy).
- **Overflow warnings.** MuJoCo Warp reports a step with more constraints or contacts than
  its arrays hold through `wp.printf()`, which prints nothing on the device, so a simulation
  that drops constraints would look like any other. After each step the patch compares the
  counts with the limits on the host and warns. The kernels of the convex collisions, one
  for each pair of geom types, count the pairs of geoms that they take scratch memory for in
  an array that is gone with the step, and leave out a pair that finds none left. Each takes
  memory for a pair of the broadphase once at most, so the patch warns when the scratch
  memory has not room for all the pairs that the broadphase found: it can warn about a step
  that lost no contact, and cannot miss one that did.

The MicroDuck task pins mjlab 1.3.0 and MuJoCo Warp 3.8.1, and five more changes there are
not about the device: mjlab 1.3.0 gets two options of mjlab's main branch, one that leaves
the sites for visualization out of the model and one that sets for how many pairs of geoms in
a world the convex collisions reserve their scratch memory, its trainer can keep the policy
on another PyTorch device than the tensors of the environment and then averages what the
environment logs on the device of the environment, the trainer can have several processes
step the environments, a share each, and MuJoCo Warp 3.8.1 computes the constants that derive
from a model in a few launches instead of a few hundred, see
[Testing Strategy](#testing-strategy).

### GPU compiler defects

Metal compiles a kernel twice. The front end turns the source into an intermediate form when
the library is created, and the GPU compiler turns that into machine code when a pipeline is
created. The front end does little optimization: it neither unrolls loops nor inlines large
functions. On the Apple M3 Max under macOS 27.3 the GPU compiler mishandles thread-local arrays
in the ways listed below. The wrong results are silent. That the front end is not at fault was
checked by running its output for the failing kernels on the CPU, where it computes the right
values. Each defect was reduced to a Metal program that does not involve Warp, and reported
to Apple with that program: FB25816588, FB25816598, FB25816609, and FB25816621, in the order
below.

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

**Reads with a variable index miss what a copy stored after a zero fill.** In the convex
collisions of MuJoCo Warp a function that receives a struct by value reads a four-component
integer vector of it at an index known only at run time. Generated code copies the vector into
a temporary first, which it declares at the top of the function, where the default constructor
filled it with zeros. The read returned 0, while a read of the same temporary with a constant
index returned the value. The output of the front end is in order: the fill, the stores of the
elements with constant indices, and the load with the variable index follow each other in one
block. The temporaries of the caller were read right, and so were the temporaries of the same
function that hold 4x3 matrices. Unlike the three above, this one was not reduced to a small
program and not reported: the same functions give the right values in a small kernel, with 35
thread-local arrays where the failing one has 936. Without the zero fill every read was right.
With the fill and the read written as a loop of comparisons, one temporary of five still read
0, so a constant trip count does not protect a loop either.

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
  returns a tile or a value of more than 16 components, where a struct counts with all that it
  holds. A struct with 24 three-component vectors arrived intact by value however it was
  written, but MuJoCo Warp's `GJKResult`, 55 scalars of which three 4x3 matrices are the
  largest members, came back wrong from functions that stayed out of line: two meshes that
  overlap by 0.107 got a distance of 0. Small kernels with a struct of that shape gave the
  right values under either rule, so that test of MuJoCo Warp is the check for this one.
  `WP_NOINLINE` expands to nothing so that
  `@wp.func(inline=False)` cannot conflict with the pragma. Generated functions return several
  values through references that they only write, which is not affected either.
- Vectors and matrices of more than 32 components are rejected. Tiles are larger, and are read
  and written through the loops of `metal_builtin.h`, whose trip counts are constant.
- A variable that generated code only declares is not filled with zeros, because the default
  constructors of `vec_t` and `mat_t` are defaulted. Generated code assigns a temporary before
  it reads it. `vec_t()` and `mat_t()` are still zero, and the locals of `metal_builtin.h` are
  initialized with `{}`.

These avoid the conditions under which the defects were seen, not a known root cause. Neither
the loop pragma nor the inlining changes the step time of the MuJoCo Warp models measurably,
and `collision_driver_test` of MuJoCo Warp, which compiles a kernel for each test, took 149 s
before a struct counted with all that it holds and 103 to 111 s after.

The program above for reads with a constant index returned the right value for 33, 47, and 64
elements when it was run again for this stage, on the same machine and system version, so the
limit of 32 components may no longer be needed. Whether it is can only be told by running the
kernels that the limit rejects, since the defect of this stage shows that a small program
passes where a large kernel fails.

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

### Loop limit

Nothing stops a kernel that does not end. The device runs it until it returns, the other
users of the GPU wait, the window server among them, and macOS restarts the machine once the
window server has not answered for two minutes, see [Testing Strategy](#testing-strategy).
A kernel cannot tell the host what it is doing either, since `wp.printf()` compiles to
nothing.

`wp.config.metal_loop_limit` bounds what a thread runs. With a limit, every loop of generated
code starts each iteration with a call that counts it. The count belongs to the thread and
not to the loop: the kernel holds it and passes it to every generated function, as a first
argument that code generation adds to the definitions and the calls. Nested loops, and loops
in functions that are called from loops, therefore share one limit instead of multiplying
theirs. A thread that reaches the limit leaves the loop that it is in and every loop that it
enters afterwards, and runs to the end of the kernel with what its variables hold.

The thread also reports its kernel. A launch of a kernel with a limit appends two things to
the arguments, as the last member of the struct that the kernel reads them from: the address
of a word of device memory and a number that stands for the kernel. The thread stores the
number with a compare-and-exchange that succeeds while the word is zero, so that the word
keeps the first kernel that reported. The host reads the word whenever it has waited for the
device, which it does before it touches array memory, and raises an error that names the
kernel and says that what the kernel wrote is not valid. Another Metal backend for Warp,
[warp-metal](https://github.com/innate-inc/warp-metal), reports errors of its kernels
through a word that the host reads at synchronization too.

The limit is one of the options that a module is built with, so modules with and without it
are cached apart, and without it the generated source is what it was. The loops of the tile
functions of `metal_builtin.h` are not counted, since the sizes of the tiles bound them, and
neither are native snippets, which are compiled as written.

### Alternatives Considered

**GPU-private buffers with explicit transfers.** This is how the CUDA backend works. On unified
memory it would add a transfer for every host access and a second set of memory operations,
with no benefit.

**One buffer binding per array.** Metal limits a kernel to 31 buffer bindings, which large
kernels exceed, and arrays inside structs could not be bound at all.

**Changing `Adjoint` to emit structured loops for every device.** This would touch the code
generation of the CPU and CUDA backends. The rewrite is a Metal-only pass over the emitted
statements, in the same place where CUDA grid-stride kernels already rewrite `return`.

**One thread per block for every tiled kernel.** The third stage chose this because it reuses
the semantics that the CPU defines and the tiles of MuJoCo Warp are a few dozen elements wide.
It bounds a tiled kernel by the speed of one GPU thread, and the seventh stage measured the
tiled kernels to be most of what the GPU computes in a step. It remains what a kernel falls
back to, see [Tiles](#tiles).

**Porting the cooperative native headers.** They rely on lambdas, on functions that allocate
shared memory, and on a thread index that any function can ask for, none of which MSL has.
The functions for larger blocks are written for MSL instead and take what they need as
arguments.

**Kernels written by hand for the solver.** The factorization and the solve of MuJoCo Warp's
solver were written in MSL by hand, with the same division of work among the threads, to see
what generated code leaves behind. The generated kernels take the same time, so kernels that
serve one library would gain nothing.

**An error for a kernel whose threads cannot cooperate.** `block_dim` tunes a launch on the
other devices, and a kernel computes the same with one thread in each block, so the launch
falls back without one.

**The result of a reduction in one thread.** Only the thread that folds last would hold it,
and the others would need a barrier to read it. MuJoCo Warp reads the result inside a branch
on the lane, where a barrier is not allowed. Every thread folds the parts instead, which
costs a loop over the lanes.

**Offsets of matrix elements without division.** A layout turns the row-major index of an
element into its offset with a division and a remainder by the number of columns. Passing the
row and the column to the accessors of the factorization changed its time by less than the
runs vary, so the accessors keep one index.

**A block size other than the requested one.** The size that is fastest depends on the kernel
and on its tiles. The 35x35 systems of the Unitree G1 are factored and solved in less time in
blocks of 64 threads than in the 32 that MuJoCo Warp asks for, see [Tiles](#tiles), while the
hand-written kernel factors a 20x20 matrix in 0.071 ms in blocks of 32 and in 0.085 ms in
blocks of 64. A kernel can also depend on the size that it asked for, which `wp.block_dim()` returns.
The request is therefore taken as it is, and the program that launches chooses, as the patch
to mjlab does, see [PyTorch and mjlab](#pytorch-and-mjlab).

**The largest threadgroup for every launch.** Apple's sample for calculations on a GPU does
this, and it schedules the fewest groups. It is the slowest size for launches of a few
thousand threads, which are most of a simulation step with as many worlds, see
[Launch](#launch).

**A threadgroup size chosen for each launch.** Large groups for launches of many threads would
save the scheduling of small groups where it shows. The saving is about 10 microseconds for a
launch of a million threads, which is not worth a rule that needs tuning for each GPU.

**Tiles in device memory.** Keeping tile storage in a scratch buffer would also avoid the
first compiler defect, since it does not occur there. It needs a per-thread allocation that
every tiled launch sizes and binds, where the loop pragma is one macro. For the shared tiles
of blocks of several threads it would take the place of threadgroup memory, whose cost the
tenth stage measured, see [Tiles](#tiles). The hand-written kernel of that stage factors a
35x35 matrix in each of 4,096 blocks of 32 threads in 0.27 ms with the matrix in a device
buffer, against 0.34 ms in threadgroup memory. In blocks of 64 threads the buffer gains
nothing, with 0.28 ms against 0.26 ms. The buffer grows with the launch, to 20 MB for those
matrices, and every launch would have to size and bind it. The tenth stage moves only the
tiles that a thread can keep to itself, which needs no memory outside the kernel.

**A factorization that computes each column from the columns before it.** The eighth stage
factored this way. Step `j` computed column `j`, each thread a sum of `j` products for each of
its rows, and the thread of row `j + 1` a second sum for the diagonal element of that row. The
rows up to `j` are complete, so their threads wait, more of them with every step, and the
block waits for the thread with the two sums. Written in MSL by hand, a kernel that factors a
35x35 matrix in each of 4,096 blocks of 32 threads takes 0.62 ms this way, 0.39 ms with the
second sum folded into the first, and 0.34 ms with the steps that [Tiles](#tiles) describes,
0.10 ms of which are the load and the store of the matrix. The folded sums gain little from
more threads, because a row has one thread however large the block is: in blocks of 64
threads they take 0.37 ms against 0.26 ms. They are slightly ahead for 35x35 matrices in
blocks of 16 threads, with 0.52 ms against 0.55 ms, and for 20x20 matrices in blocks of 64,
with 0.081 ms against 0.085 ms.

**Square roots at the end of the factorization.** A step can leave its column as it is and
divide the products by the diagonal element instead, and one pass at the end scales the
columns. A step is then a single phase with one barrier. In the hand-written kernel this
takes the same time in blocks of 32 threads, which MuJoCo Warp asks for, 2% less in blocks of
64, and 7% less in blocks of 128, with factors of the same accuracy. The steps stayed the
plain ones for a gain that small.

**The place of an element without a square root.** A thread could step from each of its
elements to the next and carry the row and the column along. A step of the block size can
cross several short rows, so this needs a loop, and the hand-written kernel takes 0.49 ms
with it against 0.34 ms. Folding the triangle into a rectangle, whose rows have one length,
needs a division and a remainder in place of the root and takes 0.42 ms.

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

**Warp's operation stream for graphs.** A CPU capture records into the operation stream of
API Capture, which can also be saved to a file and loaded in another process. That stream
names kernels by key and module hash and describes arrays as regions to relocate, and replaying
it on the device would need an executor that resolves both for Metal. A graph of the device is
only ever launched in the process that captured it, where the pipeline objects and GPU
addresses are at hand, so it keeps those. Saving a graph is not supported.

**Running the kernels while they are recorded.** A capture that also runs what it records
would let host code read arrays during the capture. It would also make the device differ from
the CPU and CUDA devices, where a capture runs nothing, in programs that are otherwise the
same: mjlab captures its graphs once when a simulation is created, and would start one step
ahead.

**An indirect command buffer.** Metal can encode compute commands into a buffer once and
execute them again later, which would remove the encoding of a launch as well. It needs
pipelines that are compiled for it, arguments in buffers instead of inline, and barriers to
keep the order of commands that it would otherwise run concurrently. Encoding again from the
recorded commands needed no change to how kernels are compiled or launched, and it is a sixth
of the time that a graph of a physics step takes for one environment, less for more.

**Loops and branches in a graph.** The condition of `wp.capture_while()` lives in memory that
the host can read, so a native loop could wait for the GPU, read it, and encode the body
again, without Python. MuJoCo Warp's solver would then stop early instead of running a fixed
number of iterations, at the price of a wait in every iteration. It was not built, because the
fixed number runs without waiting, and the kernels of an iteration skip converged worlds. A
loop would also seldom end early for many worlds, because it runs until the last of them has
converged: with 4,096 MicroDuck environments a world needs 5 of the 10 iterations on average,
and the slowest world of a simulation call needs all 10 in more than 99 calls of 100.

**The memory pool functions for the Metal pool.** `wp.set_mempool_enabled()` and
`wp.set_mempool_release_threshold()` describe what the allocator does, but they are documented
for CUDA and raise an error for every other device, and code checks `is_mempool_supported`
before it uses CUDA calls. The limit is an attribute of the allocator until those functions
are opened to other devices.

**A Metal heap.** Sub-allocating arrays from an `MTLHeap` would also serve arrays of new
sizes from memory that was used before. It needs native code and its own bookkeeping of free
ranges. Reusing whole buffers took a few lines and removed the cost that was measured.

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
| Tile operations outside `metal_builtin.h`, including `wp.tile_fft()`, `wp.tile_lu()`, the triangular solves, `wp.tile_view()`, and `wp.tile_matmul()` with an output tile | Code generation or Metal compiler |
| Tiles with more than two dimensions | Metal compiler |
| Tiles as parameters of user functions | Metal compiler |
| A `block_dim` above the threads that a threadgroup can have, 1,024 on the Apple M3 Max, for a kernel whose threads cooperate on tiles | `launch()` |
| Indexed and Fabric arrays | Code generation |
| Arrays created inside kernels | Code generation |
| Array views that take a slice | Metal compiler |
| In-place updates of part of an array element, such as `a[i][0] += x` | Code generation |
| Builtins outside `metal_builtin.h`, including `wp.rand*`, noise, `wp.inverse()`, `wp.quat_slerp()`, `wp.cbrt()`, `wp.erf()`, `print()`, and `wp.atomic_cas()` | Code generation |
| `wp.atomic_*` on elements other than `int32`, `uint32`, and `float32`, or their vectors and matrices for `atomic_add` | Metal compiler, through a `static_assert` |
| `@wp.func_native` snippets that are not portable to Metal | Metal compiler |
| `wp.ref` parameters | Code generation |
| Deterministic mode | Code generation |
| During a graph capture: host operations on arrays of the device, such as `numpy()` and `wp.synchronize_device()`, fills and copies that the host does, `wp.capture_if()`, `wp.capture_while()`, and `wp.capture_launch()` | The operation |
| Saving and loading graphs: `apic=True`, `wp.capture_save()`, `wp.capture_load()`, `wp.capture_load_from_bytes()` | `wp.capture_begin()`, the functions |
| `wp.capture_pause()`, `wp.capture_resume()`, and external captures | Existing CUDA-only checks, `wp.capture_begin()` |
| Streams, events, and memory pools | Existing CUDA-only checks |
| `record_cmd=True` | `launch()` |
| `wp.Bvh`, `wp.Mesh`, `wp.HashGrid`, `wp.Volume`, and textures | Their constructors |
| Launches of more than 2^32 - 1 threads | `launch()` |
| DLPack export | `to_dlpack()` |

`wp.printf()` is not an error: it compiles to nothing, so its output is lost on Metal. MuJoCo
Warp reports constraints and contacts beyond the size of its arrays that way, and the patch
to mjlab checks for them on the host instead, see [PyTorch and mjlab](#pytorch-and-mjlab).
`@wp.func(inline=False)` is accepted and ignored, see
[GPU compiler defects](#gpu-compiler-defects). `block_dim` is accepted and ignored for a
kernel whose threads cannot cooperate on its tiles, which then runs with one thread in each
block and computes the same, see [Tiles](#tiles): a kernel that uses `wp.tile_sort()`,
`wp.tile_scan_inclusive()`, `wp.tile_scatter_masked()`, `wp.tile_assign()`, or
`wp.tile_diag_add()`, that reads single elements of a register tile other than the result of
a reduction, that calls a function which creates a tile, or whose shared tiles, apart from
those that its threads keep, exceed the threadgroup memory of the device.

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
on conditions that queued kernels write, and another sorts tiles. One more factors a matrix
with a diagonal added into a new tile and copies tiles into larger ones.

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

The MicroDuck walking task of `microduck_rl` ran the same comparison and training on the
releases it pins, mjlab 1.3.0 and MuJoCo Warp 3.8.1, with the same patch to mjlab. That robot
falls within a few steps of random actions, so the runs drift apart much sooner, again by the
amounts of a CPU run with perturbed actions. A viewer of 16 environments runs at a seventh of
real time with the simulation on the device, for the same Python cost.

For the sixth stage a test frees arrays and checks that their buffers come back, that an
array of zeros does not show the contents of the array before, and that the allocator keeps
no more idle memory than its limit. With 4,096 MicroDuck environments the device stepped
about five times as many environments per second as the CPU before buffers were reused and
twelve times as many after, and PPO training went from about 5,000 to 11,000 steps per
second. The observations still differ from the CPU's by the amounts of the perturbed run.
The Unitree G1 task on MuJoCo Warp 4.0.1, which allocates far less in a step, gained about a
tenth. In the MicroDuck step that remains, the tensor computations of mjlab on the CPU are
about a third of the time.

For the seventh stage a test fills arrays with values of one to twelve bytes and copies
between arrays and inside one, between launches, and compares the arrays with the CPU. It
includes the sizes and offsets that the host handles and a copy between overlapping ranges.
Another multiplies tiles in a loop whose first product is NaN. A tile made in a run-time loop
takes the storage of the one from the iteration before, and `wp.tile_matmul()` used to add the
old contents of its result scaled by zero, so every later product became NaN too. The
function now leaves the result unread, as the other devices do.

An environment step of the MicroDuck task under mjlab waited for the GPU 58 times before this
stage, 53 of them for fills and copies inside MuJoCo Warp, and waits 5 times after it. The two
changes were timed in pairs of runs that differ only in them: the old group size through the
environment variable, and fills and copies done by the host. The environment step of that
task took 1.4 to 1.7 times as long without the changes for 1 to 256 environments, 1.75 times
as long for 1,024, and 1.5 times as long for 4,096. The fills and copies make the difference
for few environments, where the GPU has little to do and the step is a chain of waits, and
the threadgroups for many. The Unitree G1 task took 1.2 to 1.3 times as long without the
changes for 256 environments and 1.5 to 1.6 times as long from 1,024.

With 4,096 MicroDuck environments the device now steps about 23,500 environments per second,
against 14,500 after the sixth stage and 1,200 on the CPU, and PPO training runs at about
16,000 steps per second. The Unitree G1 task steps about 17,700 environments per second with
4,096 environments. An environment step of 16 MicroDuck environments went from 109 to 67 ms,
which is still more than three times the 20 ms of simulated time that it covers. Trajectories
and observations were compared with the CPU as for the earlier stages.

For the eighth stage the tile tests launch with blocks of several threads, and their kernels
record `wp.block_dim()`, so that a kernel which falls back where it should cooperate fails its
test, as does the opposite. The factorization and the solve run in blocks with more threads
than the matrix has rows, with fewer, and with one. Maps, a reduction, a matrix product, and a
gather through a tile of indices run in blocks of 32 threads. A kernel that takes the lane as
a launch coordinate reduces a tile that is larger than its block and stores the result from
one thread, and a plain launch with a block size sums the values that the threads of each
block hold. A kernel that sorts a tile, one that calls a function which creates a tile, and
one that loads a 96x96 tile, which is more than the threadgroup memory of the Apple M3 Max
holds, run with one thread in each block and agree with the CPU. So does a kernel that passes
a register tile and a shared tile to a function and finds the smallest and the largest element
of a tile. A kernel that divides entries among the lanes of its block gets one lane from a
plain launch whose last dimension is the block size. A block size above the threads of a
threadgroup raises an error.

The whole steps of MuJoCo Warp for the humanoid and the Unitree G1, and the observations of
the two mjlab tasks, were compared with the CPU as for the earlier stages and differ by the
same amounts.

The stage was timed in pairs of runs that differ only in it, by forcing one thread in each
block. Without the stage an environment step of the MicroDuck task took 1.2 times as long for
4,096 environments, 1.45 times as long for 1,024, 1.4 times as long for 64 and 256, and 1.3
times as long for one. The Unitree G1 task took 2.2 times as long for 4,096 environments, 2.6
to 2.8 times as long for 256 and 1,024, 2.5 times as long for 64, and 1.8 times as long for
one. Its systems have 35 rows, which a single thread works through far more slowly than a
block does, and its solver factors one in every iteration.

With 4,096 MicroDuck environments the device now steps about 28,500 environments per second,
against 23,800 in the paired runs without the stage and 1,200 on the CPU, and PPO training
runs at about 19,400 steps per second, against 16,200. The Unitree G1 task steps about 39,900
environments per second with 4,096 environments, against 18,200. With 64 MicroDuck
environments a step takes 53 ms on the device and 68 ms on the CPU, and with 256 Unitree G1
environments between 52 and 64 ms against 157 ms. An environment step of 16 MicroDuck
environments went from 70 to 50 ms, two and a half times the 20 ms of simulated time that it
covers, and one environment takes 44 ms against 26 ms on the CPU: the Python cost of its
1,640 launches is about half of that step.

For the ninth stage a test captures launches, a fill, a copy, and two arrays that are made and
freed inside the capture, checks that nothing has run when the capture ends, launches the
graph three times, and compares the arrays with the values that three direct runs give. An
array that is made after the capture keeps its values through the launches, and the allocator
gets the buffers of the two arrays back when the graph is destroyed. A second test checks the
error of each operation that a capture rejects, and that the graph holds what was recorded
around them, which includes a fill of bytes that are not whole words. A third launches a graph
from `wp.capture_while()`. The test of fills compares ranges that start inside a word and at
an odd byte with the CPU.

The whole steps of MuJoCo Warp and the observations of the two mjlab tasks were compared with
the CPU as for the earlier stages, with mjlab launching graphs, and differ by the same
amounts. The Unitree G1 task was also run with one, two, and three environments, where its
capture failed at first on the fill of an array of one `bool` for each world, see
[Launch](#launch).

The stage was timed in pairs of runs that differ only in whether mjlab launches graphs or
calls the simulation directly. Without graphs an environment step of the MicroDuck task took
2.7 to 2.9 times as long for one environment, 2.6 times as long for three, 2.0 to 2.4 times
as long for 16 and 64, 1.8 to 2.1 times as long for 256, 1.5 times as long for 1,024, and
between 1.01 and 1.12 times as long for 4,096, in five pairs. The Unitree G1 task took 2.6
times as long for one environment, 2.0 to 2.3 times as long for 3 to 1,024, and 1.2 times as
long for 4,096. PPO training of the MicroDuck task with 4,096 environments ran at about
22,700 steps per second with graphs and 21,000 without.

With 4,096 MicroDuck environments the device steps between 26,000 and 28,900 environments
per second in those pairs, with a median of 28,700 against 26,000 without graphs, and 1,200
on the CPU. The Unitree G1 task steps about 46,200, against 39,300 without graphs. An
environment step of 16 MicroDuck environments went from between 41 and 46 ms to 20 ms, the
simulated time that it covers, and one environment takes 15 ms against 43 ms.

For few environments the CPU is the faster device once it launches graphs too. mjlab's main
branch does so, and the Unitree G1 task there takes 2 ms for one environment and 10 ms for 16
on the CPU, against 15 and 18 ms on the device, which is ahead from 64 environments, with
20 ms against 34 ms. mjlab 1.3.0, which the MicroDuck task pins, calls the simulation directly
on the CPU and takes 21, 34, and 64 ms for 1, 16, and 64 environments, against 15, 20, and
27 ms on the device. Made to launch graphs on the CPU, it takes 2.5, 12, and 43 ms. A graph on
the device still hands the GPU a few hundred small commands for each physics step, which take
it about 2 ms for one environment of either task, where the CPU runs such a kernel in a
microsecond or two.

For the tenth stage the factorization and the solve also run in blocks of 64 threads. The
threads of such a block do not all run in step with each other, and a draft of the
factorization that stored the root of a diagonal element while other threads still read the
element gave wrong factors only there. The gather runs a second time with a tile of 5,000
elements, which fits in threadgroup memory only if the threads keep its indices, and its
kernel records the block size. The kernel with the 96x96 tile now stores the transpose of the
tile, which a block has to share, and records that it runs with one thread in each block: a
tile that is only loaded and stored no longer needs threadgroup memory.

The whole steps of MuJoCo Warp for the humanoid and the observations of the two mjlab tasks,
with 1, 3, and 16 environments, were compared with the CPU as for the earlier stages and
differ by the same amounts.

The stage was timed in pairs of runs that differ only in it. The other run compiles its
kernels with the `metal_builtin.h` of the ninth stage and keeps every shared tile in
threadgroup memory. Without the stage an environment step of the Unitree G1 task took 1.24 to
1.31 times as long for 4,096 environments, in six pairs, 1.14 to 1.25 times as long for 1,024,
1.08 to 1.19 times as long for 64 and 256, and 1.03 to 1.16 times as long for 1 and 16. The
MicroDuck task took between 1.00 and 1.03 times as long for 4,096 environments, in five pairs.
Its systems have 20 rows, which the factorization of the ninth stage also handled in little
time, and for fewer environments its runs vary by more than the stage changes. PPO training of
that task with 4,096 environments ran at about 22,600 steps per second, and at 20,500 and
22,600 in the two runs without the stage.

Blocks of 64 threads for the Cholesky kernels, which is a setting of MuJoCo Warp's model and
not of Warp, take another 4 to 7% off the Unitree G1 step with 4,096 environments and nothing
that shows with 1,024 or fewer. For the 20x20 systems of the MicroDuck they add 3% to the step
with 4,096 environments. The patch to mjlab therefore asks for them on the device for models
with more than 32 degrees of freedom. With them the step of the ninth stage took 1.28 to 1.38
times as long for 4,096 Unitree G1 environments.

These runs shared the machine with other applications, and the same code steps fewer
environments per second in them than in the runs of the ninth stage: the Unitree G1 task with
4,096 environments between 52,400 and 59,900, against 40,900 to 44,500 in the paired runs
without the stage, which had measured 46,200 before, and the MicroDuck task between 25,500 and
26,900, against 24,700 to 26,300.

The eleventh stage changes no code of Warp. It looked for what an environment step of the
MicroDuck task with 4,096 environments, 135 ms at the end of the tenth stage, spends apart
from the kernels of its four physics steps, and found four costs outside of Warp. Each was
timed in runs that alternate between the two settings.

The task reserves 1,500 constraint rows for each world, the default of mjlab's velocity tasks,
and its worlds held at most 70 in 3,000 simulation calls with random actions. MuJoCo Warp
launches the kernels of its solver over every row of every world, and the model of the
actuators, which PyTorch computes, scans the rows of every world four times in an environment
step. With 128 rows a step took 96 to 104 ms against 134 to 136 ms, in three pairs, and the
observations on the CPU are the same to the last bit. The number is a setting of the task,
given when the task is started. MuJoCo Warp drops the rows beyond it and says so with
`wp.printf()`, which is why the patch to mjlab warns, see
[PyTorch and mjlab](#pytorch-and-mjlab). With 40 rows, or with room for 2 contacts in each
world, the task warns in its first steps, as the Unitree G1 task does with 20 rows or 2
contacts, and neither warns with the sizes it is run with.

mjlab 1.3.0 adds a site at the origin of every environment to the model, for visualization.
Every world holds every site, so each simulation call computes the poses of 4,103 sites in
each of 4,096 worlds, 16.8 million poses in 0.8 GB. mjlab's main branch adds these sites only
on request, and the patch brings that option to 1.3.0. A step then took 80 to 92 ms against
95 to 96 ms, in four pairs, and the observations on the CPU are again the same to the last
bit.

PyTorch computes mjlab's tensors on one thread for each performance core, 12 on the Apple
M3 Max. Most of these tensors hold some tens of numbers for each environment, and a step was
fastest with 3 to 6 threads: it took 75 to 85 ms with 4, against 85 to 99 ms with 12 and 81
to 83 ms with 2, in four runs of each. The script that starts the task sets 4.

The task changes the center of mass of bodies and the armature of joints when it resets an
environment, and MuJoCo Warp then computes the constants that derive from them again, for
every world. With 4,096 environments some environment is reset in nearly every step of a
training run. MuJoCo Warp 3.8.1 runs a triangular solve for every degree of freedom, for six
rows of the Jacobian of every body, and for every actuator, 130 solves for this model in
about 430 launches, which took 13.7 ms for 4,096 environments. Replaying the launches as a
graph saved 1 ms of them: the time is not Python's but the GPU's, for hundreds of commands
that each do little. MuJoCo Warp's main branch keeps the inverse of the inertia matrix and
multiplies with it. A patch to 3.8.1 does the same: the solves for the degrees of freedom
give the rows of the inverse, and one launch each computes the constants of all bodies and of
all actuators. That took 3.5 ms. The constants are within 4e-7 of those of the release,
relative to their size, which is how far two runs of the release are apart on the device, and
MuJoCo Warp's tests of these functions pass.

With the four changes an environment step of 4,096 environments took 72 to 91 ms, and 125 to
146 ms in the paired runs without them, which is 1.61 to 1.90 times as long, in four pairs.
For 1,024 environments it took 1.64 to 1.85 times as long without them, for 16 to 256 between
1.02 and 1.24 times as long, and for one between 0.95 and 1.05 times. The device steps 45,200
to 56,700 environments per second in those runs, against 28,100 to 32,700. PPO training with
4,096 environments ran at 30,800 to 37,700 steps per second, against 20,400 to 22,300 without
the changes, which is 1.49 to 1.75 times as fast, in five pairs. The constants alone account
for a factor of 1.08 to 1.18 of that, in six pairs.

None of the four costs is particular to the device, and the CPU gains from the changes as
well: with 4,096 environments it steps 2,670 environments per second, against 1,280 without
them, in one run of each.

The observations of the task with 1, 3, and 16 environments were compared with the CPU as for
the earlier stages and differ by the same amounts.

Under a profiler a step of 4,096 environments takes 75 ms after the stage, against 143 ms
before it. The four physics steps take 34 ms of that, against 63 ms, and the forward pass
that mjlab runs after them 8 ms, against 16 ms, nearly all of it waiting for the GPU. The
model of the actuators takes 12 ms, against 32 ms, and the rest of mjlab's computation about
20 ms, against 33 ms.

A training run of the MicroDuck task then went through 3,000 iterations of 24 steps with 4,096
environments, 295 million environment steps, in 2 h 51 min, and no environment was reset for a
NaN. The policy and its updates were on PyTorch's `"mps"` device in that run, which the patch
to mjlab 1.3.0 takes from an environment variable, and the tensors of the environment on the
CPU. The policy of the last checkpoint was then rolled out without its exploration noise, for
20 s and with eight fixed commands, by 128 robots for each command with the simulation on the
device and by 64 with the simulation on the CPU. The mean velocities of the two agree within
the spread between the robots: 0.241 against 0.237 m/s for a command of 0.4 m/s forward, 0.833
against 0.837 rad/s for a turn of 1 rad/s, and 0.036 against 0.038 m/s for 0.2 m/s to the
side. One of the 1,024 robots fell on the device and none of the 512 on the CPU. The policy
walks at a little more than half of a commanded speed on both, as the checkpoints from
iteration 1,000 on do, so this is what the task trains in that many iterations and not an
effect of the device.

By the clock that run made 28,700 steps per second, where the rate that the trainer prints
had a median of 39,700. The trainer counts the time of collecting the steps and the time of
the updates, and leaves out its own logging, which took 0.87 s of the 3.35 s of an iteration.
The training rates of the stages above are the trainer's, on both sides of each comparison.
rsl_rl averages every value that the environment logs on the device of the policy, one value
of one step at a time. The task logs 34 values in each of the 24 steps, which are on the CPU,
and 816 transfers of a single number to `"mps"`, each followed by a concatenation there, take
that long. The patch has the logger average on the device of the environment. The 272 values
that it then wrote in eight iterations are within 2.4e-7 of their means taken on `"mps"`.
Over 30 iterations that resume the last checkpoint of the run, an iteration took 2.34 to
2.37 s by the clock with the change and 3.45 to 3.68 s without it, in three pairs, which is
41,400 to 41,900 steps per second against 26,700 to 28,500. Collecting the steps took 1.94 to
1.97 s of an iteration with the change and 2.11 to 2.20 s without it.

With 8,192 environments the task steps 70,600 to 73,500 environments per second, 25 to 30%
more than with 4,096, so about 30 ms of the 72 ms that a step of 4,096 environments takes do
not depend on their number. Under the profiler above, 32 ms of a step are mjlab's computation
with PyTorch on the CPU, during which the GPU is idle, as the CPU mostly is during the rest.
Processes that each step a share of the environments pay the fixed part side by side, and one
computes on the CPU while the GPU runs the kernels of another. In a probe, each of several
processes stepped its share of 4,096 environments with the trained policy, and all of them
started every step together. One process stepped 54,700 to 56,800 environments per second,
two 64,300 to 65,100, three 70,700 to 72,900, four 68,500 to 70,900, and six 60,500. With
three processes, one PyTorch thread in each was as fast as four.

The patch to mjlab 1.3.0 therefore adds a vectorized environment whose environments are
stepped by worker processes, which an environment variable turns on. Each worker has a share
of the environments, with a simulation and a seed of its own, and the trainer sees one
environment. Actions, observations, rewards, and the ends of episodes pass through tensors in
shared memory, and commands and logged values through pipes. A worker starts in a new
interpreter, because the forked copy of a process that has used the GPU cannot use it. An
environment logs how many of its environments each condition ended in a step, and means over
those environments, and in a step that ends none it repeats its last log. A worker therefore
also reports how many environments it reset. The counts of the workers that reset some add
up, and their means are weighted with those numbers. The repeated logs are left out: with
them, the sum would count about 30% more ends of episodes than there were.

A script steps such an environment of 50 on three workers and asserts that the workers hold
different environments, that an action comes back in the observation of the row that it was
sent to, that the environments that are set one step short of their time limit, and no
others, end in the next step and are counted in the log, and that the step counter that the
curricula follow counts steps and can be set, as loading a checkpoint sets it. It passes with
one to four workers, and with the simulations on the CPU.

Over 30 iterations that resume the last checkpoint of the run above, an iteration took 1.97
to 2.02 s by the clock with three workers and 2.30 to 2.55 s in one process, in four pairs,
which is 48,800 to 49,900 steps per second against 38,600 to 42,700, or 1.14 to 1.29 times
as many. Stepping the environments took 1.42 to 1.46 s of an iteration against 1.73 to
1.89 s. One pair with two workers took 2.14 s against 2.33 s, and one with four 2.02 s against
2.31 s.

The runs log the same. Of the 30 values that the environment logs, three are zero, and the
means of the others over the last 25 iterations of seven runs of each kind are within 1% of
each other, except the penalty for joint limits, which is 11% smaller with workers. That
value follows the seed, which decides how each robot is randomized: with four other seeds in
one process it is 4 to 24% smaller than with the seed of the pairs. The mean reward and the
mean length of an episode are within 0.1%, and the policies that the runs export carry the
same metadata. From scratch, an iteration took 2.01 s with three workers and 2.31 s in one
process, over 150 iterations. With two seeds, the mean reward over iterations 100 to 150 was
78.9 and 81.1 with workers and 80.8 and 80.5 in one process. Between iterations 50 and 100,
where it rises fastest, it was 37.2 and 41.1 against 39.9 and 44.0: the two kinds of run are
7% apart there, and the two seeds 10%.

In such a run the step of a worker took 54.5 to 54.7 ms in the mean, and the trainer waited
57.5 ms for a step: each step ends with the slowest of the three workers, 56.9 ms in the
mean, and the pipes and copies add 0.6 ms. Workers that do not wait for each other stepped
83,600 environments per second in the probe, but the trainer of rsl_rl collects the steps of
all environments together; the workers that choose their actions, below, are what came of
that. The trainer and its three workers take 12.2 GB of memory, where
one process takes 8.1 GB: 5.2 GB of either are arrays on the device, and every process adds
1.5 to 2.4 GB of its own.

All but 0.1 GB of the 2.6 GB that either graph holds for 4,096 environments is scratch
memory of MuJoCo Warp's convex collisions. Its collision step makes arrays for the polytopes
and the contact polygons of the pairs of geoms that the kernels for convex shapes take, 18 kB
for a pair, and a simulation has room for as many of those pairs as for contacts, of which
the task allows 35 in an environment. With the trained policy the kernels took 0.70 pairs in
an environment at most over 800 physics steps, and 0.53 with random actions. The broadphase
found 2.72 pairs in an environment at most. Most of them are the feet on the plane of the
terrain, 0.96 pairs in an environment for each foot, which another kernel handles without
scratch memory, and 0.42 are meshes of the robot against each other.

mjlab's main branch has an option for the number of pairs, `nccdmax`, which the patch adds
to mjlab 1.3.0. With room for 8 pairs in an environment the graph of a step holds 0.65 GB
and that of the forward computation 0.63 GB, and a training run takes 4.1 GB of memory in
one process and 8.5 GB with three workers, where it took 8.1 GB and 12.2 GB. The time of a
step does not follow the option: alternating runs of 4,096 environments took 68.4 to 68.6 ms
for a step with it and 68.5 to 69.3 ms without it, and over 30 iterations that resume the
last checkpoint with three workers an iteration took 2.03 to 2.09 s by the clock with it and
2.03 to 2.13 s without it, in three pairs that are 2% apart at most, in either direction.
With the simulation on the CPU, 100 steps of 128 environments return the same observations
bit for bit with the option and without it.

A simulation that has no room for a pair leaves its contact out. With room for no pair at
all, MuJoCo Warp printed its message 5,661 times in 60 steps of 64 environments on the CPU
and nothing on the device, where the patch to mjlab warned. The patch also warned with room
for one pair in an environment, of which the kernels took 0.5: the broadphase had found 2.5,
and the patch cannot tell which of them the kernels took. With room for 8 it was silent.

The kernel for pairs of meshes runs five times in a step of the environment, with a thread
for every contact that the simulation has room for, 143,360 here, of which about 1,800 find
a pair of theirs. Alone, a launch took 1.1 to 1.5 ms, and 0.11 ms when no thread had scratch
memory to work in. In a whole step, a simulation without that memory took 66.3 ms against
68.5 and 69.3 ms in two of three rounds, and 69.0 against 68.8 ms in the third. The launch
was no faster with fewer threads, 1.37 ms with room for 20 contacts in an environment, or
with blocks of 32, 128, or 512 threads.

With the option, the task steps 56,900 to 57,600 environments per second with 4,096
environments, 74,000 to 74,400 with 8,192, and 85,800 to 86,800 with 16,384: a step takes
about 33 ms, and 9.6 microseconds more for every environment.

What a change costs in a step of the workers was measured inside single runs, since two runs
differ by more than most changes do. In the probe of the workers above, with three workers
and 4,096 environments, every worker turns the change on for ten steps and off for the next
ten, 400 steps in all. The cost is the mean time of a step in a block with the change minus
that of the two blocks around it, over the 19 such blocks of a run, whose standard error was
0.4 to 1.5 ms. With nothing changed, three runs gave -0.7, 0.5, and 1.1 ms, for steps of 60
to 72 ms.

The graph of a physics step holds 311 launches, 190 of them the constraint solver's, 18 in
each of its 10 iterations. To see what a launch costs there, a graph of 1,000 launches of
four small kernels in turn, a thread for each world, each of which reads what the launch
before it wrote, followed every physics step: 3,996 launches more in a step of the
environment. One process took 0.8, 1.7, and 1.6 ms longer for a step in three runs, 0.2 to
0.4 microseconds for a launch, which is what a run gives with nothing changed. Three workers,
each with those launches, took 16.9 ms longer, 4.2 microseconds for a launch. How the
commands are split into command buffers is not what costs there. A build that could change
the limit of 64 commands in a command buffer while it ran committed 18.6 command buffers in a
step of a worker with a limit of 4,096, where it had committed 42.2, and 119.5 with a limit
of 16, and the step took 0.8 and 0.0 ms longer. With the larger limit the added launches went
into command buffers that the step committed anyway, and cost 19.4 ms. Committing only when
the host waits, 7.3 command buffers in a step, cost 3.5 ms. Merging kernels of the solver
would therefore save three workers 0.2 ms of a step for each launch that an iteration loses,
and one process nothing that can be measured.

The three processes do run on the GPU side by side. Alone, a worker with a third of the
environments spent 25.0 ms of a step of 43.3 ms in the step and forward calls of the
simulation, and next to the two others 36 to 44 ms of 55 to 64 ms. When each such call held
a lock that the workers share, so that they took turns at the GPU, a step took 17.2 and
18.3 ms longer.

The model of the actuators takes 5.9 to 6.4 ms of a worker's step, in 4.8 calls, one for
each physics step and one after a reset, and 12.9 to 13.3 ms in one process. Computing it
twice in each call, with one result, cost 5.2, 6.2, and 7.1 ms with three workers and 9.6 ms
in one process: what a worker computes on the CPU is in the time of a step nearly in full,
although the GPU runs kernels of the other workers meanwhile. A kernel on the device would
take that computation off the CPU. mjlab asks an actuator for its torques and writes them to
the controls itself, so the kernel would either be waited for in each call, and a graph of
one small kernel with a wait before each call cost 2.1 and 3.3 ms of a step, or be queued
ahead of the kernels of the next step, which mjlab has no place for. The model would then
exist twice, in the package that the task takes it from and in the kernel.

Recomputing the constants after a reset takes 3.2 to 3.8 ms of a worker's step, in 0.79
calls of 91 launches that Python issues, and 4.3 to 4.4 ms in one process. As a graph, which
leaves out the one number that the function reads back on the host, the count of the bodies
with gravity compensation, it took 2.1 to 2.2 ms, and a step 0.9 to 1.7 ms less in three
runs.

In a step that the workers start together, each waits for the slowest of them, and all wait
while the trainer chooses the next actions and stores the step. A second probe measured that
in bursts of 24 steps, as an iteration collects them, with 380 ms of computation on the
device of the policy between bursts, as an update takes. Each of three workers sampled the
trained policy on the CPU for its share of 4,096 environments, and the bursts of a run
alternated between workers that started every step together and workers that each took the
24 steps on their own. A step took 68.0 ms in the first kind of burst and 61.0 ms in the
second, 7.1 ms less than the mean of the two bursts around it, with a standard error of
0.3 ms. A worker spent 60.2 and 55.9 ms of it in the step of its environments and 4.7 and
4.3 ms in the policy. The difference was 7.7 ms with no pause between bursts, 7.0 ms with a
pause in which the main process slept, and 8.0 ms when the workers took the mean action.
Starting the workers 16 ms apart did not help, 0.8 ms more with a standard error of 0.8 ms,
nor did a fourth worker, 61.8 ms for a step. With four PyTorch threads for the policy of a
worker the policy took 2.4 ms and the step of the environments as much longer. The network
of the policy takes 3.7 ms for 1,365 environments on one thread, 1.7 ms of it in its ELU
activations.

With `MJLAB_WORKERS_ACT=1` the patch to mjlab 1.3.0 therefore leaves the actions to the
workers. The trainer makes a copy of the actor on the CPU in shared memory, which every
worker reads. A worker takes the steps of an iteration alone: it samples the actions from
the observations of its last step and writes them, their log-probabilities, the parameters
of their distribution, and what the step returns into tensors in shared memory that hold an
iteration, a row for each step. The loop of rsl_rl is not changed. The patch replaces the
function with which the algorithm chooses actions. At the first step of an iteration that
function copies the weights of the actor and the statistics of its observations into the
shared copy and tells the workers to begin. At every step it hands out what the workers
wrote for that step and computes the values of the critic on the device of the policy, and
the step of the environment then waits for that step of every worker and returns it. A
worker answers for a step once it has written the actions of the next, so the trainer reads
no row that is being written, and the trainer writes the shared actor only after every
worker has answered for its last step.

Two things differ from a trainer that chooses the actions. The actor normalizes the
observations of an iteration with the statistics from its start, where the trainer updates
them after every step; the statistics take in the same observations as before. And each
worker draws its random numbers from a generator of its own. The first iteration of a new
actor, whose statistics are empty, is collected as before. The option raises an error
without worker processes, for an algorithm other than PPO, with random network distillation,
and for a recurrent policy, whose hidden state the workers would have to keep. The workers
answer no other command while they take the steps of an iteration, and the environment
raises an error for one. The script that checks the workers also collects iterations as the
trainer does: the stored steps are those of the workers row by row, their log-probabilities
and means are those that the trainer's actor of the start of the iteration gives for the
stored observations, exactly with the policy on the CPU and to 4e-6 with it on `mps`, also
after the weights have changed, and time-outs, the log, and the step counter are as before.

Two runs differ by more than the option gains when the machine does anything else: of four
pairs of runs, the first of each took 3.1 to 5.3 s for an iteration while another program
used the GPU. An iteration was therefore timed inside single runs as well, in which the
workers chose the actions of every other iteration. In two such runs of 84 iterations that
resume the last checkpoint, an iteration of the workers took 1.72 and 1.74 s by the clock and
one of the trainer 1.97 s. An iteration of the workers took 0.249 and 0.223 s less than the
mean of the two around it, with a standard error of 0.007 s: 56,600 to 57,100 steps per
second against 49,900 to 50,000, 1.13 to 1.14 times as many. Collecting the steps took 1.32
to 1.35 s against 1.57 to 1.58 s, 10 ms less for a step where the probe gained 7 ms: the
trainer stores and logs a step while the workers take the next. From scratch, in runs of 150
iterations one after the other, an iteration took 1.73 and 1.70 s with the workers choosing
and 2.06 and 1.98 s with the trainer, 56,700 and 57,800 steps per second against 47,600 and
49,700. With those two seeds, the mean reward over iterations 100 to 150 was 80.5 and 80.0
with the workers choosing and 78.1 and 80.1 with the trainer, and between iterations 50 and
100 it was 40.5 and 39.9 against 35.8 and 40.8. The mean length of an episode over
iterations 100 to 150 was 831 and 822 steps against 816 and 824.

A run of 3,000 iterations with the workers choosing then took 1 h 30 min by the clock and
ended without a NaN, where the first run of that length, above, took 2 h 51 min. Over spans
of 500 iterations the mean rewards of the two runs are within 1% of each other up to
iteration 2,500, and over the last 500 the later run logged 110.4 against 113.7, with 0.68
against 0.73 for following a commanded turn. Rolled out as the first policy was, with 128
robots for each command, the policy of the later run walks at 0.213 m/s for a command of
0.4 m/s forward where the first walks at 0.234 m/s, turns at 0.39 against 0.21 rad/s for a
command of 0.5 rad/s and at 0.82 rad/s for 1 rad/s, as the first does, and moves at 0.053
against 0.034 m/s for 0.2 m/s to the side. One of the 1,024 robots fell for each, and with
the pushes of training 60 against 81. The two runs differ in their random numbers as two
seeds do, so what of these differences is the option's was not separated.

**Wheels.** A wheel of the fork installs as `warp-lang` in the place of the stock package,
so that MuJoCo Warp and mjlab, which depend on that name, use it as they are. Its version
carries a local label, `1.21.0.dev0+metal.1`, which tells the two apart and gives the fork a
kernel cache of its own. Warp's own packaging builds it, 29 MB for
`macosx_11_0_arm64`, and it needs no Xcode where it is installed, because the device compiles
its kernels through the Metal API. An overlay over the stock package, which replaces some of
its modules when Python starts, would leave the stock package in place, but it has to match
one release of it exactly, and the fork follows the main branch of Warp.

Before a wheel is released, a script outside the fork installs it into a new environment and
runs three checks there. The first is this file's tests of the device, as the wheel ships
them. The second steps models of MuJoCo Warp with 20, 27, 35, 36, and 48 degrees of freedom
on the CPU and on Metal. The accelerations of the first step are compared with those of
MuJoCo itself on both devices, because the two run the same code of MuJoCo Warp, and a
mistake in it shows only against a reference outside it: they were within 6e-3 of
accelerations of up to 1,700, where the limit is 1e-4 of the largest. After 60 steps the
positions on the two devices were within 2e-5 and the velocities within 3e-4. A model with 81
degrees of freedom must raise an error. The arrays of the check hold 512 constraints for each
world: with the 64 that MuJoCo Warp chose for the model of 48 degrees of freedom, constraints
were dropped in the order in which threads found them, which differs between the devices,
and the positions were 0.15 apart after 60 steps.

The third check runs the tests of MuJoCo Warp 4.0.1 with Metal as the default device, and
those that fail there once more on the CPU. It does not decide a release. Its first run got
through the first six of 32 modules, 530 tests, and stopped in the seventh. Its count of the
failures on the CPU was wrong then: the script named the tests that have parameters in a way
that the run on the CPU could not load, and counted them as failing there.

The seventh module, `derivative_test`, never returned, and macOS restarted the machine. The
reports that macOS wrote give the order. The process of the test began to wait for the GPU
277 s after it started. The window server blocked in the GPU driver 69 s later, while it
submitted commands of its own. The machine restarted two minutes after that, which is how
long the system waits for the window server. The limit of 1,800 s on the time of a module
played no part.

A kernel that takes long does not do this by itself. While a kernel of 64 threads ran for
3.2 s, and while one of a million threads kept the GPU at 100% for 1.5 s, a second process
launched a small kernel every 50 ms, and none of those launches took more than 20 ms. When
the process of a kernel of a million threads that would have taken 5.8 s was killed after
2 s, the utilization of the GPU fell from 100% to under 10% within 0.7 s.
A process that ends itself once it has waited 30 s for the GPU therefore frees the GPU long
before the window server blocks. The script that runs the tests does that now, writes every
test to a file before it starts, so that the file names what ran if the machine restarts,
and sets the [loop limit](#loop-limit).

With a limit of 10 million iterations, `derivative_test` ran to its end in half a minute,
and five of its 164 tests reported a kernel that had reached the limit: `_subtree_com_world`
twice, `_flex_broadphase_bounds` twice, and `_gravity_force`. The first walks the roots of
the body tree with `rootid += body_subtreenum[rootid]`, which does not end where that array
holds a zero. None of the five tests did it when it ran alone. The kernels had read arrays
that the host had overwritten. A test of this module that ends with an error, as most do on
the device because a kernel is not supported, leaves the kernels that it launched queued and
frees its arrays. The next test makes its arrays from host data, they get the freed buffers,
and `wp.array()` copied the data into them at once: the copy into a new array did not wait
for the GPU as every other access of the host does, see [Memory model](#memory-model). A
test of this file does the same with one array and one queued kernel, which read the values
of the next array until the copy waited. With the wait, no kernel of the module reaches the
limit. Of its 164 tests, 77 pass, 6 fail on the CPU as well, and 81 fail on Metal only: 79
with the error of a kernel that uses vectors of more than 32 components, which the flex
collisions, the fluid forces of a box, the gyroscopic term of the discrete integrator, and
the islands do, and 2 because `wp.capture_while()` cannot be recorded in a graph.

Neither change costs time where no limit is set. Training of the MicroDuck task with 4,096
environments took 2.32 and 2.37 s for an iteration without the wait and 2.27 and 2.40 s with
it, and 2.30 and 2.31 s with the fork as it was against 2.30 and 2.31 s with both changes,
in runs that alternated while other programs used three quarters of the GPU, which is why
all of them are slower than the runs above. A step of the 4,096 environments took 12.6 and
13.4 ms without a loop limit and 13.4 and 14.2 ms with one, medians of runs that differ by
more than that.

Without a limit, `derivative_test` then ran to its end in 20 s with the same failures. All 32
modules ran after it, a few at a time, with the limit and a process that ends itself after
waiting 30 s for the GPU, in 20 minutes in all. No process waited that long and no kernel
reached the limit. Of 2,657 tests, 1,557 passed, 40 of them skipped. There were 1,080
failures on Metal only and 27 on the CPU as well, where a failure is a test, a subtest, or
the setup of a class. For the first six modules that makes 440 passed, 89 failures on Metal
only, and 1 on the CPU as well. 1,068 of the 1,080 are the error of something that the
device does not have:

- 735 a vector or matrix of more than 32 components, see
  [GPU compiler defects](#gpu-compiler-defects): 564 in the collisions, elasticity, and
  contacts of flex bodies, the others in islands and sleeping, free bodies in the implicit
  integrators and in the gyroscopic term of the discrete one, SDF and heightfield collisions,
  tactile sensors, and the derivatives of the fluid forces of boxes.
- 122 `wp.capture_while()` or `wp.capture_if()` inside a graph: the loops of the solver with
  the option `graph_conditional`, those of flex bodies and derivatives, and the branch of the
  collision driver for sleeping worlds.
- 112 a BVH, a mesh, or a texture, 101 of them in rendering.
- 30 the sparse solver with elliptic cones. Its kernel uses `wp.tile_scatter_masked()`, so it
  runs in blocks of one thread, and in those a function that takes a tile does not compile.
  The error gives the message of the compiler rather than that.
- 26 deterministic mode, 24 `wp.tile_argmin()` in ray casts, 8 the sort of
  `wp.utils.segmented_sort_pairs()`, which runs on the host on Metal and so cannot be
  recorded in a graph, 6 the tile operations of models of more than 48 degrees of freedom,
  and 5 others.

The other 12 are results that differ from those of the CPU, all in the convex collisions. Ten
tests of a capsule, a box, or a mesh against a mesh, and of a cylinder against a box, find
one contact where two or four are expected, two meshes that overlap by 0.107 get a distance
of 0, and one distance is 7e-8 off where 5e-8 is allowed.

Those 12 had three causes, see [GPU compiler defects](#gpu-compiler-defects) and
[Vectors, matrices, quaternions, and structs](#vectors-matrices-quaternions-and-structs). The
distance of 0 came from the struct that out-of-line functions returned. The ten tests with one
contact read 0 for the vertex indices of the simplex, with a variable index after a zero fill,
so the search for a second contact started from the wrong face. The distance that was 7e-8 off
is equal to that of the CPU with the precise square root. After the three changes the 32
modules ran again in 16 minutes, with the loop limit and without a process that waited: 1,569
of 2,657 tests passed, 40 of them skipped, with 1,068 failures on Metal only, every one of
them an error from the list above, and the same 27 on the CPU as well. The five models of the
gate pass as before.

Two of the errors in the list were removed next. A function that takes a tile compiles in
blocks of one thread, and the header has `wp.tile_argmin()` and `wp.tile_argmax()`, see
[Tiles](#tiles). The sparse solver with elliptic cones then ran for the first time, and 8 tests
of `solver_test` got results that differ from those of the CPU, because the launch gave the
kernel the 32 lanes of a block that it did not have. With one lane, as described there, they
agree. The ray casts need a mesh after `wp.tile_argmin()`, so their 21 tests fail as before
with another error. The 32 modules ran again: 1,590 of 2,657 tests passed, 40 of them skipped,
with 1,047 failures on Metal only and the same 27 on the CPU as well. None of the 1,047 is a
result that differs: 740 are a vector or matrix of more than 32 components, 133 a BVH, a mesh,
or a texture, 123 `wp.capture_while()` or `wp.capture_if()` inside a graph, 27 deterministic
mode, 11 the tile operations of models of more than 48 degrees of freedom, 8 the sort on the
host, and 5 others. The five models of the gate pass.

## Later stages

- **Tile kernels.** The tile functions that have no version for blocks of several threads, of
  which MuJoCo Warp uses `wp.tile_sort()` and `wp.tile_scatter_masked()` in kernels that take
  little of a step, and tiles in user functions. The tiles that a factorization or a matrix
  product reads across threads stay in threadgroup memory, which slows a launch of many
  blocks down, see [Tiles](#tiles) and the tiles in device memory under
  [Alternatives Considered](#alternatives-considered).
- **Graphs.** Launching a graph encodes every command again. An indirect command buffer
  could keep the encoding, and a native loop could give graphs the conditions of
  `wp.capture_while()`, see [Alternatives Considered](#alternatives-considered). Copies of
  ranges that are not whole words would need a kernel that copies bytes to be recorded.
  Graphs could share their temporary arrays, since their launches never overlap, but an array
  that a capture makes and that outlives the capture must not be among the shared ones, which
  is only known when the capture ends. The capture would then exchange its temporary buffers
  for buffers of the same sizes that another graph holds, in the commands that it has
  recorded. A command keeps the GPU addresses of its buffers among the arguments of its
  kernel, so the native library would have to remember where they are. The two graphs of the
  MicroDuck task would share 2.6 of their 5.2 GB, and 0.6 of 1.3 GB with the scratch memory
  of the convex collisions sized for the task, see [Testing Strategy](#testing-strategy).
- **Steps of a task.** About a tenth of a step of a MicroDuck worker is the model of the
  actuators on the CPU and a twentieth the constants that a reset recomputes, see
  [Testing Strategy](#testing-strategy). Moving the first to the device needs a place in mjlab
  for kernels that write the controls ahead of a step, and recording the second a
  `set_const_fixed()` of MuJoCo Warp that reads nothing back. Workers that choose their
  actions would have to keep the hidden state of a recurrent policy.
- **A BVH on the device.** Ray casts and rendering run on the CPU until then.
- **Output from kernels.** `wp.printf()` compiles to nothing and `print()` is rejected. From
  Metal 3.2 a shader can write messages to a log, which `MTLCompileOptions.enableLogging`
  turns on, and the host receives them through the handler of an `MTLLogState`.
- **Larger models.** Above 48 degrees of freedom MuJoCo Warp factors in blocks, which needs
  `wp.tile_view()` and the in-place triangular solves.
- **Compiler errors per kernel.** Step 2 of [Partial modules](#partial-modules) compiles the
  module once for every round of rejected kernels.
- **GPU compiler defects.** Drop the workarounds and the size limit once the systems that the
  backend supports no longer have the defects.
- **More of the tile library.** The remaining tile operations, and tiles of more dimensions.
- **Allocation.** Sub-allocate small arrays from a heap, since each buffer takes at least a page.
- **Reverse mode.** Needs structured replacements for the `goto` in replay and reverse code.
- **Kernels that do not end.** The [loop limit](#loop-limit) is off unless it is set, and it
  does not count the loops of `metal_builtin.h` and of native snippets.
- **MuJoCo Warp.** The sparse solver with elliptic cones runs with one thread in each block.
  Blocks of several threads need `wp.tile_scatter_masked()` for them and a function that reads
  a shared tile, see [Tiles](#tiles).
- **Build.** The CMake build does not compile `metal.mm` yet and gets the stubs.
