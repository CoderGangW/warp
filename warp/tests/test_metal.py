# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Metal device, which compare kernel results against the CPU device."""

import unittest
from typing import Any

import numpy as np

import warp as wp
from warp.tests.unittest_utils import *

N = 1024


def get_metal_device():
    try:
        return wp.get_device("metal")
    except ValueError:
        return None


def run_on_cpu_and_metal(run):
    """Return the results of ``run(device)`` on the CPU and on the Metal device, in that order."""
    return run("cpu"), run("metal")


@wp.func
def square_plus(x: float, offset: float):
    return x * x + offset


@wp.func
def min_max(a: float, b: float):
    return wp.min(a, b), wp.max(a, b)


@wp.func
def triangle_number(n: int):
    total = int(0)
    for i in range(n):
        total += i + 1
    return total


@wp.kernel
def float_math_kernel(x: wp.array[float], y: wp.array[float], scale: float, out: wp.array[float]):
    i = wp.tid()
    a = x[i]
    b = y[i]
    r = scale * a + b
    r += wp.sin(a) * wp.cos(b) + wp.sqrt(wp.abs(a)) + wp.exp(-wp.abs(b)) + wp.log(wp.abs(a) + 1.0)
    r += wp.atan2(a, b) + wp.tanh(a) + wp.pow(wp.abs(b), 1.5) + wp.floor(a) + wp.clamp(b, -0.5, 0.5)
    out[i] = r


@wp.kernel
def int_math_kernel(a: wp.array[int], b: wp.array[int], out: wp.array[int]):
    i = wp.tid()
    x = a[i]
    y = b[i]
    r = x // y + x % y + (wp.abs(x) << 2) + (x >> 1) + (x & y) + (x | y) + (x ^ y) + ~x
    out[i] = r + wp.min(x, y) + wp.max(x, y) + wp.sign(x) + int(float(x) * 0.5)


# In a module of its own so that each new overload rebuilds only this kernel.
@wp.kernel(module="unique")
def scale_add_kernel(x: wp.array[Any], out: wp.array[Any]):
    i = wp.tid()
    out[i] = x[i] * x.dtype(3) + x.dtype(1)


@wp.kernel
def select_kernel(mask: wp.array[wp.bool], x: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    if x[i] > 1.0:
        out[i] = 1.0
    elif x[i] < -1.0:
        out[i] = -1.0
    else:
        out[i] = wp.where(mask[i], x[i], -x[i])


@wp.kernel
def control_flow_kernel(
    limit: wp.array[int], rows: wp.array2d[float], out_count: wp.array[int], out_sum: wp.array[float]
):
    i = wp.tid()

    count = int(0)
    while True:
        if count >= limit[i]:
            break
        count += 1
    out_count[i] = count

    s = float(0.0)
    for j in range(rows.shape[1]):
        if rows[i, j] < 0.0:
            continue
        s += rows[i, j]
    for k in range(3):
        s += float(k)
    # more iterations than loop unrolling covers
    for k in range(40):
        s += float(k % 3)
    for j in range(limit[i] % 4):
        for k in range(j + 1):
            s += float(j * k)
    out_sum[i] = s


@wp.kernel
def reduce_kernel(a: wp.array2d[float], row_sums: wp.array[float], total: wp.array[float]):
    i, j = wp.tid()
    wp.atomic_add(row_sums, i, a[i, j])
    wp.atomic_add(total, 0, a[i, j])


@wp.kernel
def atomic_kernel(
    x: wp.array[float],
    n: wp.array[int],
    u: wp.array[wp.uint32],
    float_sums: wp.array[float],
    int_sums: wp.array[int],
    uint_sums: wp.array[wp.uint32],
    histogram: wp.array[int],
    float_extrema: wp.array[float],
    int_extrema: wp.array[int],
    uint_extrema: wp.array[wp.uint32],
):
    i = wp.tid()
    wp.atomic_add(float_sums, 0, x[i])
    wp.atomic_sub(float_sums, 1, x[i])
    wp.atomic_add(int_sums, 0, n[i])
    wp.atomic_sub(int_sums, 1, n[i])
    wp.atomic_add(uint_sums, 0, u[i])
    wp.atomic_sub(uint_sums, 1, u[i])
    histogram[n[i] % 8] += 1
    wp.atomic_min(float_extrema, 0, x[i])
    wp.atomic_max(float_extrema, 1, x[i])
    wp.atomic_min(int_extrema, 0, n[i])
    wp.atomic_max(int_extrema, 1, n[i])
    wp.atomic_min(uint_extrema, 0, u[i])
    wp.atomic_max(uint_extrema, 1, u[i])


@wp.kernel
def grid3d_kernel(out: wp.array3d[int], mirrored: wp.array3d[int]):
    i, j, k = wp.tid()
    out[i, j, k] = i * 10000 + j * 100 + k
    mirrored[i, j, -1 - k] = k


@wp.kernel
def grid4d_kernel(out: wp.array4d[int]):
    i, j, k, l = wp.tid()
    out[i, j, k, l] = ((i * 10 + j) * 10 + k) * 10 + l


@wp.kernel
def function_kernel(x: wp.array[float], y: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    if x[i] > 2.0:
        return
    lo, hi = min_max(x[i], y[i])
    out[i] = square_plus(lo, hi) + float(triangle_number(i % 6))


@wp.kernel
def double_in_place_kernel(x: wp.array[float]):
    i = wp.tid()
    x[i] = x[i] * 2.0


# 80 array descriptors take more than 4 KiB, the largest argument block a launch passes inline.
# fmt: off
@wp.kernel
def many_arrays_kernel(
    a00: wp.array[int], a01: wp.array[int], a02: wp.array[int], a03: wp.array[int], a04: wp.array[int],
    a05: wp.array[int], a06: wp.array[int], a07: wp.array[int], a08: wp.array[int], a09: wp.array[int],
    a10: wp.array[int], a11: wp.array[int], a12: wp.array[int], a13: wp.array[int], a14: wp.array[int],
    a15: wp.array[int], a16: wp.array[int], a17: wp.array[int], a18: wp.array[int], a19: wp.array[int],
    a20: wp.array[int], a21: wp.array[int], a22: wp.array[int], a23: wp.array[int], a24: wp.array[int],
    a25: wp.array[int], a26: wp.array[int], a27: wp.array[int], a28: wp.array[int], a29: wp.array[int],
    a30: wp.array[int], a31: wp.array[int], a32: wp.array[int], a33: wp.array[int], a34: wp.array[int],
    a35: wp.array[int], a36: wp.array[int], a37: wp.array[int], a38: wp.array[int], a39: wp.array[int],
    a40: wp.array[int], a41: wp.array[int], a42: wp.array[int], a43: wp.array[int], a44: wp.array[int],
    a45: wp.array[int], a46: wp.array[int], a47: wp.array[int], a48: wp.array[int], a49: wp.array[int],
    a50: wp.array[int], a51: wp.array[int], a52: wp.array[int], a53: wp.array[int], a54: wp.array[int],
    a55: wp.array[int], a56: wp.array[int], a57: wp.array[int], a58: wp.array[int], a59: wp.array[int],
    a60: wp.array[int], a61: wp.array[int], a62: wp.array[int], a63: wp.array[int], a64: wp.array[int],
    a65: wp.array[int], a66: wp.array[int], a67: wp.array[int], a68: wp.array[int], a69: wp.array[int],
    a70: wp.array[int], a71: wp.array[int], a72: wp.array[int], a73: wp.array[int], a74: wp.array[int],
    a75: wp.array[int], a76: wp.array[int], a77: wp.array[int], a78: wp.array[int], a79: wp.array[int],
    out: wp.array[int],
):
    i = wp.tid()
    s = a00[i] + a01[i] + a02[i] + a03[i] + a04[i] + a05[i] + a06[i] + a07[i] + a08[i] + a09[i]
    s += a10[i] + a11[i] + a12[i] + a13[i] + a14[i] + a15[i] + a16[i] + a17[i] + a18[i] + a19[i]
    s += a20[i] + a21[i] + a22[i] + a23[i] + a24[i] + a25[i] + a26[i] + a27[i] + a28[i] + a29[i]
    s += a30[i] + a31[i] + a32[i] + a33[i] + a34[i] + a35[i] + a36[i] + a37[i] + a38[i] + a39[i]
    s += a40[i] + a41[i] + a42[i] + a43[i] + a44[i] + a45[i] + a46[i] + a47[i] + a48[i] + a49[i]
    s += a50[i] + a51[i] + a52[i] + a53[i] + a54[i] + a55[i] + a56[i] + a57[i] + a58[i] + a59[i]
    s += a60[i] + a61[i] + a62[i] + a63[i] + a64[i] + a65[i] + a66[i] + a67[i] + a68[i] + a69[i]
    s += a70[i] + a71[i] + a72[i] + a73[i] + a74[i] + a75[i] + a76[i] + a77[i] + a78[i] + a79[i]
    out[i] = s
# fmt: on


# Kernels that Metal cannot run are kept in modules of their own, because a kernel that fails
# to build fails its whole module.
@wp.kernel(module="unique")
def float64_kernel(x: wp.array[wp.float64]):
    i = wp.tid()
    x[i] = x[i] * wp.float64(2.0)


@wp.kernel(module="unique")
def vec3_kernel(x: wp.array[wp.vec3]):
    i = wp.tid()
    x[i] = x[i] * 2.0


@wp.kernel(module="unique")
def int64_atomic_kernel(x: wp.array[wp.int64], total: wp.array[wp.int64]):
    i = wp.tid()
    wp.atomic_add(total, 0, x[i])


@unittest.skipIf(get_metal_device() is None, "Requires a Metal device")
class TestMetal(unittest.TestCase):
    def test_device(self):
        device = wp.get_device("metal")
        self.assertTrue(device.is_metal)
        self.assertFalse(device.is_cpu)
        self.assertFalse(device.is_cuda)
        # The device is opt-in while it supports only part of Warp.
        self.assertNotIn(device, wp.get_devices())
        wp.synchronize_device(device)

    def test_array_transfers(self):
        """Arrays are created, filled, and copied between the CPU and Metal devices."""
        data = np.arange(60, dtype=np.float32).reshape(6, 10)

        a = wp.array(data, dtype=float, device="metal")
        self.assertEqual(a.device, wp.get_device("metal"))
        np.testing.assert_array_equal(a.numpy(), data)

        zeros = wp.zeros(data.shape, dtype=float, device="metal")
        np.testing.assert_array_equal(zeros.numpy(), np.zeros_like(data))
        zeros.fill_(3.0)
        np.testing.assert_array_equal(zeros.numpy(), np.full_like(data, 3.0))

        cpu = wp.array(data, dtype=float, device="cpu")
        metal = wp.empty_like(cpu, device="metal")
        wp.copy(metal, cpu)
        back = wp.clone(metal, device="cpu")
        np.testing.assert_array_equal(back.numpy(), data)

        # Strided views copy between the devices too.
        wp.copy(metal[:, ::2], cpu[:, 1::2])
        expected = data.copy()
        expected[:, ::2] = data[:, 1::2]
        np.testing.assert_array_equal(metal.numpy(), expected)

    def test_array_utilities(self):
        """Array utilities run their host implementations on the memory shared with the CPU."""
        rng = np.random.default_rng(42)
        values = rng.integers(-8, 9, 256).astype(np.float32)
        keys = rng.integers(0, 1000, 256).astype(np.int32)
        runs = np.repeat(np.arange(16, dtype=np.int32), 4)

        def run(device):
            a = wp.array(values, dtype=float, device=device)
            scanned = wp.zeros(256, dtype=float, device=device)
            wp.utils.array_scan(a, scanned)

            # The radix sort needs room for twice the number of elements.
            sorted_keys = wp.array(np.concatenate((keys, keys)), dtype=int, device=device)
            sorted_values = wp.array(np.arange(512, dtype=np.int32), dtype=int, device=device)
            wp.utils.radix_sort_pairs(sorted_keys, sorted_values, 256)

            segment_keys = wp.array(np.concatenate((keys, keys)), dtype=int, device=device)
            segment_values = wp.array(np.arange(512, dtype=np.int32), dtype=int, device=device)
            segment_starts = wp.array(np.array([0, 128], dtype=np.int32), dtype=int, device=device)
            wp.utils.segmented_sort_pairs(segment_keys, segment_values, 256, segment_starts)

            run_values = wp.zeros(64, dtype=int, device=device)
            run_lengths = wp.zeros(64, dtype=int, device=device)
            run_count = wp.utils.runlength_encode(wp.array(runs, dtype=int, device=device), run_values, run_lengths)

            return (
                np.float32(wp.utils.array_sum(a)),
                np.float32(wp.utils.array_inner(a, a)),
                scanned.numpy(),
                sorted_keys.numpy()[:256],
                sorted_values.numpy()[:256],
                segment_keys.numpy()[:256],
                run_values.numpy()[:run_count],
                run_lengths.numpy()[:run_count],
            )

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)
        self.assertEqual(metal[0], values.sum())
        np.testing.assert_array_equal(metal[3], np.sort(keys))

    def test_float_math(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal(N).astype(np.float32)
        y = rng.standard_normal(N).astype(np.float32)

        def run(device):
            out = wp.zeros(N, dtype=float, device=device)
            inputs = [wp.array(x, dtype=float, device=device), wp.array(y, dtype=float, device=device), 2.5]
            wp.launch(float_math_kernel, dim=N, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_allclose(metal, cpu, rtol=1e-5, atol=1e-5)

    def test_int_math(self):
        rng = np.random.default_rng(42)
        a = rng.integers(-1000, 1000, N).astype(np.int32)
        b = rng.integers(1, 50, N).astype(np.int32) * rng.choice(np.array([-1, 1], dtype=np.int32), N)

        def run(device):
            out = wp.zeros(N, dtype=int, device=device)
            inputs = [wp.array(a, dtype=int, device=device), wp.array(b, dtype=int, device=device)]
            wp.launch(int_math_kernel, dim=N, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal, cpu)

    def test_scalar_types(self):
        """Arithmetic wraps and rounds the same way for every supported scalar type."""
        rng = np.random.default_rng(42)
        values = rng.integers(0, 120, N)

        dtypes = (wp.int8, wp.uint8, wp.int16, wp.uint16, wp.int32, wp.uint32, wp.int64, wp.uint64, wp.float32)
        for dtype in dtypes:
            with self.subTest(dtype=dtype.__name__):

                def run(device, dtype=dtype):
                    x = wp.array(values, dtype=dtype, device=device)
                    out = wp.zeros(N, dtype=dtype, device=device)
                    wp.launch(scale_add_kernel, dim=N, inputs=[x], outputs=[out], device=device)
                    return out.numpy()

                cpu, metal = run_on_cpu_and_metal(run)
                np.testing.assert_array_equal(metal, cpu)

    def test_branches(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal(N).astype(np.float32)
        mask = rng.integers(0, 2, N).astype(np.bool_)

        def run(device):
            out = wp.zeros(N, dtype=float, device=device)
            inputs = [wp.array(mask, dtype=wp.bool, device=device), wp.array(x, dtype=float, device=device)]
            wp.launch(select_kernel, dim=N, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal, cpu)

    def test_loops(self):
        """Dynamic loops, which reach Metal as structured loops, match the CPU."""
        rng = np.random.default_rng(42)
        limit = rng.integers(0, 40, N).astype(np.int32)
        rows = rng.integers(-4, 5, (N, 7)).astype(np.float32)

        def run(device):
            out_count = wp.zeros(N, dtype=int, device=device)
            out_sum = wp.zeros(N, dtype=float, device=device)
            inputs = [wp.array(limit, dtype=int, device=device), wp.array(rows, dtype=float, device=device)]
            wp.launch(control_flow_kernel, dim=N, inputs=inputs, outputs=[out_count, out_sum], device=device)
            return out_count.numpy(), out_sum.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal[0], cpu[0])
        np.testing.assert_array_equal(metal[1], cpu[1])
        np.testing.assert_array_equal(metal[0], limit)

    def test_reduction(self):
        """Sums reduced through atomics are exact for integer-valued floats, whatever the order."""
        rng = np.random.default_rng(42)
        a = rng.integers(-8, 9, (64, 33)).astype(np.float32)

        def run(device):
            row_sums = wp.zeros(a.shape[0], dtype=float, device=device)
            total = wp.zeros(1, dtype=float, device=device)
            inputs = [wp.array(a, dtype=float, device=device)]
            wp.launch(reduce_kernel, dim=a.shape, inputs=inputs, outputs=[row_sums, total], device=device)
            return row_sums.numpy(), total.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal[0], cpu[0])
        np.testing.assert_array_equal(metal[1], cpu[1])
        np.testing.assert_array_equal(metal[0], a.sum(axis=1))

    def test_atomics(self):
        rng = np.random.default_rng(42)
        x = rng.integers(-8, 9, N).astype(np.float32)
        n = rng.integers(0, 100, N).astype(np.int32)
        u = rng.integers(0, 100, N).astype(np.uint32)

        def run(device):
            outputs = [
                wp.zeros(2, dtype=float, device=device),
                wp.zeros(2, dtype=int, device=device),
                wp.array(np.array([0, 2**31], dtype=np.uint32), dtype=wp.uint32, device=device),
                wp.zeros(8, dtype=int, device=device),
                wp.array(np.array([1.0e9, -1.0e9], dtype=np.float32), dtype=float, device=device),
                wp.array(np.array([2**30, -(2**30)], dtype=np.int32), dtype=int, device=device),
                wp.array(np.array([2**31, 0], dtype=np.uint32), dtype=wp.uint32, device=device),
            ]
            inputs = [
                wp.array(x, dtype=float, device=device),
                wp.array(n, dtype=int, device=device),
                wp.array(u, dtype=wp.uint32, device=device),
            ]
            wp.launch(atomic_kernel, dim=N, inputs=inputs, outputs=outputs, device=device)
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)
        np.testing.assert_array_equal(metal[0], [x.sum(), -x.sum()])
        np.testing.assert_array_equal(metal[3], np.bincount(n % 8, minlength=8))

    def test_multidimensional(self):
        shape3d = (5, 7, 9)
        shape4d = (3, 4, 5, 6)

        def run(device):
            out = wp.zeros(shape3d, dtype=int, device=device)
            mirrored = wp.zeros(shape3d, dtype=int, device=device)
            wp.launch(grid3d_kernel, dim=shape3d, outputs=[out, mirrored], device=device)
            out4d = wp.zeros(shape4d, dtype=int, device=device)
            wp.launch(grid4d_kernel, dim=shape4d, outputs=[out4d], device=device)
            return out.numpy(), mirrored.numpy(), out4d.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)
        i, j, k = np.indices(shape3d)
        np.testing.assert_array_equal(metal[0], i * 10000 + j * 100 + k)
        np.testing.assert_array_equal(metal[1], shape3d[2] - 1 - k)

    def test_functions(self):
        rng = np.random.default_rng(42)
        x = rng.standard_normal(N).astype(np.float32)
        y = rng.standard_normal(N).astype(np.float32)

        def run(device):
            out = wp.zeros(N, dtype=float, device=device)
            inputs = [wp.array(x, dtype=float, device=device), wp.array(y, dtype=float, device=device)]
            wp.launch(function_kernel, dim=N, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_allclose(metal, cpu, rtol=1e-6)

    def test_array_views(self):
        """Kernels write through views that start inside an allocation or step through it."""
        data = np.arange(40, dtype=np.float32)

        def run(device):
            base = wp.array(data, dtype=float, device=device)
            wp.launch(double_in_place_kernel, dim=10, inputs=[base[10:20]], device=device)
            wp.launch(double_in_place_kernel, dim=5, inputs=[base[30:40:2]], device=device)
            return base.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal, cpu)
        expected = data.copy()
        expected[10:20] *= 2.0
        expected[30:40:2] *= 2.0
        np.testing.assert_array_equal(metal, expected)

    def test_many_arrays(self):
        """An argument block too large to pass inline reaches the kernel intact."""
        values = np.arange(80 * 16, dtype=np.int32).reshape(80, 16)

        def run(device):
            out = wp.zeros(16, dtype=int, device=device)
            inputs = [wp.array(row, dtype=int, device=device) for row in values]
            wp.launch(many_arrays_kernel, dim=16, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal, cpu)
        np.testing.assert_array_equal(metal, values.sum(axis=0))

    def test_unsupported_float64(self):
        x = wp.zeros(4, dtype=wp.float64, device="metal")
        with self.assertRaisesRegex(Exception, "float64 .*no double-precision type"):
            wp.launch(float64_kernel, dim=4, inputs=[x], device="metal")

    def test_unsupported_vector_type(self):
        x = wp.zeros(4, dtype=wp.vec3, device="metal")
        with self.assertRaisesRegex(Exception, "vec_t .*vector types are not implemented"):
            wp.launch(vec3_kernel, dim=4, inputs=[x], device="metal")

    def test_unsupported_atomic_type(self):
        """Metal has no 64-bit atomics, which the Metal compiler reports through a static assertion."""
        x = wp.zeros(4, dtype=wp.int64, device="metal")
        total = wp.zeros(1, dtype=wp.int64, device="metal")
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, "supports only int32, uint32, and float32 arrays"):
                wp.launch(int64_atomic_kernel, dim=4, inputs=[x], outputs=[total], device="metal")

    def test_unsupported_backward(self):
        x = wp.zeros(4, dtype=float, device="metal", requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "backward .* not supported"):
            wp.launch(double_in_place_kernel, dim=4, inputs=[x], adj_inputs=[x.grad], adjoint=True, device="metal")

    def test_unsupported_graph_capture(self):
        with self.assertRaisesRegex(RuntimeError, "Graph capture is not supported"):
            wp.capture_begin(device="metal")

    def test_unsupported_launch_size(self):
        """A grid with more threads than Metal can index is rejected before it runs."""
        a = wp.zeros((2, 2), dtype=float, device="metal")
        sums = wp.zeros(2, dtype=float, device="metal")
        with self.assertRaisesRegex(RuntimeError, "exceeds the limit of 2\\*\\*32 - 1 threads"):
            wp.launch(reduce_kernel, dim=(70000, 70000), inputs=[a], outputs=[sums, sums], device="metal")

    def test_unsupported_native_objects(self):
        points = wp.zeros(8, dtype=wp.vec3, device="metal")
        with self.assertRaisesRegex(RuntimeError, "wp.Bvh is not supported on device 'metal'"):
            wp.Bvh(points, points)
        with self.assertRaisesRegex(RuntimeError, "wp.HashGrid is not supported on device 'metal'"):
            wp.HashGrid(4, 4, 4, device="metal")

    def test_cpu_array_rejected(self):
        """A kernel on the Metal device cannot use memory that the device did not allocate."""
        x = wp.zeros(4, dtype=float, device="cpu")
        with suppress_native_error_output():
            with self.assertRaisesRegex(RuntimeError, "not memory allocated on the Metal device"):
                wp.launch(double_in_place_kernel, dim=4, inputs=[x], device="metal")


if __name__ == "__main__":
    unittest.main(verbosity=2)
