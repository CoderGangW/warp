# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Metal device, which compare kernel results against the CPU device."""

import gc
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


# Metal ignores the hint to keep this function out of line.
@wp.func(inline=False)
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


@wp.struct
class Sphere:
    center: wp.vec3
    radius: float
    offsets: wp.array[float]


@wp.func
def sphere_distance(sphere: Sphere, point: wp.vec3):
    return wp.length(point - sphere.center) - sphere.radius


@wp.kernel
def vector_math_kernel(
    a: wp.array[wp.vec3],
    b: wp.array[wp.vec3],
    scale: float,
    offset: wp.vec3,
    out: wp.array[wp.vec3],
    scalars: wp.array[float],
):
    i = wp.tid()
    u = a[i]
    v = b[i]
    w = wp.cross(u, v) * scale + wp.normalize(u) - v / 2.0 + offset
    w = wp.cw_mul(w, wp.vec3(1.0, 2.0, 3.0)) + wp.max(u, v) - wp.min(u, v) + wp.abs(-u)
    w[0] = w[0] + u[2]
    w[1] += wp.length_sq(v)
    out[i] = w
    head = u[0:2]
    scalars[i] = wp.dot(u, v) + wp.length(u) + wp.length(head) + u[-1]


@wp.kernel
def matrix_math_kernel(
    m: wp.array[wp.mat33],
    v: wp.array[wp.vec3],
    out_m: wp.array[wp.mat33],
    out_v: wp.array[wp.vec3],
    out_s: wp.array[float],
):
    i = wp.tid()
    a = m[i]
    x = v[i]
    b = wp.transpose(a) @ a + wp.outer(x, x) + wp.diag(x) + wp.skew(x) + wp.identity(n=3, dtype=float) * 2.0
    b[0, 1] = b[1, 0] - a[2, 2]
    b[2] = b[2] + x
    out_m[i] = b - a / 2.0
    out_v[i] = a @ x + x @ a + b[1] + a[:, 1] + wp.get_diag(a)
    out_s[i] = wp.determinant(a) + wp.trace(a) + a[1, 2]


@wp.kernel
def quaternion_kernel(
    q: wp.array[wp.quat],
    v: wp.array[wp.vec3],
    out_v: wp.array[wp.vec3],
    out_q: wp.array[wp.quat],
    out_m: wp.array[wp.mat33],
):
    i = wp.tid()
    r = wp.normalize(q[i])
    x = v[i]
    out_v[i] = wp.quat_rotate(r, x) + wp.quat_rotate_inv(r, x)
    out_q[i] = r * wp.quat_inverse(q[i]) + wp.quat_from_axis_angle(wp.normalize(x), 0.5) * 2.0
    out_m[i] = wp.quat_to_matrix(r)


@wp.kernel
def eig3_kernel(m: wp.array[wp.mat33], vectors: wp.array[wp.mat33], values: wp.array[wp.vec3]):
    i = wp.tid()
    q, d = wp.eig3(m[i])
    vectors[i] = q
    values[i] = d


@wp.kernel
def spatial_kernel(s: wp.array[wp.spatial_vector], out: wp.array[wp.spatial_vector], top: wp.array[wp.vec3]):
    i = wp.tid()
    t = wp.spatial_top(s[i])
    b = wp.spatial_bottom(s[i])
    out[i] = wp.spatial_vector(b, t) * 2.0 + s[i]
    top[i] = t


@wp.kernel
def element_access_kernel(
    rows: wp.array2d[float],
    points: wp.array2d[wp.vec3],
    pairs: wp.array[wp.vec2i],
    totals: wp.array[wp.vec3],
    bits: wp.array[int],
    row_sums: wp.array[float],
):
    i, j = wp.tid()
    points[i, j][1] = float(i * 10 + j)
    wp.atomic_add(totals, i, points[i, j])
    wp.atomic_or(bits, i, 1 << j)
    if j == 0:
        pairs[i] = wp.vec2i(i, -i)
        row = rows[i]
        s = float(0.0)
        for k in range(row.shape[0]):
            s += row[k]
        row_sums[i] = s


@wp.kernel
def struct_kernel(sphere: Sphere, points: wp.array[wp.vec3], out: wp.array[float]):
    i = wp.tid()
    scaled = Sphere()
    scaled.center = sphere.center * 2.0
    scaled.radius = sphere.radius + sphere.offsets[i % sphere.offsets.shape[0]]
    out[i] = sphere_distance(sphere, points[i]) + sphere_distance(scaled, points[i])


mat43 = wp.types.matrix(shape=(4, 3), dtype=float)


@wp.struct
class Simplex:
    count: int
    points: mat43
    first: mat43
    second: mat43
    index: wp.vec4i
    unused: wp.vec4i


@wp.func
def simplex_of(vert: wp.array[wp.vec3], vert_index: wp.array[int], start: int, count: int) -> Simplex:
    first = mat43()
    second = mat43()
    index = wp.vec4i()
    for k in range(count):
        first[k] = vert[start + 2 * k]
        second[k] = vert[start + 2 * k + 1]
        index[k] = vert_index[start + 2 * k]
    simplex = Simplex()
    simplex.count = count
    simplex.first = first
    simplex.second = second
    simplex.points = first - second
    simplex.index = index
    return simplex


@wp.func
def simplex_corner(simplex: Simplex, corner: int):
    return simplex.points[corner], simplex.index[corner] + simplex.unused[corner]


@wp.kernel
def simplex_kernel(
    vert: wp.array[wp.vec3],
    vert_index: wp.array[int],
    count: int,
    points: wp.array2d[wp.vec3],
    index: wp.array2d[int],
):
    i = wp.tid()
    simplex = simplex_of(vert, vert_index, i, count)
    last = wp.where(simplex.count > 1, simplex.count - 1, 0)
    first_point, first_index = simplex_corner(simplex, 0)
    last_point, last_index = simplex_corner(simplex, last)
    points[i, 0] = first_point
    points[i, 1] = last_point
    index[i, 0] = first_index
    index[i, 1] = last_index


@wp.kernel
def sqrt_kernel(x: wp.array[float], v: wp.array[wp.vec3], roots: wp.array[float], lengths: wp.array[float]):
    i = wp.tid()
    roots[i] = wp.sqrt(x[i])
    lengths[i] = wp.length(v[i])


@wp.kernel
def printf_kernel(out: wp.array[int]):
    i = wp.tid()
    if i < 0:
        wp.printf("unexpected index %d\n", i)
    out[i] = i


TILE = 8
TILE_AREA = TILE * TILE


@wp.func
def scaled_difference(a: float, b: float):
    return 2.0 * a - b


def create_tile_solve_kernel(size: int):
    @wp.kernel(module="unique")
    def tile_solve_kernel(
        a: wp.array3d[float],
        b: wp.array2d[float],
        x_upper: wp.array2d[float],
        x_lower: wp.array2d[float],
        factor_upper: wp.array3d[float],
        factor_lower: wp.array3d[float],
        factor_copy: wp.array3d[float],
    ):
        i = wp.tid()
        rhs = wp.tile_load(b[i], shape=size)

        upper = wp.tile_load(a[i], shape=(size, size), storage="shared")
        wp.tile_cholesky_inplace(upper, fill_mode="upper")
        wp.tile_store(x_upper[i], wp.tile_cholesky_solve(upper, rhs, fill_mode="upper"))
        wp.tile_store(factor_upper[i], upper)

        lower = wp.tile_load(a[i], shape=(size, size), storage="shared")
        wp.tile_cholesky_inplace(lower)
        wp.tile_store(x_lower[i], wp.tile_cholesky_solve(lower, rhs))
        wp.tile_store(factor_lower[i], lower)

        # the factor in a tile of its own
        wp.tile_store(factor_copy[i], wp.tile_cholesky(wp.tile_load(a[i], shape=(size, size), storage="shared")))

    return tile_solve_kernel


@wp.kernel
def tile_map_kernel(
    x: wp.array2d[float],
    y: wp.array2d[float],
    out: wp.array2d[float],
    sums: wp.array[float],
    padded: wp.array2d[float],
    blocks: wp.array[int],
):
    i = wp.tid()
    a = wp.tile_load(x[i], shape=TILE)
    b = wp.tile_load(y[i], shape=TILE)
    c = wp.tile_map(scaled_difference, a, b)
    wp.tile_store(out[i], wp.tile_map(wp.mul, c, 0.5))
    sums[i] = wp.tile_reduce(wp.add, c)[0]
    blocks[i] = wp.block_dim()

    # A tile that extends past the end of the array loads zeros there and stores only what fits.
    tail = wp.tile_load(x[i], shape=TILE, offset=TILE // 2)
    wp.tile_store(padded[i], wp.tile_map(wp.add, tail, 1.0), offset=TILE // 2)


@wp.kernel
def tile_matmul_kernel(a: wp.array3d[float], b: wp.array3d[float], out: wp.array3d[float]):
    i = wp.tid()
    ta = wp.tile_load(a[i], shape=(TILE, 4), storage="shared")
    tb = wp.tile_load(b[i], shape=(TILE, 4), storage="shared")
    product = wp.tile_zeros(shape=(TILE, TILE), dtype=float, storage="shared")
    product += wp.tile_matmul(ta, wp.tile_transpose(tb))
    wp.tile_store(out[i], product)


@wp.kernel
def tile_matmul_loop_kernel(a: wp.array3d[float], count: int, out: wp.array3d[float]):
    # one block multiplies the tiles in turn, so each product goes into the tile that held the one before
    for k in range(count):
        ta = wp.tile_load(a[k], shape=(TILE, 4), storage="shared")
        product = wp.tile_matmul(ta, wp.tile_transpose(ta))
        wp.tile_store(out[k], product)


@wp.kernel
def tile_sort_kernel(
    keys: wp.array2d[float],
    values: wp.array2d[int],
    sorted_keys: wp.array2d[float],
    sorted_values: wp.array2d[int],
    blocks: wp.array[int],
):
    i = wp.tid()
    key_tile = wp.tile_load(keys[i], shape=TILE)
    value_tile = wp.tile_load(values[i], shape=TILE)
    wp.tile_sort(key_tile, value_tile)
    wp.tile_store(sorted_keys[i], key_tile)
    wp.tile_store(sorted_values[i], value_tile)
    blocks[i] = wp.block_dim()


def create_tile_gather_kernel(size: int):
    rows = size // TILE

    @wp.kernel(module="unique")
    def tile_gather_kernel(
        values: wp.array2d[float], indices: wp.array[int], out: wp.array3d[float], blocks: wp.array[int]
    ):
        i = wp.tid()
        index_tile = wp.tile_load(indices, shape=(size,), storage="shared")
        picked = wp.tile_load_indexed(values[i], index_tile, shape=(size,), storage="shared")
        wp.tile_store(out[i], wp.tile_reshape(picked, (rows, TILE)))
        blocks[i] = wp.block_dim()

    return tile_gather_kernel


@wp.kernel
def tile_lane_kernel(x: wp.array2d[float], sums: wp.array[float], lanes: wp.array2d[int]):
    i, lane = wp.tid()
    total = wp.tile_reduce(wp.add, wp.tile_load(x[i], shape=wp.static(3 * TILE)))
    # every thread of the block holds the sum, and one of them stores it
    if lane == 0:
        sums[i] = total[0]
    lanes[i, lane] = wp.block_dim()


@wp.kernel
def tile_block_sum_kernel(x: wp.array[float], out: wp.array[float]):
    i = wp.tid()
    # a tile of the values that the threads of the block hold
    out[i] = wp.tile_reduce(wp.add, wp.tile(2.0 * x[i]))[0]


@wp.func
def tile_total(x: wp.array[float]):
    return wp.tile_reduce(wp.add, wp.tile_load(x, shape=TILE))[0]


@wp.kernel
def tile_function_kernel(x: wp.array2d[float], sums: wp.array[float], blocks: wp.array[int]):
    i = wp.tid()
    sums[i] = tile_total(x[i])
    blocks[i] = wp.block_dim()


@wp.func
def tile_weighted(terms: Any, scale: float):
    return (terms[0] + 2.0 * terms[1] + 3.0 * terms[3]) * scale


@wp.kernel
def tile_argument_kernel(x: wp.array2d[float], out: wp.array[float], extremes: wp.array2d[int], blocks: wp.array[int]):
    i = wp.tid()
    register = wp.tile_load(x[i], shape=TILE)
    shared = wp.tile_zeros(shape=(TILE,), dtype=float, storage="shared")
    for k in range(TILE):
        wp.tile_scatter_masked(shared, k, 2.0 * x[i, k], True)
    out[i] = tile_weighted(register, 1.0) + tile_weighted(shared, 10.0)
    extremes[i, 0] = wp.tile_argmin(register)[0]
    extremes[i, 1] = wp.tile_argmax(register)[0]
    blocks[i] = wp.block_dim()


@wp.kernel
def tile_lanes_kernel(x: wp.array2d[float], out: wp.array[float]):
    i, lane = wp.tid()
    terms = wp.tile_zeros(shape=(TILE,), dtype=float, storage="shared")
    for k in range(TILE):
        wp.tile_scatter_masked(terms, k, x[i, k], lane == 0)
    # the lanes of a block divide the entries among them
    for k in range(lane, TILE, wp.block_dim()):
        wp.atomic_add(out, i, tile_weighted(terms, float(k)) + 1.0)


LARGE_TILE = 96


@wp.kernel
def tile_large_kernel(a: wp.array3d[float], out: wp.array3d[float], blocks: wp.array[int]):
    i = wp.tid()
    tile = wp.tile_load(a[i], shape=(LARGE_TILE, LARGE_TILE), storage="shared")
    # A thread stores elements of the transpose that other threads loaded, so the block has to share the tile.
    wp.tile_store(out[i], wp.tile_transpose(tile))
    blocks[i] = wp.block_dim()


@wp.kernel
def tile_assemble_kernel(
    a: wp.array3d[float],
    d: wp.array2d[float],
    block: wp.array3d[float],
    factor_lower: wp.array3d[float],
    factor_upper: wp.array3d[float],
    patched: wp.array3d[float],
    padded: wp.array2d[float],
):
    i = wp.tid()
    matrix = wp.tile_load(a[i], shape=(TILE, TILE), storage="shared")
    diagonal = wp.tile_load(d[i], shape=TILE)
    shifted = wp.tile_diag_add(matrix, diagonal)
    wp.tile_store(factor_lower[i], wp.tile_cholesky(shifted))
    wp.tile_store(factor_upper[i], wp.tile_cholesky(shifted, fill_mode="upper"))

    wp.tile_assign(matrix, wp.tile_load(block[i], shape=(2, 3)), offset=(1, 4))
    wp.tile_store(patched[i], matrix)
    row = wp.tile_zeros(shape=wp.static(2 * TILE), dtype=float)
    wp.tile_assign(row, diagonal, offset=(TILE // 2,))
    wp.tile_store(padded[i], row)


@wp.kernel
def countdown_kernel(remaining: wp.array[int], runs: wp.array[int]):
    remaining[0] = remaining[0] - 1
    runs[0] = runs[0] + 1


@wp.kernel
def increment_kernel(x: wp.array[float], step: float):
    i = wp.tid()
    x[i] = x[i] + step


@wp.kernel
def accumulate_kernel(x: wp.array[float], total: wp.array[float]):
    i = wp.tid()
    total[i] = total[i] + x[i]


mat55 = wp.types.matrix((5, 5), float)


@wp.func
def product55(x: mat55, y: mat55):
    return x * y


@wp.func
def transpose55(x: mat55):
    return wp.transpose(x)


@wp.kernel
def matrix_chain_kernel(a: wp.array[mat55], b: wp.array[mat55], out: wp.array[mat55], out_functions: wp.array[mat55]):
    i = wp.tid()
    p = a[i] * b[i]
    q = wp.transpose(p) + a[i] * 2.0 - b[i]
    out[i] = q * wp.transpose(a[i]) * p

    # the same chain through user functions, which take the matrices by value
    p = product55(a[i], b[i])
    q = transpose55(p) + a[i] * 2.0 - b[i]
    out_functions[i] = product55(product55(q, transpose55(a[i])), p)


@wp.func_native(snippet="return __builtin_ctzll((unsigned long long)x);")
def count_trailing_zeros(x: wp.uint64) -> int: ...


@wp.kernel
def native_snippet_kernel(x: wp.array[wp.uint64], out: wp.array[int]):
    i = wp.tid()
    block_total = wp.tile_scan_inclusive(wp.tile(count_trailing_zeros(x[i])))
    out[i] = block_total[wp.block_dim() - 1] + wp.block_dim()


# Metal cannot run the next four kernels, which share their module with the kernels above.
@wp.kernel
def transform_kernel(x: wp.array[wp.transform]):
    i = wp.tid()
    x[i] = wp.transform_identity()


@wp.kernel
def float64_kernel(x: wp.array[wp.float64]):
    i = wp.tid()
    x[i] = x[i] * wp.float64(2.0)


mat77 = wp.types.matrix((7, 7), float)


@wp.kernel
def large_matrix_kernel(x: wp.array[mat77]):
    i = wp.tid()
    x[i] = x[i] * 2.0


@wp.kernel
def int64_atomic_kernel(x: wp.array[wp.int64], total: wp.array[wp.int64]):
    i = wp.tid()
    wp.atomic_add(total, 0, x[i])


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

    def test_vectors(self):
        rng = np.random.default_rng(42)
        a = rng.standard_normal((N, 3)).astype(np.float32)
        b = rng.standard_normal((N, 3)).astype(np.float32)

        def run(device):
            out = wp.zeros(N, dtype=wp.vec3, device=device)
            scalars = wp.zeros(N, dtype=float, device=device)
            inputs = [wp.array(a, dtype=wp.vec3, device=device), wp.array(b, dtype=wp.vec3, device=device)]
            inputs += [1.5, wp.vec3(0.1, 0.2, 0.3)]
            wp.launch(vector_math_kernel, dim=N, inputs=inputs, outputs=[out, scalars], device=device)
            return out.numpy(), scalars.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_allclose(metal[0], cpu[0], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(metal[1], cpu[1], rtol=1e-5, atol=1e-5)

    def test_matrices(self):
        rng = np.random.default_rng(42)
        m = rng.standard_normal((N, 3, 3)).astype(np.float32)
        v = rng.standard_normal((N, 3)).astype(np.float32)

        def run(device):
            outputs = [
                wp.zeros(N, dtype=wp.mat33, device=device),
                wp.zeros(N, dtype=wp.vec3, device=device),
                wp.zeros(N, dtype=float, device=device),
            ]
            inputs = [wp.array(m, dtype=wp.mat33, device=device), wp.array(v, dtype=wp.vec3, device=device)]
            wp.launch(matrix_math_kernel, dim=N, inputs=inputs, outputs=outputs, device=device)
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_allclose(metal_output, cpu_output, rtol=1e-4, atol=1e-4)

    def test_quaternions(self):
        rng = np.random.default_rng(42)
        q = rng.standard_normal((N, 4)).astype(np.float32)
        v = rng.standard_normal((N, 3)).astype(np.float32)

        def run(device):
            outputs = [
                wp.zeros(N, dtype=wp.vec3, device=device),
                wp.zeros(N, dtype=wp.quat, device=device),
                wp.zeros(N, dtype=wp.mat33, device=device),
            ]
            inputs = [wp.array(q, dtype=wp.quat, device=device), wp.array(v, dtype=wp.vec3, device=device)]
            wp.launch(quaternion_kernel, dim=N, inputs=inputs, outputs=outputs, device=device)
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_allclose(metal_output, cpu_output, rtol=1e-5, atol=1e-5)

    def test_eig3(self):
        rng = np.random.default_rng(42)
        m = rng.standard_normal((N, 3, 3)).astype(np.float32)
        symmetric = m + m.transpose(0, 2, 1)

        def run(device):
            vectors = wp.zeros(N, dtype=wp.mat33, device=device)
            values = wp.zeros(N, dtype=wp.vec3, device=device)
            inputs = [wp.array(symmetric, dtype=wp.mat33, device=device)]
            wp.launch(eig3_kernel, dim=N, inputs=inputs, outputs=[vectors, values], device=device)
            return vectors.numpy(), values.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_allclose(metal[0], cpu[0], rtol=1e-4, atol=1e-4)
        np.testing.assert_allclose(metal[1], cpu[1], rtol=1e-4, atol=1e-4)

    def test_spatial_vectors(self):
        rng = np.random.default_rng(42)
        s = rng.integers(-8, 9, (N, 6)).astype(np.float32)

        def run(device):
            out = wp.zeros(N, dtype=wp.spatial_vector, device=device)
            top = wp.zeros(N, dtype=wp.vec3, device=device)
            inputs = [wp.array(s, dtype=wp.spatial_vector, device=device)]
            wp.launch(spatial_kernel, dim=N, inputs=inputs, outputs=[out, top], device=device)
            return out.numpy(), top.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal[0], cpu[0])
        np.testing.assert_array_equal(metal[1], s[:, :3])

    def test_element_access(self):
        """Kernels write components of array elements, accumulate vectors, and read through views."""
        rng = np.random.default_rng(42)
        shape = (16, 5)
        rows = rng.integers(-8, 9, shape).astype(np.float32)
        points = rng.integers(-8, 9, (*shape, 3)).astype(np.float32)

        def run(device):
            points_array = wp.array(points, dtype=wp.vec3, device=device)
            outputs = [
                wp.zeros(shape[0], dtype=wp.vec2i, device=device),
                wp.zeros(shape[0], dtype=wp.vec3, device=device),
                wp.zeros(shape[0], dtype=int, device=device),
                wp.zeros(shape[0], dtype=float, device=device),
            ]
            inputs = [wp.array(rows, dtype=float, device=device), points_array]
            wp.launch(element_access_kernel, dim=shape, inputs=inputs, outputs=outputs, device=device)
            return [points_array.numpy()] + [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)
        np.testing.assert_array_equal(metal[3], np.full(shape[0], 2 ** shape[1] - 1))
        np.testing.assert_array_equal(metal[4], rows.sum(axis=1))

    def test_structs(self):
        """A struct argument reaches the kernel with its array field, and kernels build structs."""
        rng = np.random.default_rng(42)
        points = rng.standard_normal((N, 3)).astype(np.float32)
        offsets = rng.random(7).astype(np.float32)

        def run(device):
            sphere = Sphere()
            sphere.center = wp.vec3(0.5, -0.25, 1.0)
            sphere.radius = 0.75
            sphere.offsets = wp.array(offsets, dtype=float, device=device)
            out = wp.zeros(N, dtype=float, device=device)
            inputs = [sphere, wp.array(points, dtype=wp.vec3, device=device)]
            wp.launch(struct_kernel, dim=N, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_allclose(metal, cpu, rtol=1e-5, atol=1e-5)

    def test_struct_of_many_components(self):
        """A struct of small members with many components in all is passed like a value of many components.

        Its vectors and matrices are zero until they are assigned, and a read with a variable index sees what a
        copy of the struct stored.
        """
        rng = np.random.default_rng(42)
        vert = rng.standard_normal((N + 8, 3)).astype(np.float32)
        vert_index = rng.integers(1, 100, N + 8).astype(np.int32)

        def run(device):
            points = wp.zeros((N, 2), dtype=wp.vec3, device=device)
            index = wp.zeros((N, 2), dtype=int, device=device)
            inputs = [wp.array(vert, dtype=wp.vec3, device=device), wp.array(vert_index, device=device), 3]
            wp.launch(simplex_kernel, dim=N, inputs=inputs, outputs=[points, index], device=device)
            return points.numpy(), index.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        i = np.arange(N)
        expected_points = np.stack([vert[i] - vert[i + 1], vert[i + 4] - vert[i + 5]], axis=1)
        expected_index = vert_index[i[:, None] + [0, 4]]
        for cpu_output, metal_output, expected in zip(cpu, metal, (expected_points, expected_index), strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)
            np.testing.assert_array_equal(metal_output, expected)

    def test_sqrt_is_correctly_rounded(self):
        rng = np.random.default_rng(42)
        x = rng.uniform(0.0, 100.0, N).astype(np.float32)
        v = rng.standard_normal((N, 3)).astype(np.float32)

        def run(device):
            outputs = [wp.zeros(N, dtype=float, device=device) for _ in range(2)]
            inputs = [wp.array(x, dtype=float, device=device), wp.array(v, dtype=wp.vec3, device=device)]
            wp.launch(sqrt_kernel, dim=N, inputs=inputs, outputs=outputs, device=device)
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal[0], np.sqrt(x))
        np.testing.assert_array_equal(metal[1], cpu[1])

    def test_printf_is_dropped(self):
        """wp.printf() compiles to nothing on Metal, so a kernel that contains it still runs."""
        out = wp.zeros(8, dtype=int, device="metal")
        wp.launch(printf_kernel, dim=8, outputs=[out], device="metal")
        np.testing.assert_array_equal(out.numpy(), np.arange(8))

    def test_tile_cholesky(self):
        """The threads of a block factor and solve a system together, sharing the elements of each step.

        A block with fewer threads than the matrix has rows gives a thread several rows, the threads of a
        block of 64 do not all run in step with each other, and one thread does all of the work in a block
        of its own.
        """
        rng = np.random.default_rng(42)
        count = 16

        def check(size, block_dim):
            kernel = create_tile_solve_kernel(size)
            m = rng.standard_normal((count, size, size)).astype(np.float32)
            a = m @ m.transpose(0, 2, 1) + size * np.eye(size, dtype=np.float32)
            b = rng.standard_normal((count, size)).astype(np.float32)

            def run(device):
                outputs = [wp.zeros((count, size), dtype=float, device=device) for _ in range(2)]
                outputs += [wp.zeros((count, size, size), dtype=float, device=device) for _ in range(3)]
                inputs = [wp.array(a, dtype=float, device=device), wp.array(b, dtype=float, device=device)]
                wp.launch_tiled(kernel, dim=[count], inputs=inputs, outputs=outputs, block_dim=block_dim, device=device)
                return [output.numpy() for output in outputs]

            cpu, metal = run_on_cpu_and_metal(run)
            for cpu_output, metal_output in zip(cpu, metal, strict=True):
                np.testing.assert_allclose(metal_output, cpu_output, rtol=1e-4, atol=1e-5)
            x_upper, x_lower, factor_upper, factor_lower, factor_copy = metal
            solution = np.linalg.solve(a, b[..., None])[..., 0]
            np.testing.assert_allclose(x_upper, solution, rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(x_lower, solution, rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(factor_lower, np.linalg.cholesky(a), rtol=1e-3, atol=1e-4)
            np.testing.assert_allclose(factor_upper, factor_lower.transpose(0, 2, 1), rtol=1e-4, atol=1e-5)
            np.testing.assert_allclose(factor_copy, factor_lower, rtol=1e-4, atol=1e-5)

        for size, block_dim in ((6, 32), (9, 4), (12, 64), (9, 1)):
            with self.subTest(size=size, block_dim=block_dim):
                check(size, block_dim)

    def test_matrix_chain(self):
        """Functions that take values of many components are inlined into their callers, see ``metal_builtin.h``."""
        rng = np.random.default_rng(42)
        a = rng.standard_normal((16, 5, 5)).astype(np.float32)
        b = rng.standard_normal((16, 5, 5)).astype(np.float32)

        def run(device):
            outputs = [wp.zeros(16, dtype=mat55, device=device) for _ in range(2)]
            inputs = [wp.array(a, dtype=mat55, device=device), wp.array(b, dtype=mat55, device=device)]
            wp.launch(matrix_chain_kernel, dim=16, inputs=inputs, outputs=outputs, device=device)
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        p = a @ b
        q = p.transpose(0, 2, 1) + 2.0 * a - b
        expected = q @ a.transpose(0, 2, 1) @ p
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_allclose(metal_output, cpu_output, rtol=1e-4, atol=1e-3)
            np.testing.assert_allclose(metal_output, expected, rtol=1e-3, atol=1e-2)

    def test_tile_maps(self):
        """The threads of a block each map their elements of a tile, and reduce a tile together."""
        rng = np.random.default_rng(42)
        count = 16
        x = rng.integers(-8, 9, (count, TILE)).astype(np.float32)
        y = rng.integers(-8, 9, (count, TILE)).astype(np.float32)

        def run(device):
            outputs = [
                wp.zeros((count, TILE), dtype=float, device=device),
                wp.zeros(count, dtype=float, device=device),
                wp.zeros((count, TILE), dtype=float, device=device),
            ]
            blocks = wp.zeros(count, dtype=int, device=device)
            inputs = [wp.array(x, dtype=float, device=device), wp.array(y, dtype=float, device=device)]
            wp.launch_tiled(
                tile_map_kernel, dim=[count], inputs=inputs, outputs=[*outputs, blocks], block_dim=32, device=device
            )
            if device == "metal":
                np.testing.assert_array_equal(blocks.numpy(), 32)
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)
        np.testing.assert_array_equal(metal[0], 0.5 * (2.0 * x - y))
        np.testing.assert_array_equal(metal[1], (2.0 * x - y).sum(axis=1))
        expected = np.zeros_like(x)
        expected[:, TILE // 2 :] = x[:, TILE // 2 :] + 1.0
        np.testing.assert_array_equal(metal[2], expected)

    def test_tile_matmul(self):
        rng = np.random.default_rng(42)
        count = 16
        a = rng.integers(-4, 5, (count, TILE, 4)).astype(np.float32)
        b = rng.integers(-4, 5, (count, TILE, 4)).astype(np.float32)

        def run(device):
            out = wp.zeros((count, TILE, TILE), dtype=float, device=device)
            inputs = [wp.array(a, dtype=float, device=device), wp.array(b, dtype=float, device=device)]
            wp.launch_tiled(tile_matmul_kernel, dim=[count], inputs=inputs, outputs=[out], block_dim=32, device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal, cpu)
        np.testing.assert_array_equal(metal, a @ b.transpose(0, 2, 1))

        # A product replaces what its tile held, here the values that are not numbers of the product before.
        a[0] = np.nan

        def run_loop(device):
            out = wp.zeros((count, TILE, TILE), dtype=float, device=device)
            inputs = [wp.array(a, dtype=float, device=device), count]
            wp.launch_tiled(tile_matmul_loop_kernel, dim=[1], inputs=inputs, outputs=[out], block_dim=32, device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run_loop)
        np.testing.assert_array_equal(metal, cpu)
        np.testing.assert_array_equal(metal[1:], a[1:] @ a[1:].transpose(0, 2, 1))

    def test_tile_gather(self):
        """The threads of a block gather the elements of a tile through a tile of indices, and view it as a matrix.

        Each thread keeps its own indices, so the memory of the block only has to hold the gathered tile. The
        larger tile here would not fit into it together with its indices.
        """
        rng = np.random.default_rng(42)
        count = 16
        values = rng.standard_normal((count, 100)).astype(np.float32)

        for size in (TILE_AREA, 5000):
            kernel = create_tile_gather_kernel(size)
            indices = rng.integers(0, 100, size).astype(np.int32)

            def run(device, kernel=kernel, indices=indices, size=size):
                out = wp.zeros((count, size // TILE, TILE), dtype=float, device=device)
                blocks = wp.zeros(count, dtype=int, device=device)
                inputs = [wp.array(values, dtype=float, device=device), wp.array(indices, dtype=int, device=device)]
                wp.launch_tiled(kernel, dim=[count], inputs=inputs, outputs=[out, blocks], block_dim=32, device=device)
                if device == "metal":
                    np.testing.assert_array_equal(blocks.numpy(), 32)
                return out.numpy()

            with self.subTest(size=size):
                cpu, metal = run_on_cpu_and_metal(run)
                np.testing.assert_array_equal(metal, cpu)
                np.testing.assert_array_equal(metal, values[:, indices].reshape(count, size // TILE, TILE))

    def test_tile_blocks(self):
        """A block of a tiled launch is a group of threads, whose index in the group ends ``wp.tid()``."""
        rng = np.random.default_rng(42)
        count = 16
        x = rng.integers(-8, 9, (count, 3 * TILE)).astype(np.float32)

        def run(device):
            sums = wp.zeros(count, dtype=float, device=device)
            lanes = wp.zeros((count, TILE), dtype=int, device=device)
            inputs = [wp.array(x, dtype=float, device=device)]
            wp.launch_tiled(
                tile_lane_kernel, dim=[count], inputs=inputs, outputs=[sums, lanes], block_dim=TILE, device=device
            )
            return sums.numpy(), lanes.numpy()

        (cpu_sums, _), (metal_sums, metal_lanes) = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal_sums, cpu_sums)
        np.testing.assert_array_equal(metal_sums, x.sum(axis=1))
        np.testing.assert_array_equal(metal_lanes, TILE)

        # Without a tiled launch, the threads of the launch form the blocks in their order, as on CUDA.
        x = rng.integers(-8, 9, 4 * TILE).astype(np.float32)
        out = wp.zeros(x.size, dtype=float, device="metal")
        inputs = [wp.array(x, dtype=float, device="metal")]
        wp.launch(tile_block_sum_kernel, dim=x.size, inputs=inputs, outputs=[out], block_dim=TILE, device="metal")
        np.testing.assert_array_equal(out.numpy(), np.repeat(2.0 * x.reshape(4, TILE).sum(axis=1), TILE))

    def test_tile_blocks_of_one_thread(self):
        """A kernel whose tiles the threads of a block cannot share runs with one thread in each block."""
        rng = np.random.default_rng(42)
        count = 4
        x = rng.integers(-8, 9, (count, TILE)).astype(np.float32)

        # A function has no threadgroup memory to share a tile in.
        def run_function(device):
            sums = wp.zeros(count, dtype=float, device=device)
            blocks = wp.zeros(count, dtype=int, device=device)
            inputs = [wp.array(x, dtype=float, device=device)]
            wp.launch_tiled(
                tile_function_kernel, dim=[count], inputs=inputs, outputs=[sums, blocks], block_dim=32, device=device
            )
            if device == "metal":
                np.testing.assert_array_equal(blocks.numpy(), 1)
            return sums.numpy()

        cpu, metal = run_on_cpu_and_metal(run_function)
        np.testing.assert_array_equal(metal, cpu)
        np.testing.assert_array_equal(metal, x.sum(axis=1))

        # A tile of this size that a block has to share is larger than the memory that a threadgroup has on
        # Apple GPUs.
        a = rng.standard_normal((count, LARGE_TILE, LARGE_TILE)).astype(np.float32)
        out = wp.zeros(a.shape, dtype=float, device="metal")
        blocks = wp.zeros(count, dtype=int, device="metal")
        inputs = [wp.array(a, dtype=float, device="metal")]
        wp.launch_tiled(
            tile_large_kernel, dim=[count], inputs=inputs, outputs=[out, blocks], block_dim=32, device="metal"
        )
        np.testing.assert_array_equal(blocks.numpy(), 1)
        np.testing.assert_array_equal(out.numpy(), a.transpose(0, 2, 1))

    def test_tile_arguments(self):
        """A function takes a tile in blocks of one thread, where ``wp.tile_argmin()`` and ``wp.tile_argmax()`` run."""
        count = 4
        x = np.random.default_rng(42).permutation(count * TILE).reshape(count, TILE).astype(np.float32)

        def run(device):
            out = wp.zeros(count, dtype=float, device=device)
            extremes = wp.zeros((count, 2), dtype=int, device=device)
            blocks = wp.zeros(count, dtype=int, device=device)
            inputs = [wp.array(x, dtype=float, device=device)]
            outputs = [out, extremes, blocks]
            wp.launch_tiled(
                tile_argument_kernel, dim=[count], inputs=inputs, outputs=outputs, block_dim=32, device=device
            )
            if device == "metal":
                np.testing.assert_array_equal(blocks.numpy(), 1)
            return out.numpy(), extremes.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal[0], cpu[0])
        np.testing.assert_array_equal(metal[0], 21.0 * (x[:, 0] + 2.0 * x[:, 1] + 3.0 * x[:, 3]))
        np.testing.assert_array_equal(metal[1], cpu[1])
        np.testing.assert_array_equal(metal[1], np.stack([x.argmin(axis=1), x.argmax(axis=1)], axis=1))

    def test_lane_dimension(self):
        """A launch whose last dimension is the block size gives a kernel that runs in blocks of one thread one lane."""
        count = 4
        x = np.random.default_rng(42).permutation(count * TILE).reshape(count, TILE).astype(np.float32)
        expected = (x[:, 0] + 2.0 * x[:, 1] + 3.0 * x[:, 3]) * np.arange(TILE).sum() + TILE
        inputs = [wp.array(x, dtype=float, device="metal")]

        out = wp.zeros(count, dtype=float, device="metal")
        wp.launch(tile_lanes_kernel, dim=(count, 32), inputs=inputs, outputs=[out], block_dim=32, device="metal")
        np.testing.assert_array_equal(out.numpy(), expected)

        out.zero_()
        wp.launch_tiled(tile_lanes_kernel, dim=[count], inputs=inputs, outputs=[out], block_dim=32, device="metal")
        np.testing.assert_array_equal(out.numpy(), expected)

    def test_unsupported_block_size(self):
        """A block cannot have more threads than a threadgroup."""
        x = wp.zeros((1, 3 * TILE), dtype=float, device="metal")
        outputs = [wp.zeros(1, dtype=float, device="metal"), wp.zeros((1, 4096), dtype=int, device="metal")]
        with self.assertRaisesRegex(RuntimeError, "block_dim=4096 exceeds"):
            wp.launch_tiled(tile_lane_kernel, dim=[1], inputs=[x], outputs=outputs, block_dim=4096, device="metal")

    def test_tile_sort(self):
        """A kernel with a tile function that has no version for cooperating threads runs with one thread per block."""
        rng = np.random.default_rng(42)
        count = 16
        # distinct keys in each row, so that the order of the values is unique
        keys = rng.permuted(np.tile(np.arange(TILE, dtype=np.float32) - 3.5, (count, 1)), axis=1)
        values = rng.integers(0, 1000, (count, TILE)).astype(np.int32)

        def run(device):
            sorted_keys = wp.zeros((count, TILE), dtype=float, device=device)
            sorted_values = wp.zeros((count, TILE), dtype=int, device=device)
            blocks = wp.zeros(count, dtype=int, device=device)
            inputs = [wp.array(keys, dtype=float, device=device), wp.array(values, dtype=int, device=device)]
            outputs = [sorted_keys, sorted_values, blocks]
            wp.launch_tiled(tile_sort_kernel, dim=[count], inputs=inputs, outputs=outputs, block_dim=32, device=device)
            np.testing.assert_array_equal(blocks.numpy(), 1)
            return [sorted_keys.numpy(), sorted_values.numpy()]

        cpu, metal = run_on_cpu_and_metal(run)
        order = np.argsort(keys, axis=1)
        np.testing.assert_array_equal(metal[0], np.take_along_axis(keys, order, axis=1))
        np.testing.assert_array_equal(metal[1], np.take_along_axis(values, order, axis=1))
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)

    def test_tile_assembly(self):
        """A matrix gets a diagonal added and is factored into a new tile, and tiles are copied into larger ones."""
        rng = np.random.default_rng(42)
        count = 16
        m = rng.standard_normal((count, TILE, TILE)).astype(np.float32)
        a = m @ m.transpose(0, 2, 1)
        d = rng.uniform(1.0, 2.0, (count, TILE)).astype(np.float32)
        block = rng.standard_normal((count, 2, 3)).astype(np.float32)

        def run(device):
            outputs = [wp.zeros((count, TILE, TILE), dtype=float, device=device) for _ in range(3)]
            outputs.append(wp.zeros((count, 2 * TILE), dtype=float, device=device))
            inputs = [wp.array(x, dtype=float, device=device) for x in (a, d, block)]
            wp.launch_tiled(
                tile_assemble_kernel, dim=[count], inputs=inputs, outputs=outputs, block_dim=32, device=device
            )
            return [output.numpy() for output in outputs]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_allclose(metal_output, cpu_output, rtol=1e-4, atol=1e-5)
        factor_lower, factor_upper, patched, padded = metal
        shifted = a + d[:, :, None] * np.eye(TILE, dtype=np.float32)
        np.testing.assert_allclose(factor_lower, np.linalg.cholesky(shifted), rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(factor_upper, factor_lower.transpose(0, 2, 1), rtol=1e-4, atol=1e-5)
        expected = a.copy()
        expected[:, 1:3, 4:7] = block
        np.testing.assert_array_equal(patched, expected)
        expected = np.zeros((count, 2 * TILE), dtype=np.float32)
        expected[:, TILE // 2 : TILE // 2 + TILE] = d
        np.testing.assert_array_equal(padded, expected)

    def test_native_snippet(self):
        """A native snippet of portable code is compiled for Metal as it is written."""
        values = (np.uint64(1) << np.arange(40, dtype=np.uint64)) * np.uint64(3)

        def run(device):
            out = wp.zeros(values.size, dtype=int, device=device)
            inputs = [wp.array(values, dtype=wp.uint64, device=device)]
            wp.launch(native_snippet_kernel, dim=values.size, inputs=inputs, outputs=[out], device=device)
            return out.numpy()

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal, cpu)
        np.testing.assert_array_equal(metal, np.arange(40) + 1)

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
        with self.assertRaisesRegex(RuntimeError, "float64 .*no double-precision type"):
            wp.launch(float64_kernel, dim=4, inputs=[x], device="metal")

    def test_host_access_waits_for_kernels(self):
        """Launches return before the GPU has run them, and host operations on the arrays wait for it."""

        def run(device):
            x = wp.zeros(1000, dtype=float, device=device)
            y = wp.zeros(1000, dtype=float, device=device)
            total = wp.zeros(1000, dtype=float, device=device)
            odd = wp.zeros(7, dtype=wp.int8, device=device)
            sums = []
            for step in range(200):
                wp.launch(increment_kernel, dim=1000, inputs=[x, float(step % 5)], device=device)
                wp.launch(accumulate_kernel, dim=1000, inputs=[x, total], device=device)
                if step % 40 == 10:
                    # filled by the GPU, in order with the launches
                    x.zero_()
                elif step % 40 == 20:
                    # filled and copied by the GPU too, the bytes that are not whole words by a
                    # kernel that writes bytes
                    x.fill_(2.0)
                    wp.copy(y, x)
                    odd.fill_(3)
                    odd.zero_()
                elif step % 40 == 30:
                    sums.append(wp.utils.array_sum(total))
            return [x.numpy(), y.numpy(), total.numpy(), odd.numpy(), np.array(sums)]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)

    def test_array_from_data_waits_for_kernels(self):
        """An array made from host data may get the buffer of a freed array that queued kernels still read."""
        count = 1493  # a size that no other test leaves among the freed buffers
        expected = np.arange(count, dtype=np.float32)
        busy = wp.zeros(1 << 20, dtype=float, device="metal")
        out = wp.zeros(count, dtype=float, device="metal")
        for _ in range(5):
            a = wp.array(expected, dtype=float, device="metal")
            ptr = a.ptr
            out.zero_()
            for _ in range(20):
                wp.launch(increment_kernel, dim=busy.size, inputs=[busy, 1.0], device="metal")
            wp.launch(accumulate_kernel, dim=count, inputs=[a, out], device="metal")
            del a
            b = wp.array(np.full(count, -1.0, dtype=np.float32), dtype=float, device="metal")
            self.assertEqual(b.ptr, ptr)
            assert_np_equal(out.numpy(), expected)

    def test_fills_and_copies(self):
        """Fills, and copies of whole words, run on the GPU in order with the launches, and the host copies the rest."""

        def run(device):
            x = wp.zeros(N, dtype=float, device=device)
            wp.launch(increment_kernel, dim=N, inputs=[x, 1.0], device=device)
            y = wp.full(N, 2.5, dtype=float, device=device)
            wp.copy(y, x, dest_offset=N // 2, count=N // 4)
            wp.launch(increment_kernel, dim=N, inputs=[y, 1.0], device=device)
            # between two ranges of one array
            wp.copy(y, y, dest_offset=3 * N // 4, count=N // 4)

            shorts = wp.zeros(10, dtype=wp.int16, device=device)
            # two values make a word
            shorts.fill_(-3)
            # a range that starts inside a word, which is filled in bytes
            shorts[1:].fill_(7)
            vectors = wp.full(5, wp.vec3(1.0, 2.0, 3.0), dtype=wp.vec3, device=device)
            wide = wp.full(6, 2**40 + 7, dtype=wp.uint64, device=device)
            flags = wp.full(12, True, dtype=wp.bool, device=device)
            odd = wp.full(7, 3, dtype=wp.int8, device=device)
            # a range that starts at an odd byte
            odd[3:].fill_(-1)
            # four values make three words
            triples = wp.full(8, wp.vec3ub(1, 2, 3), dtype=wp.vec3ub, device=device)
            arrays = [x, y, shorts, vectors, wide, flags, odd, triples, wp.clone(vectors), wp.clone(odd)]
            return [a.numpy() for a in arrays]

        cpu, metal = run_on_cpu_and_metal(run)
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)

        # ranges of one array that overlap are copied as if through a temporary
        data = np.arange(16, dtype=np.float32)
        a = wp.array(data, dtype=float, device="metal")
        wp.copy(a, a, dest_offset=1, count=15)
        np.testing.assert_array_equal(a.numpy(), np.concatenate((data[:1], data[:15])))

    def test_conditions_wait_for_kernels(self):
        """``wp.capture_while()`` and ``wp.capture_if()`` read a condition that queued kernels still have to write."""

        def run(device):
            remaining = wp.array([20], dtype=int, device=device)
            runs = wp.zeros(1, dtype=int, device=device)
            launches = []

            def countdown():
                # a loop that reads the condition too early runs past zero and never ends
                launches.append(None)
                self.assertLessEqual(len(launches), 21)
                wp.launch(countdown_kernel, dim=1, inputs=[remaining, runs], device=device)

            wp.capture_while(remaining, countdown)
            # the condition is zero here, and the next launch makes it nonzero
            countdown()
            branches = []
            wp.capture_if(remaining, on_true=lambda: branches.append(1), on_false=lambda: branches.append(0))
            return [runs.numpy(), np.array(branches)]

        cpu, metal = run_on_cpu_and_metal(run)
        np.testing.assert_array_equal(metal[0], [21])
        np.testing.assert_array_equal(metal[1], [1])
        for cpu_output, metal_output in zip(cpu, metal, strict=True):
            np.testing.assert_array_equal(metal_output, cpu_output)

    def test_torch_tensor_shares_memory(self):
        """``wp.to_torch()`` returns a CPU tensor over the memory of the array, which the host addresses directly."""
        try:
            import torch  # noqa: PLC0415
        except ImportError:
            self.skipTest("Requires PyTorch")

        x = wp.array(np.arange(12, dtype=np.float32).reshape(4, 3), dtype=wp.vec3, device="metal")
        flat = wp.zeros(N, dtype=float, device="metal")
        tensor = wp.to_torch(x)
        flat_tensor = wp.to_torch(flat)
        self.assertEqual(tensor.device.type, "cpu")
        self.assertEqual(tuple(tensor.shape), (4, 3))
        self.assertEqual(wp.device_to_torch("metal"), "cpu")
        np.testing.assert_array_equal(tensor.numpy(), x.numpy())

        # a write through the tensor is visible to kernels, and their results are visible through the tensor
        flat_tensor[:] = torch.arange(N, dtype=torch.float32)
        for _ in range(10):
            wp.launch(increment_kernel, dim=N, inputs=[flat, 0.5], device="metal")
        wp.synchronize_device("metal")
        np.testing.assert_array_equal(flat_tensor.numpy(), np.arange(N, dtype=np.float32) + 5.0)

        # the tensor keeps the memory alive
        del flat
        self.assertEqual(float(flat_tensor[N - 1]), N - 1 + 5.0)
        self.assertEqual(tuple(wp.to_torch(wp.zeros((0, 3), dtype=float, device="metal")).shape), (0, 3))

    def test_free_before_kernels_run(self):
        """An array can be freed while kernels that use it are queued: its memory stays until they have run."""
        total = wp.zeros(1000, dtype=float, device="metal")
        for _ in range(100):
            x = wp.ones(1000, dtype=float, device="metal")
            wp.launch(accumulate_kernel, dim=1000, inputs=[x, total], device="metal")
            del x
        wp.synchronize_device("metal")
        np.testing.assert_array_equal(total.numpy(), np.full(1000, 100.0, dtype=np.float32))

    def test_freed_buffers_are_reused(self):
        """Freed buffers serve allocations of the same size, and the allocator keeps only so many of them."""
        allocator = wp.get_device("metal").default_allocator
        gc.collect()
        allocator.release_idle()
        limit = allocator.idle_limit
        try:
            a = wp.full(1237, 7.0, dtype=float, device="metal")
            ptr, small = a.ptr, a.capacity
            del a
            self.assertEqual(allocator.idle_bytes, small)
            # the buffer comes back, and an array of zeros does not show what the last array left there
            b = wp.zeros(1237, dtype=float, device="metal")
            self.assertEqual(b.ptr, ptr)
            self.assertEqual(allocator.idle_bytes, 0)
            np.testing.assert_array_equal(b.numpy(), 0.0)
            del b

            c = wp.empty(3511, dtype=float, device="metal")
            large = c.capacity
            del c
            self.assertEqual(allocator.idle_bytes, small + large)
            # over the limit, the size that was not used for the longest goes first
            allocator.idle_limit = large
            c = wp.empty(3511, dtype=float, device="metal")
            del c
            self.assertEqual(allocator.idle_bytes, large)

            allocator.idle_limit = 0
            c = wp.empty(3511, dtype=float, device="metal")
            self.assertEqual(allocator.idle_bytes, 0)
            del c
            self.assertEqual(allocator.idle_bytes, 0)
        finally:
            allocator.idle_limit = limit

    def test_graph_capture(self):
        """A capture records launches, fills and copies without running them, and every launch of the graph does."""
        device = wp.get_device("metal")
        allocator = device.default_allocator
        gc.collect()
        allocator.release_idle()

        x = wp.zeros(N, dtype=float, device=device)
        total = wp.zeros(N, dtype=float, device=device)
        last = wp.zeros(N, dtype=float, device=device)
        with wp.ScopedCapture(device=device) as capture:
            self.assertTrue(device.is_capturing)
            wp.launch(increment_kernel, dim=N, inputs=[x, 1.0], device=device)
            # every launch of the graph fills the arrays that the capture makes
            scratch = wp.zeros(N, dtype=float, device=device)
            wp.launch(accumulate_kernel, dim=N, inputs=[x, scratch], device=device)
            wp.launch(accumulate_kernel, dim=N, inputs=[scratch, total], device=device)
            half = wp.full(N, 0.5, dtype=float, device=device)
            wp.launch(accumulate_kernel, dim=N, inputs=[half, total], device=device)
            wp.copy(last, total)
            del scratch, half
        self.assertFalse(device.is_capturing)
        np.testing.assert_array_equal(x.numpy(), 0.0)

        # the graph keeps the buffers of its two arrays: it would overwrite an array that got one of them
        self.assertEqual(allocator.idle_bytes, 0)
        other = wp.full(N, 7.0, dtype=float, device=device)
        for _ in range(3):
            wp.capture_launch(capture.graph)
        np.testing.assert_array_equal(x.numpy(), 3.0)
        np.testing.assert_array_equal(total.numpy(), 7.5)
        np.testing.assert_array_equal(last.numpy(), 7.5)
        np.testing.assert_array_equal(other.numpy(), 7.0)

        del capture
        self.assertEqual(allocator.idle_bytes, 2 * x.capacity)

    def test_graph_capture_rejects_host_operations(self):
        """A capture records what the GPU is to do, and operations that need the host say that it cannot."""
        device = wp.get_device("metal")
        x = wp.zeros(N, dtype=float, device=device)
        odd = wp.zeros(7, dtype=wp.int8, device=device)
        # values of more bytes than a command takes
        large = wp.zeros(2, dtype=wp.types.vector(1025, float), device=device)
        condition = wp.ones(1, dtype=int, device=device)
        with wp.ScopedCapture(device=device) as first:
            wp.launch(increment_kernel, dim=N, inputs=[x, 1.0], device=device)
            # bytes that are not whole words are recorded too
            odd.fill_(3)
            with self.assertRaisesRegex(RuntimeError, "while graph capture is active"):
                x.numpy()
            with self.assertRaisesRegex(RuntimeError, "while graph capture is active"):
                wp.synchronize_device(device)
            with self.assertRaisesRegex(RuntimeError, "cannot record this fill"):
                large.fill_(1.0)
            with self.assertRaisesRegex(RuntimeError, "cannot record this copy"):
                wp.copy(x, x, dest_offset=1, count=N - 1)
            with self.assertRaisesRegex(NotImplementedError, r"capture_while\(\) cannot be recorded"):
                wp.capture_while(condition, lambda: None)
            with self.assertRaisesRegex(NotImplementedError, r"capture_if\(\) cannot be recorded"):
                wp.capture_if(condition, on_true=lambda: None)
            with self.assertRaisesRegex(RuntimeError, "already in progress"):
                wp.capture_begin(device=device)
        with wp.ScopedCapture(device=device):
            with self.assertRaisesRegex(RuntimeError, "Cannot launch a graph"):
                wp.capture_launch(first.graph)
        with self.assertRaisesRegex(RuntimeError, "apic=True"):
            wp.capture_begin(device=device, apic=True)
        with self.assertRaisesRegex(RuntimeError, "not active"):
            wp.capture_end(device=device)
        with self.assertRaisesRegex(RuntimeError, "saved graph"):
            wp.capture_load("graph.wrp", device=device)
        with self.assertRaisesRegex(RuntimeError, "saved graph"):
            wp.capture_load_from_bytes(b"", device=device)

        # the graph holds what was recorded around the rejected operations
        np.testing.assert_array_equal(odd.numpy(), 0)
        wp.capture_launch(first.graph)
        np.testing.assert_array_equal(x.numpy(), 1.0)
        np.testing.assert_array_equal(odd.numpy(), 3)
        np.testing.assert_array_equal(large.numpy(), 0.0)

    def test_graph_in_loop(self):
        """Outside a capture, ``wp.capture_while()`` launches a graph until the condition that it writes is zero."""
        remaining = wp.array([5], dtype=int, device="metal")
        runs = wp.zeros(1, dtype=int, device="metal")
        with wp.ScopedCapture(device="metal") as capture:
            wp.launch(countdown_kernel, dim=1, inputs=[remaining, runs], device="metal")
        wp.capture_while(remaining, capture.graph)
        np.testing.assert_array_equal(runs.numpy(), [5])

    def test_unsupported_large_matrix(self):
        """The GPU compiler mishandles thread-local arrays above a size, so larger vectors and matrices are rejected."""
        x = wp.zeros(4, dtype=mat77, device="metal")
        with self.assertRaisesRegex(RuntimeError, "uses a vector or matrix with more than 32 components"):
            wp.launch(large_matrix_kernel, dim=4, inputs=[x], device="metal")

    def test_unsupported_kernel_in_shared_module(self):
        """A kernel that Metal cannot run fails alone: the other kernels of its module still launch."""
        x = wp.zeros(4, dtype=wp.transform, device="metal")
        with self.assertRaisesRegex(RuntimeError, "transform_kernel.* cannot run on the Metal device .*transform_t"):
            wp.launch(transform_kernel, dim=4, inputs=[x], device="metal")

    def test_unsupported_atomic_type(self):
        """Metal has no 64-bit atomics. The Metal compiler rejects the kernel, which is then left out alone."""
        x = wp.zeros(4, dtype=wp.int64, device="metal")
        total = wp.zeros(1, dtype=wp.int64, device="metal")
        with self.assertRaisesRegex(RuntimeError, "does not compile for Metal.*supports only int32, uint32, and"):
            wp.launch(int64_atomic_kernel, dim=4, inputs=[x], outputs=[total], device="metal")

    def test_loop_limit(self):
        """With a limit, a thread that runs too many loop iterations ends, and the kernel is reported."""

        @wp.func
        def one():
            return 1

        @wp.func
        def count(n: int):
            total = int(0)
            i = int(0)
            while i < n:
                total += one()
                i += 1
            return total, i

        @wp.kernel(module="unique")
        def count_kernel(repeats: int, n: wp.array[int], totals: wp.array[int]):
            total = int(0)
            for _ in range(repeats):
                counted, _last = count(n[wp.tid()])
                total += counted
            totals[wp.tid()] = total

        @wp.kernel(module="unique")
        def count_to_three_kernel():
            total = int(0)
            for _ in range(3):
                total += 1

        @wp.kernel(module="unique")
        def map_kernel(x: wp.array[float], out: wp.array[float]):
            out[0] = wp.tile_reduce(wp.add, wp.tile_map(square_plus, wp.tile_load(x, shape=8), 1.0))[0]

        def run(n, repeats=1):
            totals = wp.zeros(4, dtype=int, device="metal")
            inputs = [repeats, wp.array([1, 2, 3, n], dtype=int, device="metal")]
            wp.launch(count_kernel, dim=4, inputs=inputs, outputs=[totals], device="metal")
            return totals.numpy()

        limit = wp.config.metal_loop_limit
        try:
            wp.config.metal_loop_limit = 1000
            assert_np_equal(run(900), np.array([1, 2, 3, 900]))
            # The threads count through all loops and functions: no loop here runs 1,000 times.
            with self.assertRaisesRegex(RuntimeError, "count_kernel.*metal_loop_limit=1000"):
                run(300, repeats=5)
            with self.assertRaisesRegex(RuntimeError, "count_kernel.*metal_loop_limit=1000"):
                run(1 << 30)
            # The report is gone once it was raised, and the kernel runs as before.
            assert_np_equal(run(900), np.array([1, 2, 3, 900]))

            wp.launch(count_to_three_kernel, dim=4, device="metal")
            x = wp.array(np.arange(8), dtype=float, device="metal")
            out = wp.zeros(1, dtype=float, device="metal")
            wp.launch(map_kernel, dim=1, inputs=[x], outputs=[out], device="metal")
            assert_np_equal(out.numpy(), np.array([148.0]))
        finally:
            wp.config.metal_loop_limit = limit

    def test_unsupported_backward(self):
        x = wp.zeros(4, dtype=float, device="metal", requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "backward .* not supported"):
            wp.launch(double_in_place_kernel, dim=4, inputs=[x], adj_inputs=[x.grad], adjoint=True, device="metal")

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
