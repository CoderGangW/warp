// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Metal Shading Language counterpart of builtin.h, range.h, and array.h: the part of the wp::
// runtime that generated kernels can use on Metal devices. The Metal runtime compiler takes a
// single source string and has no include path, so code generation prepends this file to every
// module. The C++ headers cannot be shared because Metal has no double type and requires an
// address space on every pointer and reference: thread for kernel locals, device for array data.
//
// Code generation rejects any wp:: name that this file does not mention, so adding a builtin
// here is what makes it available on Metal.

#include <metal_stdlib>

// The Metal front end compiles this source to an intermediate form, and the GPU compiler turns
// that into machine code when a pipeline is created. The GPU compiler mishandles thread-local
// arrays in several ways, all of them silent. The definitions below, and limits that code
// generation enforces, keep generated code away from the cases that were found.
// design/metal-backend.md has the details.
//
// Stores are lost when it unrolls a loop nest in which a later iteration reads what an earlier
// one stored, as a factorization or a triangular solve does. Loops that read back what they
// stored, which are the loops over tile elements and the sweeps of eig3(), therefore carry a
// pragma that keeps them loops. WP_NO_UNROLL is the same pragma for the loops of generated code
// and of macros, where a pragma line cannot go.
//
// A function that is not inlined sees stale contents of an array that its caller wrote in a
// loop, when the array reaches it by reference or as a by-value argument too large for
// registers. The functions of this file are therefore always inlined, through the pragma below,
// and code generation does the same for the generated functions that take or return a value of
// many components. WP_NOINLINE expands to nothing so that a hint to keep a function out of line
// cannot conflict with that.
//
// Reads with a constant index miss what a loop stored in an array of more than 32 elements, so
// code generation rejects vectors and matrices of that size. Tiles are larger, and are accessed
// through the loops of this file.
//
// A read with a variable index misses what a copy stored in an array that was filled with zeros
// before, in some large kernels. The default constructors of vec_t and mat_t are therefore
// defaulted: vec_t() is still zero, while a variable that generated code declares and assigns
// later is not filled first.
#define WP_NO_UNROLL _Pragma("clang loop unroll(disable)")
#define WP_NOINLINE
#define WP_FORCEINLINE inline __attribute__((always_inline))

// Metal kernels cannot print, so wp.printf() compiles to nothing.
#define printf(...)

#define builtin_tid1d() wp::tid(_idx, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, _idx, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, _idx, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, _idx, dim)

// The number of threads in a block, which code generation defines for a module whose blocks
// have more than one. See the tile section.
#ifndef WP_TILE_BLOCK_DIM
#define WP_TILE_BLOCK_DIM 1
#endif
#define builtin_block_dim() wp::block_dim()

// Native snippets are compiled as they are written, so these stand in for what the snippets of
// portable code use: the function attribute, the barrier between the threads of a block, after
// which each sees what the others stored in arrays, and the 64-bit bit scans.
// They use C-style casts because generated code redefines int() and float().
#define CUDA_CALLABLE
#if WP_TILE_BLOCK_DIM == 1
#define WP_TILE_SYNC()
#else
#define WP_TILE_SYNC() metal::threadgroup_barrier(metal::mem_flags::mem_device)
#endif
#define __builtin_ctzll(x) ((int)metal::ctz((ulong)(x)))
#define __builtin_clzll(x) ((int)metal::clz((ulong)(x)))

#pragma clang attribute push(__attribute__((always_inline)), apply_to = function)

// Keeps a * b + c two operations, as the compiler of CPU kernels does, so that sums of products
// such as dot() and cross() give the same bits on both devices.
#pragma STDC FP_CONTRACT OFF

namespace wp {

typedef int8_t int8;
typedef uint8_t uint8;
typedef int16_t int16;
typedef uint16_t uint16;
typedef int32_t int32;
typedef uint32_t uint32;
typedef int64_t int64;
typedef uint64_t uint64;
typedef float float32;

template <typename T> inline float cast_float(T x) { return (float)(x); }
template <typename T> inline int cast_int(T x) { return (int)(x); }

// ---------------------------------------------------------------------------------------------
// integer operations

#define WP_DECLARE_INT_OPS(T)                                                                    \
    inline T mul(T a, T b) { return a * b; }                                                     \
    inline T div(T a, T b) { return a / b; }                                                     \
    inline T add(T a, T b) { return a + b; }                                                     \
    inline T sub(T a, T b) { return a - b; }                                                     \
    inline T mod(T a, T b) { return a % b; }                                                     \
    inline T min(T a, T b) { return a < b ? a : b; }                                             \
    inline T max(T a, T b) { return a > b ? a : b; }                                             \
    inline T clamp(T x, T a, T b) { return min(max(a, x), b); }                                  \
    inline T nonzero(T x) { return x == T(0) ? T(0) : T(1); }                                    \
    inline T bit_and(T a, T b) { return a & b; }                                                 \
    inline T bit_or(T a, T b) { return a | b; }                                                  \
    inline T bit_xor(T a, T b) { return a ^ b; }                                                 \
    inline T lshift(T a, T b) { return a << b; }                                                 \
    inline T rshift(T a, T b) { return a >> b; }                                                 \
    inline T invert(T x) { return ~x; }

// C++ integer division truncates toward zero, so signed floor division rounds the quotient
// down when the remainder is nonzero and its sign differs from the divisor's.
#define WP_DECLARE_SIGNED_INT_OPS(T)                                                             \
    WP_DECLARE_INT_OPS(T)                                                                        \
    inline T abs(T x) { return x < T(0) ? T(-x) : x; }                                           \
    inline T sign(T x) { return x < T(0) ? T(-1) : T(1); }                                       \
    inline T step(T x) { return x < T(0) ? T(1) : T(0); }                                        \
    inline T floordiv(T a, T b)                                                                  \
    {                                                                                            \
        T q = a / b;                                                                             \
        T r = a % b;                                                                             \
        if (r != T(0) && ((r < T(0)) != (b < T(0))))                                             \
            q -= T(1);                                                                           \
        return q;                                                                                \
    }

#define WP_DECLARE_UNSIGNED_INT_OPS(T)                                                           \
    WP_DECLARE_INT_OPS(T)                                                                        \
    inline T abs(T x) { return x; }                                                              \
    inline T sign(T x) { return T(1); }                                                          \
    inline T step(T x) { return T(0); }                                                          \
    inline T floordiv(T a, T b) { return a / b; }

WP_DECLARE_SIGNED_INT_OPS(int8)
WP_DECLARE_SIGNED_INT_OPS(int16)
WP_DECLARE_SIGNED_INT_OPS(int32)
WP_DECLARE_SIGNED_INT_OPS(int64)
WP_DECLARE_UNSIGNED_INT_OPS(uint8)
WP_DECLARE_UNSIGNED_INT_OPS(uint16)
WP_DECLARE_UNSIGNED_INT_OPS(uint32)
WP_DECLARE_UNSIGNED_INT_OPS(uint64)

// ---------------------------------------------------------------------------------------------
// float32 operations

inline float mul(float a, float b) { return a * b; }
inline float div(float a, float b) { return a / b; }
inline float add(float a, float b) { return a + b; }
inline float sub(float a, float b) { return a - b; }
inline float mod(float a, float b) { return metal::fmod(a, b); }
inline float floordiv(float a, float b) { return metal::floor(a / b); }

// min, max, and clamp follow C fmin/fmax: a NaN operand is treated as missing.
inline float min(float a, float b) { return (a <= b) ? a : ((b == b) ? b : a); }
inline float max(float a, float b) { return (a >= b) ? a : ((b == b) ? b : a); }
inline float clamp(float x, float a, float b) { return min(max(a, x), b); }

inline float sign(float x) { return x < 0.0f ? -1.0f : 1.0f; }
inline float step(float x) { return x < 0.0f ? 1.0f : 0.0f; }
inline float nonzero(float x) { return x == 0.0f ? 0.0f : 1.0f; }

inline float abs(float x) { return metal::fabs(x); }
// The default sqrt() is up to 2 ulp off. This one is correctly rounded, as IEEE 754 requires.
inline float sqrt(float x) { return metal::precise::sqrt(x); }
inline float sin(float x) { return metal::sin(x); }
inline float cos(float x) { return metal::cos(x); }
inline float tan(float x) { return metal::tan(x); }
inline float asin(float x) { return metal::asin(min(max(x, -1.0f), 1.0f)); }
inline float acos(float x) { return metal::acos(min(max(x, -1.0f), 1.0f)); }
inline float atan(float x) { return metal::atan(x); }
inline float atan2(float y, float x) { return metal::atan2(y, x); }
inline float sinh(float x) { return metal::sinh(x); }
inline float cosh(float x) { return metal::cosh(x); }
inline float tanh(float x) { return metal::tanh(x); }
inline float exp(float x) { return metal::exp(x); }
inline float log(float x) { return metal::log(x); }
inline float log2(float x) { return metal::log2(x); }
inline float log10(float x) { return metal::log10(x); }
inline float pow(float a, float b) { return metal::pow(a, b); }
inline float degrees(float x) { return x * 57.29577951308232f; }
inline float radians(float x) { return x * 0.017453292519943295f; }

inline float round(float x) { return metal::round(x); }
inline float rint(float x) { return metal::rint(x); }
inline float trunc(float x) { return metal::trunc(x); }
inline float floor(float x) { return metal::floor(x); }
inline float ceil(float x) { return metal::ceil(x); }
inline float frac(float x) { return x - metal::trunc(x); }

inline bool isfinite(float x) { return metal::isfinite(x); }
inline bool isnan(float x) { return metal::isnan(x); }
inline bool isinf(float x) { return metal::isinf(x); }

inline float lerp(float a, float b, float t) { return a * (1.0f - t) + b * t; }
inline float smoothstep(float edge0, float edge1, float x)
{
    x = clamp((x - edge0) / (edge1 - edge0), 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

// ---------------------------------------------------------------------------------------------
// generic operations

template <typename C, typename T> inline T where(const thread C& cond, const thread T& a, const thread T& b)
{
    return (!!cond) ? a : b;
}
template <typename T> inline T copy(const thread T& src) { return src; }
template <typename T> inline void assign(thread T& dest, const thread T& src) { dest = src; }
template <typename T> inline T pos(const thread T& x) { return x; }
template <typename T> inline T neg(const thread T& x) { return T(0) - x; }
template <typename T> inline bool unot(const thread T& b) { return !b; }

// ---------------------------------------------------------------------------------------------
// vectors, matrices, and quaternions, laid out like vec_t, mat_t, and quat_t in the native headers
//
// Components are stored in arrays because the built-in Metal vector types are padded: a float3
// takes 16 bytes, but Warp arrays store a vec3 in 12. Methods can only be called on values in
// the thread address space, so code that reaches into array elements uses the members directly.

template <unsigned Length, typename Type> struct initializer_array {
    const Type storage[Length < 1 ? 1 : Length];

    inline Type operator[](unsigned i) const { return storage[i]; }
};

template <unsigned Length, typename Type> struct vec_t {
    Type c[Length < 1 ? 1 : Length];

    // Defaulted, so that a variable that is only declared is not filled with zeros: see the top.
    vec_t() = default;

    inline vec_t(Type s)
    {
        for (unsigned i = 0; i < Length; ++i)
            c[i] = s;
    }

    template <typename OtherType> inline explicit vec_t(const thread vec_t<Length, OtherType>& other)
    {
        for (unsigned i = 0; i < Length; ++i)
            c[i] = static_cast<Type>(other[i]);
    }

    inline vec_t(Type x, Type y)
    {
        c[0] = x;
        c[1] = y;
    }

    inline vec_t(Type x, Type y, Type z)
    {
        c[0] = x;
        c[1] = y;
        c[2] = z;
    }

    inline vec_t(Type x, Type y, Type z, Type w)
    {
        c[0] = x;
        c[1] = y;
        c[2] = z;
        c[3] = w;
    }

    inline vec_t(const thread initializer_array<Length, Type>& l)
    {
        for (unsigned i = 0; i < Length; ++i)
            c[i] = l[i];
    }

    // screw vector constructor for spatial vectors
    inline vec_t(vec_t<3, Type> w, vec_t<3, Type> v)
    {
        c[0] = w[0];
        c[1] = w[1];
        c[2] = w[2];
        c[3] = v[0];
        c[4] = v[1];
        c[5] = v[2];
    }

    inline Type operator[](int index) const { return c[index]; }
    inline thread Type& operator[](int index) { return c[index]; }
};

template <unsigned Length, typename Type> inline bool operator==(vec_t<Length, Type> a, vec_t<Length, Type> b)
{
    for (unsigned i = 0; i < Length; ++i)
        if (a[i] != b[i])
            return false;
    return true;
}

// Applies a scalar function to every component, or to every pair of components.
#define WP_VEC_UNARY(name)                                                                       \
    template <unsigned Length, typename Type> inline vec_t<Length, Type> name(vec_t<Length, Type> a) \
    {                                                                                            \
        vec_t<Length, Type> ret{};                                                                 \
        for (unsigned i = 0; i < Length; ++i)                                                    \
            ret[i] = name(a[i]);                                                                 \
        return ret;                                                                              \
    }

#define WP_VEC_BINARY(name, scalar_name)                                                         \
    template <unsigned Length, typename Type>                                                    \
    inline vec_t<Length, Type> name(vec_t<Length, Type> a, vec_t<Length, Type> b)                \
    {                                                                                            \
        vec_t<Length, Type> ret{};                                                                 \
        for (unsigned i = 0; i < Length; ++i)                                                    \
            ret[i] = scalar_name(a[i], b[i]);                                                    \
        return ret;                                                                              \
    }

WP_VEC_UNARY(neg)
WP_VEC_UNARY(abs)
WP_VEC_UNARY(sign)
WP_VEC_UNARY(invert)
WP_VEC_BINARY(add, add)
WP_VEC_BINARY(sub, sub)
WP_VEC_BINARY(mod, mod)
WP_VEC_BINARY(cw_mul, mul)
WP_VEC_BINARY(cw_div, div)
WP_VEC_BINARY(min, min)
WP_VEC_BINARY(max, max)
WP_VEC_BINARY(bit_and, bit_and)
WP_VEC_BINARY(bit_or, bit_or)
WP_VEC_BINARY(bit_xor, bit_xor)
WP_VEC_BINARY(lshift, lshift)
WP_VEC_BINARY(rshift, rshift)

template <unsigned Length, typename Type> inline vec_t<Length, Type> mul(vec_t<Length, Type> a, Type s)
{
    vec_t<Length, Type> ret {};
    for (unsigned i = 0; i < Length; ++i)
        ret[i] = a[i] * s;
    return ret;
}

template <unsigned Length, typename Type> inline vec_t<Length, Type> mul(Type s, vec_t<Length, Type> a)
{
    return mul(a, s);
}

template <unsigned Length, typename Type> inline vec_t<Length, Type> div(vec_t<Length, Type> a, Type s)
{
    vec_t<Length, Type> ret {};
    for (unsigned i = 0; i < Length; ++i)
        ret[i] = a[i] / s;
    return ret;
}

template <unsigned Length, typename Type> inline vec_t<Length, Type> div(Type s, vec_t<Length, Type> a)
{
    vec_t<Length, Type> ret {};
    for (unsigned i = 0; i < Length; ++i)
        ret[i] = s / a[i];
    return ret;
}

template <unsigned Length, typename Type> inline Type dot(vec_t<Length, Type> a, vec_t<Length, Type> b)
{
    Type ret(0);
    for (unsigned i = 0; i < Length; ++i)
        ret += a[i] * b[i];
    return ret;
}

template <unsigned Length, typename Type> inline Type length_sq(vec_t<Length, Type> a) { return dot(a, a); }

template <unsigned Length, typename Type> inline Type length(vec_t<Length, Type> a)
{
    return Type(sqrt(float(length_sq(a))));
}

// A zero vector normalizes to zero.
template <unsigned Length, typename Type> inline vec_t<Length, Type> normalize(vec_t<Length, Type> a)
{
    Type l = length(a);
    vec_t<Length, Type> ret {};
    if (l > Type(0)) {
        for (unsigned i = 0; i < Length; ++i)
            ret[i] = a[i] / l;
    }
    return ret;
}

template <typename Type> inline vec_t<3, Type> cross(vec_t<3, Type> a, vec_t<3, Type> b)
{
    return vec_t<3, Type>(
        Type(a[1] * b[2] - a[2] * b[1]), Type(a[2] * b[0] - a[0] * b[2]), Type(a[0] * b[1] - a[1] * b[0])
    );
}

template <unsigned Length, typename Type> inline Type min(vec_t<Length, Type> v)
{
    Type ret = v[0];
    for (unsigned i = 1; i < Length; ++i)
        if (v[i] < ret)
            ret = v[i];
    return ret;
}

template <unsigned Length, typename Type> inline Type max(vec_t<Length, Type> v)
{
    Type ret = v[0];
    for (unsigned i = 1; i < Length; ++i)
        if (v[i] > ret)
            ret = v[i];
    return ret;
}

template <unsigned Length, typename Type> inline bool isfinite(vec_t<Length, Type> x)
{
    for (unsigned i = 0; i < Length; ++i)
        if (!isfinite(x[i]))
            return false;
    return true;
}

template <unsigned Length, typename Type>
inline vec_t<Length, Type> lerp(vec_t<Length, Type> a, vec_t<Length, Type> b, Type t)
{
    return add(mul(a, Type(1) - t), mul(b, t));
}

// Negative component indices count from the end.
template <unsigned Length, typename Type> inline int component_index(const thread vec_t<Length, Type>& v, int idx)
{
    return idx < 0 ? idx + int(Length) : idx;
}

template <unsigned Length, typename Type> inline Type extract(const thread vec_t<Length, Type>& a, int idx)
{
    return a.c[component_index(a, idx)];
}

template <unsigned Length, typename Type> inline thread Type* index(thread vec_t<Length, Type>& v, int idx)
{
    return &v.c[component_index(v, idx)];
}

template <unsigned Length, typename Type> inline void assign_inplace(thread vec_t<Length, Type>& v, int idx, Type value)
{
    v.c[component_index(v, idx)] = value;
}

template <unsigned Length, typename Type> inline void add_inplace(thread vec_t<Length, Type>& v, int idx, Type value)
{
    v.c[component_index(v, idx)] += value;
}

template <unsigned Length, typename Type> inline void sub_inplace(thread vec_t<Length, Type>& v, int idx, Type value)
{
    v.c[component_index(v, idx)] -= value;
}

// spatial vectors hold an angular part followed by a linear part
template <typename Type> inline vec_t<3, Type> spatial_top(vec_t<6, Type> a)
{
    return vec_t<3, Type>(a[0], a[1], a[2]);
}
template <typename Type> inline vec_t<3, Type> spatial_bottom(vec_t<6, Type> a)
{
    return vec_t<3, Type>(a[3], a[4], a[5]);
}

template <unsigned Rows, unsigned Cols, typename Type> struct mat_t {
    Type data[Rows < 1 ? 1 : Rows][Cols < 1 ? 1 : Cols];

    // Defaulted for the same reason as that of vec_t.
    mat_t() = default;

    inline mat_t(Type s)
    {
        for (unsigned i = 0; i < Rows; ++i)
            for (unsigned j = 0; j < Cols; ++j)
                data[i][j] = s;
    }

    template <typename OtherType> inline explicit mat_t(const thread mat_t<Rows, Cols, OtherType>& other)
    {
        for (unsigned i = 0; i < Rows; ++i)
            for (unsigned j = 0; j < Cols; ++j)
                data[i][j] = static_cast<Type>(other.data[i][j]);
    }

    // from columns
    inline mat_t(vec_t<2, Type> c0, vec_t<2, Type> c1)
    {
        set_col(0, c0);
        set_col(1, c1);
    }

    inline mat_t(vec_t<3, Type> c0, vec_t<3, Type> c1, vec_t<3, Type> c2)
    {
        set_col(0, c0);
        set_col(1, c1);
        set_col(2, c2);
    }

    inline mat_t(vec_t<4, Type> c0, vec_t<4, Type> c1, vec_t<4, Type> c2, vec_t<4, Type> c3)
    {
        set_col(0, c0);
        set_col(1, c1);
        set_col(2, c2);
        set_col(3, c3);
    }

    // from components in row-major order
    inline mat_t(Type m00, Type m01, Type m10, Type m11)
    {
        data[0][0] = m00;
        data[0][1] = m01;
        data[1][0] = m10;
        data[1][1] = m11;
    }

    inline mat_t(Type m00, Type m01, Type m02, Type m10, Type m11, Type m12, Type m20, Type m21, Type m22)
    {
        data[0][0] = m00;
        data[0][1] = m01;
        data[0][2] = m02;
        data[1][0] = m10;
        data[1][1] = m11;
        data[1][2] = m12;
        data[2][0] = m20;
        data[2][1] = m21;
        data[2][2] = m22;
    }

    inline mat_t(
        Type m00,
        Type m01,
        Type m02,
        Type m03,
        Type m10,
        Type m11,
        Type m12,
        Type m13,
        Type m20,
        Type m21,
        Type m22,
        Type m23,
        Type m30,
        Type m31,
        Type m32,
        Type m33
    )
    {
        data[0][0] = m00;
        data[0][1] = m01;
        data[0][2] = m02;
        data[0][3] = m03;
        data[1][0] = m10;
        data[1][1] = m11;
        data[1][2] = m12;
        data[1][3] = m13;
        data[2][0] = m20;
        data[2][1] = m21;
        data[2][2] = m22;
        data[2][3] = m23;
        data[3][0] = m30;
        data[3][1] = m31;
        data[3][2] = m32;
        data[3][3] = m33;
    }

    inline mat_t(const thread initializer_array<Rows * Cols, Type>& l)
    {
        for (unsigned i = 0; i < Rows; ++i)
            for (unsigned j = 0; j < Cols; ++j)
                data[i][j] = l[i * Cols + j];
    }

    inline mat_t(const thread initializer_array<Cols, vec_t<Rows, Type>>& l)
    {
        for (unsigned j = 0; j < Cols; ++j)
            for (unsigned i = 0; i < Rows; ++i)
                data[i][j] = l[j][i];
    }

    inline vec_t<Cols, Type> get_row(int index) const
    {
        vec_t<Cols, Type> ret {};
        for (unsigned j = 0; j < Cols; ++j)
            ret[j] = data[index][j];
        return ret;
    }

    inline void set_row(int index, vec_t<Cols, Type> v)
    {
        for (unsigned j = 0; j < Cols; ++j)
            data[index][j] = v[j];
    }

    inline vec_t<Rows, Type> get_col(int index) const
    {
        vec_t<Rows, Type> ret {};
        for (unsigned i = 0; i < Rows; ++i)
            ret[i] = data[i][index];
        return ret;
    }

    inline void set_col(int index, vec_t<Rows, Type> v)
    {
        for (unsigned i = 0; i < Rows; ++i)
            data[i][index] = v[i];
    }
};

#define WP_MAT template <unsigned Rows, unsigned Cols, typename Type> inline
#define WP_MAT_T mat_t<Rows, Cols, Type>

WP_MAT bool operator==(WP_MAT_T a, WP_MAT_T b)
{
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            if (a.data[i][j] != b.data[i][j])
                return false;
    return true;
}

#define WP_MAT_BINARY(name, scalar_name)                                                         \
    WP_MAT WP_MAT_T name(WP_MAT_T a, WP_MAT_T b)                                                 \
    {                                                                                            \
        WP_MAT_T ret{};                                                                            \
        for (unsigned i = 0; i < Rows; ++i)                                                      \
            for (unsigned j = 0; j < Cols; ++j)                                                  \
                ret.data[i][j] = scalar_name(a.data[i][j], b.data[i][j]);                        \
        return ret;                                                                              \
    }

WP_MAT_BINARY(add, add)
WP_MAT_BINARY(sub, sub)
WP_MAT_BINARY(cw_mul, mul)
WP_MAT_BINARY(cw_div, div)

WP_MAT WP_MAT_T neg(WP_MAT_T a)
{
    WP_MAT_T ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = -a.data[i][j];
    return ret;
}

WP_MAT WP_MAT_T mul(WP_MAT_T a, Type s)
{
    WP_MAT_T ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = a.data[i][j] * s;
    return ret;
}

WP_MAT WP_MAT_T mul(Type s, WP_MAT_T a) { return mul(a, s); }

WP_MAT WP_MAT_T div(WP_MAT_T a, Type s)
{
    WP_MAT_T ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = a.data[i][j] / s;
    return ret;
}

// The products accumulate one column at a time, which is the order the native headers use.
WP_MAT vec_t<Rows, Type> mul(WP_MAT_T a, vec_t<Cols, Type> b)
{
    vec_t<Rows, Type> ret = mul(a.get_col(0), b[0]);
    for (unsigned j = 1; j < Cols; ++j)
        ret = add(ret, mul(a.get_col(j), b[j]));
    return ret;
}

WP_MAT vec_t<Cols, Type> mul(vec_t<Rows, Type> b, WP_MAT_T a)
{
    vec_t<Cols, Type> ret = mul(a.get_row(0), b[0]);
    for (unsigned i = 1; i < Rows; ++i)
        ret = add(ret, mul(a.get_row(i), b[i]));
    return ret;
}

// The native matrix product fuses each multiply-add for floats, so this does too.
template <typename T> inline T muladd(T a, T b, T c) { return c + a * b; }
inline float muladd(float a, float b, float c) { return metal::fma(a, b, c); }

template <unsigned Rows, unsigned Cols, unsigned ColsOut, typename Type>
inline mat_t<Rows, ColsOut, Type> mul(mat_t<Rows, Cols, Type> a, mat_t<Cols, ColsOut, Type> b)
{
    mat_t<Rows, ColsOut, Type> ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < ColsOut; ++j) {
            Type sum(0);
            for (unsigned k = 0; k < Cols; ++k)
                sum = muladd(a.data[i][k], b.data[k][j], sum);
            ret.data[i][j] = sum;
        }
    return ret;
}

WP_MAT mat_t<Cols, Rows, Type> transpose(WP_MAT_T a)
{
    mat_t<Cols, Rows, Type> ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[j][i] = a.data[i][j];
    return ret;
}

WP_MAT WP_MAT_T outer(vec_t<Rows, Type> a, vec_t<Cols, Type> b)
{
    WP_MAT_T ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = a[i] * b[j];
    return ret;
}

template <unsigned Rows, typename Type> inline mat_t<Rows, Rows, Type> diag(vec_t<Rows, Type> d)
{
    mat_t<Rows, Rows, Type> ret {};
    for (unsigned i = 0; i < Rows; ++i)
        ret.data[i][i] = d[i];
    return ret;
}

template <unsigned Rows, typename Type> inline vec_t<Rows, Type> get_diag(mat_t<Rows, Rows, Type> m)
{
    vec_t<Rows, Type> ret {};
    for (unsigned i = 0; i < Rows; ++i)
        ret[i] = m.data[i][i];
    return ret;
}

template <unsigned Rows, typename Type> inline mat_t<Rows, Rows, Type> identity()
{
    mat_t<Rows, Rows, Type> ret {};
    for (unsigned i = 0; i < Rows; ++i)
        ret.data[i][i] = Type(1);
    return ret;
}

template <unsigned Rows, typename Type> inline Type trace(mat_t<Rows, Rows, Type> m)
{
    Type ret = m.data[0][0];
    for (unsigned i = 1; i < Rows; ++i)
        ret += m.data[i][i];
    return ret;
}

template <typename Type> inline mat_t<3, 3, Type> skew(vec_t<3, Type> a)
{
    return mat_t<3, 3, Type>(Type(0), -a[2], a[1], a[2], Type(0), -a[0], -a[1], a[0], Type(0));
}

template <typename Type> inline mat_t<2, 2, Type> matrix_from_cols(vec_t<2, Type> c0, vec_t<2, Type> c1)
{
    return mat_t<2, 2, Type>(c0, c1);
}

template <typename Type>
inline mat_t<3, 3, Type> matrix_from_cols(vec_t<3, Type> c0, vec_t<3, Type> c1, vec_t<3, Type> c2)
{
    return mat_t<3, 3, Type>(c0, c1, c2);
}

template <typename Type> inline mat_t<2, 2, Type> matrix_from_rows(vec_t<2, Type> r0, vec_t<2, Type> r1)
{
    return transpose(mat_t<2, 2, Type>(r0, r1));
}

template <typename Type>
inline mat_t<3, 3, Type> matrix_from_rows(vec_t<3, Type> r0, vec_t<3, Type> r1, vec_t<3, Type> r2)
{
    return transpose(mat_t<3, 3, Type>(r0, r1, r2));
}

template <typename Type> inline Type determinant(mat_t<2, 2, Type> m)
{
    return m.data[0][0] * m.data[1][1] - m.data[1][0] * m.data[0][1];
}

template <typename Type> inline Type determinant(mat_t<3, 3, Type> m)
{
    return dot(m.get_row(0), cross(m.get_row(1), m.get_row(2)));
}

// Negative row and column indices count from the end.
WP_MAT int row_index(const thread WP_MAT_T& m, int row) { return row < 0 ? row + int(Rows) : row; }
WP_MAT int col_index(const thread WP_MAT_T& m, int col) { return col < 0 ? col + int(Cols) : col; }

WP_MAT vec_t<Cols, Type> extract(const thread WP_MAT_T& m, int row) { return m.get_row(row_index(m, row)); }

WP_MAT Type extract(const thread WP_MAT_T& m, int row, int col) { return m.data[row_index(m, row)][col_index(m, col)]; }

WP_MAT thread Type* index(thread WP_MAT_T& m, int row, int col)
{
    return &m.data[row_index(m, row)][col_index(m, col)];
}

WP_MAT void assign_inplace(thread WP_MAT_T& m, int row, int col, Type value)
{
    m.data[row_index(m, row)][col_index(m, col)] = value;
}

WP_MAT void assign_inplace(thread WP_MAT_T& m, int row, vec_t<Cols, Type> value)
{
    m.set_row(row_index(m, row), value);
}

WP_MAT void add_inplace(thread WP_MAT_T& m, int row, int col, Type value)
{
    m.data[row_index(m, row)][col_index(m, col)] += value;
}

WP_MAT void add_inplace(thread WP_MAT_T& m, int row, vec_t<Cols, Type> value)
{
    row = row_index(m, row);
    m.set_row(row, add(m.get_row(row), value));
}

WP_MAT void sub_inplace(thread WP_MAT_T& m, int row, int col, Type value)
{
    m.data[row_index(m, row)][col_index(m, col)] -= value;
}

WP_MAT void sub_inplace(thread WP_MAT_T& m, int row, vec_t<Cols, Type> value)
{
    row = row_index(m, row);
    m.set_row(row, sub(m.get_row(row), value));
}

// A slice with resolved bounds, as code generation passes it.
struct slice_t {
    int start;
    int stop;
    int step;

    inline slice_t()
        : start(0)
        , stop(0)
        , step(1)
    {
    }

    inline slice_t(int start, int stop, int step)
        : start(start)
        , stop(stop)
        , step(step)
    {
    }
};

inline bool slice_contains(slice_t slice, int i) { return slice.step < 0 ? i > slice.stop : i < slice.stop; }

template <unsigned SliceLength, unsigned Length, typename Type>
inline vec_t<SliceLength, Type> extract(const thread vec_t<Length, Type>& a, slice_t slice)
{
    vec_t<SliceLength, Type> ret {};
    int ii = 0;
    for (int i = slice.start; slice_contains(slice, i); i += slice.step)
        ret.c[ii++] = a.c[i];
    return ret;
}

template <unsigned RowSliceLength, unsigned Rows, unsigned Cols, typename Type>
inline vec_t<RowSliceLength, Type> extract(const thread WP_MAT_T& m, slice_t row_slice, int col)
{
    col = col_index(m, col);
    vec_t<RowSliceLength, Type> ret {};
    int ii = 0;
    for (int i = row_slice.start; slice_contains(row_slice, i); i += row_slice.step)
        ret.c[ii++] = m.data[i][col];
    return ret;
}

template <unsigned ColSliceLength, unsigned Rows, unsigned Cols, typename Type>
inline vec_t<ColSliceLength, Type> extract(const thread WP_MAT_T& m, int row, slice_t col_slice)
{
    row = row_index(m, row);
    vec_t<ColSliceLength, Type> ret {};
    int ii = 0;
    for (int j = col_slice.start; slice_contains(col_slice, j); j += col_slice.step)
        ret.c[ii++] = m.data[row][j];
    return ret;
}

template <typename Type> struct quat_t {
    // imaginary part
    Type x;
    Type y;
    Type z;
    // real part
    Type w;

    inline quat_t(Type x = Type(0), Type y = Type(0), Type z = Type(0), Type w = Type(0))
        : x(x)
        , y(y)
        , z(z)
        , w(w)
    {
    }

    explicit inline quat_t(vec_t<3, Type> v, Type w = Type(0))
        : x(v[0])
        , y(v[1])
        , z(v[2])
        , w(w)
    {
    }

    template <typename OtherType> explicit inline quat_t(const thread quat_t<OtherType>& other)
    {
        x = static_cast<Type>(other.x);
        y = static_cast<Type>(other.y);
        z = static_cast<Type>(other.z);
        w = static_cast<Type>(other.w);
    }

    inline quat_t(const thread initializer_array<4, Type>& l)
    {
        x = l[0];
        y = l[1];
        z = l[2];
        w = l[3];
    }

    inline Type operator[](int index) const { return index == 0 ? x : (index == 1 ? y : (index == 2 ? z : w)); }
};

template <typename Type> inline bool operator==(quat_t<Type> a, quat_t<Type> b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
}

template <typename Type> inline quat_t<Type> add(quat_t<Type> a, quat_t<Type> b)
{
    return quat_t<Type>(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

template <typename Type> inline quat_t<Type> sub(quat_t<Type> a, quat_t<Type> b)
{
    return quat_t<Type>(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

template <typename Type> inline quat_t<Type> neg(quat_t<Type> a) { return quat_t<Type>(-a.x, -a.y, -a.z, -a.w); }

template <typename Type> inline quat_t<Type> mul(quat_t<Type> a, quat_t<Type> b)
{
    return quat_t<Type>(
        a.w * b.x + b.w * a.x + a.y * b.z - b.y * a.z, a.w * b.y + b.w * a.y + a.z * b.x - b.z * a.x,
        a.w * b.z + b.w * a.z + a.x * b.y - b.x * a.y, a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z
    );
}

template <typename Type> inline quat_t<Type> mul(quat_t<Type> a, Type s)
{
    return quat_t<Type>(a.x * s, a.y * s, a.z * s, a.w * s);
}

template <typename Type> inline quat_t<Type> mul(Type s, quat_t<Type> a) { return mul(a, s); }

template <typename Type> inline quat_t<Type> div(quat_t<Type> a, Type s)
{
    return quat_t<Type>(a.x / s, a.y / s, a.z / s, a.w / s);
}

template <typename Type> inline Type dot(quat_t<Type> a, quat_t<Type> b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

template <typename Type> inline Type length_sq(quat_t<Type> a) { return dot(a, a); }
template <typename Type> inline Type length(quat_t<Type> a) { return Type(sqrt(float(dot(a, a)))); }

// A zero quaternion normalizes to the identity.
template <typename Type> inline quat_t<Type> normalize(quat_t<Type> q)
{
    Type l = length(q);
    if (l > Type(0)) {
        Type inv_l = Type(1) / l;
        return quat_t<Type>(q.x * inv_l, q.y * inv_l, q.z * inv_l, q.w * inv_l);
    }
    return quat_t<Type>(Type(0), Type(0), Type(0), Type(1));
}

template <typename Type> inline quat_t<Type> quat_identity()
{
    return quat_t<Type>(Type(0), Type(0), Type(0), Type(1));
}
template <typename Type> inline quat_t<Type> quat_inverse(quat_t<Type> q)
{
    return quat_t<Type>(-q.x, -q.y, -q.z, q.w);
}

template <typename Type> inline vec_t<3, Type> quat_rotate(quat_t<Type> q, vec_t<3, Type> x)
{
    Type c = (Type(2) * q.w * q.w - Type(1));
    Type d = Type(2) * (q.x * x[0] + q.y * x[1] + q.z * x[2]);
    return vec_t<3, Type>(
        x[0] * c + q.x * d + (q.y * x[2] - q.z * x[1]) * q.w * Type(2),
        x[1] * c + q.y * d + (q.z * x[0] - q.x * x[2]) * q.w * Type(2),
        x[2] * c + q.z * d + (q.x * x[1] - q.y * x[0]) * q.w * Type(2)
    );
}

template <typename Type> inline vec_t<3, Type> quat_rotate_inv(quat_t<Type> q, vec_t<3, Type> x)
{
    Type c = (Type(2) * q.w * q.w - Type(1));
    Type d = Type(2) * (q.x * x[0] + q.y * x[1] + q.z * x[2]);
    return vec_t<3, Type>(
        x[0] * c + q.x * d - (q.y * x[2] - q.z * x[1]) * q.w * Type(2),
        x[1] * c + q.y * d - (q.z * x[0] - q.x * x[2]) * q.w * Type(2),
        x[2] * c + q.z * d - (q.x * x[1] - q.y * x[0]) * q.w * Type(2)
    );
}

template <typename Type> inline mat_t<3, 3, Type> quat_to_matrix(quat_t<Type> q)
{
    return mat_t<3, 3, Type>(
        quat_rotate(q, vec_t<3, Type>(Type(1), Type(0), Type(0))),
        quat_rotate(q, vec_t<3, Type>(Type(0), Type(1), Type(0))),
        quat_rotate(q, vec_t<3, Type>(Type(0), Type(0), Type(1)))
    );
}

template <typename Type> inline quat_t<Type> quat_from_axis_angle(vec_t<3, Type> axis, Type angle)
{
    Type half_angle = angle * Type(0.5);
    vec_t<3, Type> v = mul(axis, Type(sin(half_angle)));
    return quat_t<Type>(v[0], v[1], v[2], Type(cos(half_angle)));
}

template <typename Type> inline Type extract(const thread quat_t<Type>& a, int idx)
{
    return a[idx < 0 ? idx + 4 : idx];
}

template <typename Type> inline void assign_inplace(thread quat_t<Type>& q, int idx, Type value)
{
    idx = idx < 0 ? idx + 4 : idx;
    if (idx == 0)
        q.x = value;
    else if (idx == 1)
        q.y = value;
    else if (idx == 2)
        q.z = value;
    else
        q.w = value;
}

// ---------------------------------------------------------------------------------------------
// eigendecomposition of a symmetric 3x3 matrix by Jacobi rotations, following svd.h

template <typename Type>
inline void approximate_givens_quaternion(Type a11, Type a12, Type a22, thread Type& ch, thread Type& sh)
{
    const Type gamma = Type(5.82842712474619);  // sqrt(8) + 3
    const Type cstar = Type(0.9238795325112867);  // cos(pi / 8)
    const Type sstar = Type(0.3826834323650898);  // sin(pi / 8)

    ch = Type(2) * (a11 - a22);
    sh = a12;
    bool b = gamma * sh * sh < ch * ch;
    Type w = Type(1) / sqrt(ch * ch + sh * sh);
    ch = b ? w * ch : cstar;
    sh = b ? w * sh : sstar;
}

// Applies one rotation to the symmetric matrix and to the quaternion qv that accumulates them,
// then cycles the matrix so that the next call works on the next pair of axes.
template <typename Type>
inline void jacobi_conjugation(
    int x,
    int y,
    int z,
    thread Type& s11,
    thread Type& s21,
    thread Type& s22,
    thread Type& s31,
    thread Type& s32,
    thread Type& s33,
    thread Type* qv
)
{
    Type ch, sh;
    approximate_givens_quaternion(s11, s21, s22, ch, sh);

    Type scale = ch * ch + sh * sh;
    Type a = (ch * ch - sh * sh) / scale;
    Type b = (Type(2) * sh * ch) / scale;

    Type t11 = s11;
    Type t21 = s21;
    Type t22 = s22;
    Type t31 = s31;
    Type t32 = s32;
    Type t33 = s33;

    // S = Q' * S * Q
    s11 = a * (a * t11 + b * t21) + b * (a * t21 + b * t22);
    s21 = a * (-b * t11 + a * t21) + b * (-b * t21 + a * t22);
    s22 = -b * (-b * t11 + a * t21) + a * (-b * t21 + a * t22);
    s31 = a * t31 + b * t32;
    s32 = -b * t31 + a * t32;
    s33 = t33;

    Type tmp[3];
    tmp[0] = qv[0] * sh;
    tmp[1] = qv[1] * sh;
    tmp[2] = qv[2] * sh;
    sh *= qv[3];

    qv[0] *= ch;
    qv[1] *= ch;
    qv[2] *= ch;
    qv[3] *= ch;

    qv[z] += sh;
    qv[3] -= tmp[z];
    qv[x] += tmp[y];
    qv[y] -= tmp[x];

    t11 = s22;
    t21 = s32;
    t22 = s33;
    t31 = s21;
    t32 = s31;
    t33 = s11;

    s11 = t11;
    s21 = t21;
    s22 = t22;
    s31 = t31;
    s32 = t32;
    s33 = t33;
}

// A 3x3 product whose sums are not fused, which is how svd.h forms its products.
template <typename Type> inline mat_t<3, 3, Type> mul_unfused(mat_t<3, 3, Type> a, mat_t<3, 3, Type> b)
{
    mat_t<3, 3, Type> ret {};
    for (unsigned i = 0; i < 3; ++i)
        for (unsigned j = 0; j < 3; ++j)
            ret.data[i][j] = a.data[i][0] * b.data[0][j] + a.data[i][1] * b.data[1][j] + a.data[i][2] * b.data[2][j];
    return ret;
}

template <typename Type>
inline void eig3(const thread mat_t<3, 3, Type>& A, thread mat_t<3, 3, Type>& Q, thread vec_t<3, Type>& d)
{
    Type s11 = A.data[0][0];
    Type s21 = A.data[1][0];
    Type s22 = A.data[1][1];
    Type s31 = A.data[2][0];
    Type s32 = A.data[2][1];
    Type s33 = A.data[2][2];

    // float32 matrices converge in four sweeps over the three pairs of axes
    Type qv[4] = { Type(0), Type(0), Type(0), Type(1) };
#pragma clang loop unroll(disable)
    for (int i = 0; i < 4; ++i) {
        jacobi_conjugation(0, 1, 2, s11, s21, s22, s31, s32, s33, qv);
        jacobi_conjugation(1, 2, 0, s11, s21, s22, s31, s32, s33, qv);
        jacobi_conjugation(2, 0, 1, s11, s21, s22, s31, s32, s33, qv);
    }

    Type x = qv[0];
    Type y = qv[1];
    Type z = qv[2];
    Type w = qv[3];
    Q = mat_t<3, 3, Type>(
        Type(1) - Type(2) * (y * y + z * z), Type(2) * (x * y - w * z), Type(2) * (x * z + w * y),
        Type(2) * (x * y + w * z), Type(1) - Type(2) * (x * x + z * z), Type(2) * (y * z - w * x),
        Type(2) * (x * z - w * y), Type(2) * (y * z + w * x), Type(1) - Type(2) * (x * x + y * y)
    );

    mat_t<3, 3, Type> u = mul_unfused(mul_unfused(transpose(Q), A), Q);
    d = vec_t<3, Type>(u.data[0][0], u.data[1][1], u.data[2][2]);
}

// ---------------------------------------------------------------------------------------------
// tuples, which carry the multiple return values of a function

template <typename... Types> struct tuple_t;

template <> struct tuple_t<> { };

template <typename Head, typename... Tail> struct tuple_t<Head, Tail...> {
    Head head;
    tuple_t<Tail...> tail;

    inline tuple_t() { }

    inline tuple_t(Head h, Tail... t)
        : head(h)
        , tail(t...)
    {
    }
};

template <typename... Args> inline tuple_t<Args...> tuple(Args... args) { return tuple_t<Args...>(args...); }

// ---------------------------------------------------------------------------------------------
// range iteration

struct range_t {
    int start;
    int end;
    int step;
    int i;
};

inline range_t range(int start, int end, int step)
{
    range_t r;
    r.start = start;
    r.end = end;
    r.step = step;
    r.i = start;
    return r;
}
inline range_t range(int start, int end) { return range(start, end, 1); }
inline range_t range(int end) { return range(0, end, 1); }

inline int iter_next(thread range_t& r)
{
    int iter = r.i;
    r.i += r.step;
    return iter;
}

inline bool iter_cmp(const thread range_t& r)
{
    if (r.step == 0)
        return false;
    return r.step > 0 ? r.i < r.end : r.i > r.end;
}

// ---------------------------------------------------------------------------------------------
// loop limit
//
// Nothing stops a kernel that does not end: it keeps the GPU from all other work, that of the
// window server included, until macOS restarts the machine. With wp.config.metal_loop_limit,
// code generation defines WP_LOOP_LIMIT and starts every loop of generated code with
// loop_limit(), which counts the iterations of a thread through all of its loops and generated
// functions. A thread that reaches the limit leaves every loop that it is in or enters, and
// reports its kernel in a word that the host reads once the kernels have run. The launch appends
// where that word is, and the number that stands for the kernel, to the kernel's arguments, as
// the last member of their struct.
#ifdef WP_LOOP_LIMIT
struct check_t {
    device metal::atomic_uint* word;
    uint code;
    uint loops;
};

inline bool loop_limit(thread check_t& check)
{
    if (check.loops > WP_LOOP_LIMIT)
        return true;
    if (++check.loops <= WP_LOOP_LIMIT)
        return false;

    // The first kernel to report stays in the word. A weak exchange may fail without another
    // thread having stored, hence the second try.
    uint expected = 0;
    if (!metal::atomic_compare_exchange_weak_explicit(
            check.word, &expected, check.code, metal::memory_order_relaxed, metal::memory_order_relaxed
        )
        && expected == 0)
        metal::atomic_compare_exchange_weak_explicit(
            check.word, &expected, check.code, metal::memory_order_relaxed, metal::memory_order_relaxed
        );
    return true;
}
#endif

// launch coordinates, laid out like launch_bounds_t in types.py

template <int N> struct launch_bounds_t {
    uint32_t shape[N];
    size_t size;
    size_t coord_mult;
};

struct launch_coord_t {
    int i;
    int j;
    int k;
    int l;
};

// unravels a linear thread index to the corresponding launch grid coord (up to 4d)
template <int N> inline launch_coord_t launch_coord(size_t linear, const thread launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = { 0, 0, 0, 0 };

    if (bounds.coord_mult > 1)
        linear /= bounds.coord_mult;

    if constexpr (N > 3) {
        coord.l = linear % bounds.shape[3];
        linear /= bounds.shape[3];
    }

    if constexpr (N > 2) {
        coord.k = linear % bounds.shape[2];
        linear /= bounds.shape[2];
    }

    if constexpr (N > 1) {
        coord.j = linear % bounds.shape[1];
        linear /= bounds.shape[1];
    }

    coord.i = int(linear);
    return coord;
}

template <int N> inline int tid(size_t index, const thread launch_bounds_t<N>& bounds)
{
    return launch_coord(index, bounds).i;
}

template <int N> inline void tid(thread int& i, thread int& j, size_t index, const thread launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    i = coord.i;
    j = coord.j;
}

template <int N>
inline void tid(thread int& i, thread int& j, thread int& k, size_t index, const thread launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    i = coord.i;
    j = coord.j;
    k = coord.k;
}

template <int N>
inline void
tid(thread int& i, thread int& j, thread int& k, thread int& l, size_t index, const thread launch_bounds_t<N>& bounds)
{
    launch_coord_t coord = launch_coord(index, bounds);
    i = coord.i;
    j = coord.j;
    k = coord.k;
    l = coord.l;
}

// ---------------------------------------------------------------------------------------------
// arrays, laid out like array_t in types.py

// An enumerator, because Metal only allows program-scope variables in the constant address space.
enum { ARRAY_MAX_DIMS = 4 };

struct shape_t {
    int dims[ARRAY_MAX_DIMS];
};

inline int extract(const thread shape_t& s, int i) { return s.dims[i]; }

// The data and grad fields hold GPU addresses, which the launch writes in place of the host
// addresses stored by Python.
template <typename T> struct array_t {
    device T* data;
    device T* grad;
    shape_t shape;
    int strides[ARRAY_MAX_DIMS];
    uint16_t ndim;
    uint16_t flags;
};

// where() overload for an array condition: selects a if the array is non-null
template <typename T1, typename T2>
inline T2 where(const thread array_t<T1>& arr, const thread T2& a, const thread T2& b)
{
    return arr.data ? a : b;
}

// Negative indices count from the end. Offsets are signed because strides can be negative.
template <typename T> inline int64_t byte_offset(const thread array_t<T>& arr, int dim, int i)
{
    if (i < 0)
        i += arr.shape.dims[dim];
    return int64_t(i) * int64_t(arr.strides[dim]);
}

template <typename T> inline device T* data_at_byte_offset(const thread array_t<T>& arr, int64_t offset)
{
    return (device T*)((device char*)arr.data + offset);
}

template <typename T> inline device T* address(const thread array_t<T>& arr, int i)
{
    return data_at_byte_offset(arr, byte_offset(arr, 0, i));
}
template <typename T> inline device T* address(const thread array_t<T>& arr, int i, int j)
{
    return data_at_byte_offset(arr, byte_offset(arr, 0, i) + byte_offset(arr, 1, j));
}
template <typename T> inline device T* address(const thread array_t<T>& arr, int i, int j, int k)
{
    return data_at_byte_offset(arr, byte_offset(arr, 0, i) + byte_offset(arr, 1, j) + byte_offset(arr, 2, k));
}
template <typename T> inline device T* address(const thread array_t<T>& arr, int i, int j, int k, int l)
{
    return data_at_byte_offset(
        arr, byte_offset(arr, 0, i) + byte_offset(arr, 1, j) + byte_offset(arr, 2, k) + byte_offset(arr, 3, l)
    );
}

// Array elements are in device memory, while other references point at kernel locals.
template <typename T> inline T load(device T* address) { return *address; }
template <typename T, typename A> inline T load(device T* address, const thread A& source, int ndim)
{
    return *address;
}
template <typename T> inline void store(device T* address, T value) { *address = value; }
template <typename T> inline T load(thread T* address) { return *address; }
template <typename T> inline void store(thread T* address, T value) { *address = value; }

// ---------------------------------------------------------------------------------------------
// atomics
//
// Metal provides atomic arithmetic for 32-bit integers and floats only. It has no 64-bit
// atomics at all, so those element types cannot be supported, even through compare-and-swap.

#define WP_ATOMIC_UNSUPPORTED(name)                                                              \
    template <typename T> inline T name(device T* address, T value)                              \
    {                                                                                            \
        static_assert(sizeof(T) == 0, "wp." #name "() on Metal supports only int32, uint32, and float32 arrays"); \
        return value;                                                                            \
    }

WP_ATOMIC_UNSUPPORTED(atomic_add)
WP_ATOMIC_UNSUPPORTED(atomic_sub)
WP_ATOMIC_UNSUPPORTED(atomic_min)
WP_ATOMIC_UNSUPPORTED(atomic_max)
WP_ATOMIC_UNSUPPORTED(atomic_or)

#define WP_DECLARE_ATOMIC(name, T, op)                                                           \
    inline T name(device T* address, T value)                                                    \
    {                                                                                            \
        return metal::op((device metal::atomic<T>*)address, value, metal::memory_order_relaxed); \
    }

WP_DECLARE_ATOMIC(atomic_add, int32, atomic_fetch_add_explicit)
WP_DECLARE_ATOMIC(atomic_sub, int32, atomic_fetch_sub_explicit)
WP_DECLARE_ATOMIC(atomic_min, int32, atomic_fetch_min_explicit)
WP_DECLARE_ATOMIC(atomic_max, int32, atomic_fetch_max_explicit)
WP_DECLARE_ATOMIC(atomic_add, uint32, atomic_fetch_add_explicit)
WP_DECLARE_ATOMIC(atomic_sub, uint32, atomic_fetch_sub_explicit)
WP_DECLARE_ATOMIC(atomic_min, uint32, atomic_fetch_min_explicit)
WP_DECLARE_ATOMIC(atomic_max, uint32, atomic_fetch_max_explicit)
WP_DECLARE_ATOMIC(atomic_add, float32, atomic_fetch_add_explicit)
WP_DECLARE_ATOMIC(atomic_sub, float32, atomic_fetch_sub_explicit)
WP_DECLARE_ATOMIC(atomic_or, int32, atomic_fetch_or_explicit)
WP_DECLARE_ATOMIC(atomic_or, uint32, atomic_fetch_or_explicit)

// Metal has no atomic float min/max, so emulate them with compare-and-swap on the bits.
// Stopping when the stored bits would not change keeps contention low once the extremum settles.
#define WP_DECLARE_ATOMIC_FLOAT_MINMAX(name, op)                                                 \
    inline float name(device float* address, float value)                                        \
    {                                                                                            \
        device metal::atomic_uint* bits = (device metal::atomic_uint*)address;                   \
        uint32_t old = metal::atomic_load_explicit(bits, metal::memory_order_relaxed);           \
        for (;;) {                                                                               \
            uint32_t desired = as_type<uint32_t>(op(as_type<float>(old), value));                \
            if (desired == old                                                                   \
                || metal::atomic_compare_exchange_weak_explicit(                                 \
                    bits, &old, desired, metal::memory_order_relaxed, metal::memory_order_relaxed \
                ))                                                                               \
                break;                                                                           \
        }                                                                                        \
        return as_type<float>(old);                                                              \
    }

WP_DECLARE_ATOMIC_FLOAT_MINMAX(atomic_min, min)
WP_DECLARE_ATOMIC_FLOAT_MINMAX(atomic_max, max)

// Array-level forms for one to four indices.
#define WP_PARAMS_1 int i
#define WP_PARAMS_2 int i, int j
#define WP_PARAMS_3 int i, int j, int k
#define WP_PARAMS_4 int i, int j, int k, int l
#define WP_ARGS_1 i
#define WP_ARGS_2 i, j
#define WP_ARGS_3 i, j, k
#define WP_ARGS_4 i, j, k, l

#define WP_DECLARE_ARRAY_OPS(params, args)                                                       \
    template <typename T> inline device T& index(const thread array_t<T>& arr, params)                  \
    {                                                                                            \
        return *address(arr, args);                                                              \
    }                                                                                            \
    template <typename T> inline void array_store(const thread array_t<T>& arr, params, T value)        \
    {                                                                                            \
        *address(arr, args) = value;                                                             \
    }                                                                                            \
    template <typename T> inline T atomic_add(const thread array_t<T>& arr, params, T value)            \
    {                                                                                            \
        return atomic_add(address(arr, args), value);                                            \
    }                                                                                            \
    template <typename T> inline T atomic_sub(const thread array_t<T>& arr, params, T value)            \
    {                                                                                            \
        return atomic_sub(address(arr, args), value);                                            \
    }                                                                                            \
    template <typename T> inline T atomic_min(const thread array_t<T>& arr, params, T value)            \
    {                                                                                            \
        return atomic_min(address(arr, args), value);                                            \
    }                                                                                            \
    template <typename T> inline T atomic_max(const thread array_t<T>& arr, params, T value)            \
    {                                                                                            \
        return atomic_max(address(arr, args), value);                                            \
    }                                                                                            \
    template <typename T> inline T atomic_or(const thread array_t<T>& arr, params, T value)             \
    {                                                                                            \
        return atomic_or(address(arr, args), value);                                             \
    }

WP_DECLARE_ARRAY_OPS(WP_PARAMS_1, WP_ARGS_1)
WP_DECLARE_ARRAY_OPS(WP_PARAMS_2, WP_ARGS_2)
WP_DECLARE_ARRAY_OPS(WP_PARAMS_3, WP_ARGS_3)
WP_DECLARE_ARRAY_OPS(WP_PARAMS_4, WP_ARGS_4)

// ---------------------------------------------------------------------------------------------
// references into array elements
//
// Methods cannot be called on values in device memory, so code generation turns the member
// accessors that it emits on element references into these functions.

template <unsigned Length, typename Type> inline device Type& component_ref(device vec_t<Length, Type>& v, int idx)
{
    return v.c[idx < 0 ? idx + int(Length) : idx];
}

template <typename Type> inline device Type& component_ref(device quat_t<Type>& q, int idx)
{
    idx = idx < 0 ? idx + 4 : idx;
    return idx == 0 ? q.x : (idx == 1 ? q.y : (idx == 2 ? q.z : q.w));
}

WP_MAT device Type& element_ref(device WP_MAT_T& m, int row, int col)
{
    return m.data[row < 0 ? row + int(Rows) : row][col < 0 ? col + int(Cols) : col];
}

// pointers to the components of a value that is itself reached through a pointer
template <unsigned Length, typename Type> inline thread Type* indexref(thread vec_t<Length, Type>* v, int idx)
{
    return &v->c[idx < 0 ? idx + int(Length) : idx];
}

template <unsigned Length, typename Type> inline device Type* indexref(device vec_t<Length, Type>* v, int idx)
{
    return &v->c[idx < 0 ? idx + int(Length) : idx];
}

WP_MAT thread Type* indexref(thread WP_MAT_T* m, int row, int col)
{
    return &m->data[row < 0 ? row + int(Rows) : row][col < 0 ? col + int(Cols) : col];
}

WP_MAT device Type* indexref(device WP_MAT_T* m, int row, int col)
{
    return &m->data[row < 0 ? row + int(Rows) : row][col < 0 ? col + int(Cols) : col];
}

// vectors and matrices accumulate one component at a time
template <unsigned Length, typename Type>
inline vec_t<Length, Type> atomic_add(device vec_t<Length, Type>* address, vec_t<Length, Type> value)
{
    vec_t<Length, Type> ret {};
    for (unsigned i = 0; i < Length; ++i)
        ret.c[i] = atomic_add(&address->c[i], value.c[i]);
    return ret;
}

template <unsigned Length, typename Type>
inline vec_t<Length, Type> atomic_sub(device vec_t<Length, Type>* address, vec_t<Length, Type> value)
{
    vec_t<Length, Type> ret {};
    for (unsigned i = 0; i < Length; ++i)
        ret.c[i] = atomic_sub(&address->c[i], value.c[i]);
    return ret;
}

WP_MAT WP_MAT_T atomic_add(device WP_MAT_T* address, WP_MAT_T value)
{
    WP_MAT_T ret {};
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = atomic_add(&address->data[i][j], value.data[i][j]);
    return ret;
}

// ---------------------------------------------------------------------------------------------
// array views

// Returns the sub-array that starts byte_offset into src and drops its first count dimensions.
template <typename T> inline array_t<T> view_at(const thread array_t<T>& src, int64_t offset, int count)
{
    array_t<T> out = src;
    out.flags = 0;
    out.data = data_at_byte_offset(src, offset);
    if (src.grad)
        out.grad = (device T*)((device char*)src.grad + offset);
    for (int dim = 0; dim < ARRAY_MAX_DIMS; ++dim) {
        bool kept = dim + count < ARRAY_MAX_DIMS;
        out.shape.dims[dim] = kept ? src.shape.dims[dim + count] : 0;
        out.strides[dim] = kept ? src.strides[dim + count] : 0;
    }
    out.ndim = src.ndim - count;
    return out;
}

template <typename T> inline array_t<T> view(const thread array_t<T>& src, int i)
{
    return view_at(src, byte_offset(src, 0, i), 1);
}
template <typename T> inline array_t<T> view(const thread array_t<T>& src, int i, int j)
{
    return view_at(src, byte_offset(src, 0, i) + byte_offset(src, 1, j), 2);
}
template <typename T> inline array_t<T> view(const thread array_t<T>& src, int i, int j, int k)
{
    return view_at(src, byte_offset(src, 0, i) + byte_offset(src, 1, j) + byte_offset(src, 2, k), 3);
}

// ---------------------------------------------------------------------------------------------
// tiles
//
// A block of threads works on a tile, and the launch sets how many threads a block has. A block
// of one thread, which a launch gets unless it asks for more, keeps a tile in an array local to
// that thread, and the tile operations are plain loops over its elements. In a larger block the
// threads cooperate on a tile as they do on CUDA, which the second half of this section
// implements for some of the operations. Tiles have one or two dimensions.
//
// tile_map, tile_unary_map, tile_binary_map, and tile_reduce take a function, which the native
// headers wrap in a lambda. Metal has no lambdas, so code generation writes those statements
// out as loops over tile_operand() and tile_set().

inline int block_dim() { return WP_TILE_BLOCK_DIM; }

template <unsigned... Dims> struct tile_shape_t;

template <unsigned D0> struct tile_shape_t<D0> {
    enum { N = 1, Size = D0 };
    static inline int dim(int i) { return D0; }
};

template <unsigned D0, unsigned D1> struct tile_shape_t<D0, D1> {
    enum { N = 2, Size = D0 * D1 };
    static inline int dim(int i) { return i == 0 ? D0 : D1; }
};

template <unsigned... Strides> struct tile_stride_t { };

// A layout maps the row-major index of an element to its place in the tile's storage. Views
// change the mapping without moving elements: a transposed view swaps the strides, and a
// broadcast view has a stride of zero along the repeated dimension.
template <typename Shape> struct tile_layout_register_t {
    typedef Shape shape_type;
    enum { Size = Shape::Size };
    static inline int offset(int linear) { return linear; }
};

template <typename Shape, typename Strides> struct tile_layout_strided_t;

template <unsigned D0, unsigned S0> struct tile_layout_strided_t<tile_shape_t<D0>, tile_stride_t<S0>> {
    typedef tile_shape_t<D0> shape_type;
    enum { Size = D0 };
    static inline int offset(int linear) { return linear * int(S0); }
};

template <unsigned D0, unsigned D1, unsigned S0, unsigned S1>
struct tile_layout_strided_t<tile_shape_t<D0, D1>, tile_stride_t<S0, S1>> {
    typedef tile_shape_t<D0, D1> shape_type;
    enum { Size = D0 * D1 };
    static inline int offset(int linear) { return (linear / int(D1)) * int(S0) + (linear % int(D1)) * int(S1); }
};

#define WP_TILE_MEMBERS(T, Layout)                                                               \
    typedef T value_type;                                                                        \
    typedef Layout layout_type;                                                                  \
    typedef typename Layout::shape_type shape_type;                                              \
    enum { Size = Layout::Size };

template <typename Tile> inline int tile_size(const thread Tile& t) { return Tile::Size; }

// Index of a Cholesky factor's element (row, col), which is stored transposed for an upper factor.
inline int tile_factor_index(bool upper, int n, int row, int col) { return upper ? col * n + row : row * n + col; }

#if WP_TILE_BLOCK_DIM == 1

// Assigning a tile of another kind copies its elements, and assigning a value fills the tile,
// which is how tile_zeros() and tile_ones() initialize one.
#define WP_TILE_ASSIGNMENT(T, Layout)                                                          \
    template <typename Other> inline void operator=(const thread Other& other)                   \
    {                                                                                            \
        WP_NO_UNROLL for (int i = 0; i < Size; ++i)                                              \
            data[Layout::offset(i)] = other.data[Other::layout_type::offset(i)];                 \
    }                                                                                            \
    inline void operator=(T value)                                                               \
    {                                                                                            \
        WP_NO_UNROLL for (int i = 0; i < Size; ++i)                                              \
            data[Layout::offset(i)] = value;                                                     \
    }

template <typename T, typename Layout> struct tile_register_t {
    WP_TILE_MEMBERS(T, Layout)
    T data[Layout::Size];
    WP_TILE_ASSIGNMENT(T, Layout)
};

template <typename T, typename Layout, bool Owner = true> struct tile_shared_t {
    WP_TILE_MEMBERS(T, Layout)
    T data[Layout::Size];
    WP_TILE_ASSIGNMENT(T, Layout)
};

// A tile that does not own its storage is a view on the elements of another tile.
template <typename T, typename Layout> struct tile_shared_t<T, Layout, false> {
    WP_TILE_MEMBERS(T, Layout)
    thread T* data;

    inline tile_shared_t()
        : data(nullptr)
    {
    }

    inline tile_shared_t(decltype(nullptr))
        : data(nullptr)
    {
    }
};

template <typename Tile> inline typename Tile::value_type tile_get(const thread Tile& t, int linear)
{
    return t.data[Tile::layout_type::offset(linear)];
}

template <typename Tile> inline void tile_set(thread Tile& t, int linear, typename Tile::value_type value)
{
    t.data[Tile::layout_type::offset(linear)] = value;
}

template <typename T, typename Shape, typename Strides, bool RequiresGrad>
inline tile_shared_t<T, tile_layout_strided_t<Shape, Strides>, true> tile_alloc_empty()
{
    tile_shared_t<T, tile_layout_strided_t<Shape, Strides>, true> t;
    return t;
}

// These return the value that fills the tile they are assigned to.
template <typename T, unsigned... Shape> inline T tile_zeros() { return T(); }
template <typename T, unsigned... Shape> inline T tile_ones() { return T(1); }

// Builds a tile from the value that each thread of the block holds, so it has one element.
template <typename T> inline tile_register_t<T, tile_layout_register_t<tile_shape_t<WP_TILE_BLOCK_DIM>>> tile(T x)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<WP_TILE_BLOCK_DIM>>> t;
    t.data[0] = x;
    return t;
}

template <typename T, int Len>
inline tile_register_t<T, tile_layout_register_t<tile_shape_t<Len>>> tile_arange(T start, T stop, T step)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<Len>>> t;
#pragma clang loop unroll(disable)
    for (int i = 0; i < Len; ++i)
        t.data[i] = start + T(i) * step;
    return t;
}

// With bounds checking, elements past the end of the array load as zero and are not stored.
template <typename T, bool BoundsCheck, bool Aligned, unsigned D0>
inline tile_register_t<T, tile_layout_register_t<tile_shape_t<D0>>> tile_load(const thread array_t<T>& src, int x)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<D0>>> t;
#pragma clang loop unroll(disable)
    for (int i = 0; i < int(D0); ++i) {
        bool valid = !BoundsCheck || x + i < src.shape.dims[0];
        t.data[i] = valid ? *data_at_byte_offset(src, int64_t(x + i) * src.strides[0]) : T();
    }
    return t;
}

template <typename T, bool BoundsCheck, bool Aligned, unsigned D0, unsigned D1>
inline tile_register_t<T, tile_layout_register_t<tile_shape_t<D0, D1>>>
tile_load(const thread array_t<T>& src, int x, int y)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<D0, D1>>> t;
#pragma clang loop unroll(disable)
    for (int i = 0; i < int(D0); ++i)
#pragma clang loop unroll(disable)
        for (int j = 0; j < int(D1); ++j) {
            bool valid = !BoundsCheck || (x + i < src.shape.dims[0] && y + j < src.shape.dims[1]);
            int64_t offset = int64_t(x + i) * src.strides[0] + int64_t(y + j) * src.strides[1];
            t.data[i * int(D1) + j] = valid ? *data_at_byte_offset(src, offset) : T();
        }
    return t;
}

// Gathers the elements that a tile of indices selects. An index outside the array loads zero.
template <unsigned D0, typename T, typename IndicesTile>
inline tile_register_t<T, tile_layout_register_t<tile_shape_t<D0>>>
tile_load_indexed(const thread array_t<T>& src, const thread IndicesTile& indices, int axis, int x)
{
    tile_register_t<T, tile_layout_register_t<tile_shape_t<D0>>> t;
#pragma clang loop unroll(disable)
    for (int i = 0; i < int(D0); ++i) {
        int index = x + tile_get(indices, i);
        bool valid = index >= 0 && index < src.shape.dims[0];
        t.data[i] = valid ? *data_at_byte_offset(src, int64_t(index) * src.strides[0]) : T();
    }
    return t;
}

template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline void tile_store(const thread array_t<T>& dest, int x, const thread Tile& src)
{
    static_assert(Tile::shape_type::N == 1, "a one-dimensional tile takes one offset");
#pragma clang loop unroll(disable)
    for (int i = 0; i < Tile::Size; ++i)
        if (!BoundsCheck || x + i < dest.shape.dims[0])
            *data_at_byte_offset(dest, int64_t(x + i) * dest.strides[0]) = tile_get(src, i);
}

template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline void tile_store(const thread array_t<T>& dest, int x, int y, const thread Tile& src)
{
    static_assert(Tile::shape_type::N == 2, "a two-dimensional tile takes two offsets");
    const int rows = Tile::shape_type::dim(0);
    const int cols = Tile::shape_type::dim(1);
#pragma clang loop unroll(disable)
    for (int i = 0; i < rows; ++i)
#pragma clang loop unroll(disable)
        for (int j = 0; j < cols; ++j)
            if (!BoundsCheck || (x + i < dest.shape.dims[0] && y + j < dest.shape.dims[1])) {
                int64_t offset = int64_t(x + i) * dest.strides[0] + int64_t(y + j) * dest.strides[1];
                *data_at_byte_offset(dest, offset) = tile_get(src, i * cols + j);
            }
}

// Returns a view of the elements of a dense tile with another shape.
template <typename ReturnTile, typename Tile> inline ReturnTile tile_reshape(thread Tile& t)
{
    static_assert(int(ReturnTile::Size) == int(Tile::Size), "a reshaped tile keeps its number of elements");
    ReturnTile view;
    view.data = t.data;
    return view;
}

template <typename T, unsigned D0, unsigned D1, unsigned S0, unsigned S1, bool Owner>
inline tile_shared_t<T, tile_layout_strided_t<tile_shape_t<D1, D0>, tile_stride_t<S1, S0>>, false>
tile_transpose(thread tile_shared_t<T, tile_layout_strided_t<tile_shape_t<D0, D1>, tile_stride_t<S0, S1>>, Owner>& t)
{
    tile_shared_t<T, tile_layout_strided_t<tile_shape_t<D1, D0>, tile_stride_t<S1, S0>>, false> view;
    view.data = t.data;
    return view;
}

// Returns a view that repeats the elements of a tile along a new dimension.
template <unsigned D0, unsigned D1, unsigned S0, unsigned S1, typename Tile>
inline tile_shared_t<
    typename Tile::value_type,
    tile_layout_strided_t<tile_shape_t<D0, D1>, tile_stride_t<S0, S1>>,
    false>
tile_broadcast(thread Tile& t)
{
    tile_shared_t<typename Tile::value_type, tile_layout_strided_t<tile_shape_t<D0, D1>, tile_stride_t<S0, S1>>, false>
        view;
    view.data = t.data;
    return view;
}

template <typename Tile> inline typename Tile::value_type tile_extract(const thread Tile& t, int i)
{
    return tile_get(t, i);
}

template <typename Tile> inline typename Tile::value_type tile_extract(const thread Tile& t, int i, int j)
{
    return tile_get(t, i * Tile::shape_type::dim(1) + j);
}

template <typename Tile>
inline void tile_scatter_masked(thread Tile& t, int i, typename Tile::value_type value, bool has_value)
{
    if (has_value)
        tile_set(t, i, value);
}

template <typename Tile>
inline void tile_scatter_masked(thread Tile& t, int i, int j, typename Tile::value_type value, bool has_value)
{
    if (has_value)
        tile_set(t, i * Tile::shape_type::dim(1) + j, value);
}

// Copies a tile into a region of another tile, which starts at the given offset. The source is read
// completely before the destination is written, because the two may be views of the same storage.
template <typename TileA, typename TileB> inline void tile_assign(thread TileA& dest, const thread TileB& src, int i)
{
    typename TileB::value_type staged[TileB::Size];
#pragma clang loop unroll(disable)
    for (int k = 0; k < int(TileB::Size); ++k)
        staged[k] = tile_get(src, k);
#pragma clang loop unroll(disable)
    for (int k = 0; k < int(TileB::Size); ++k)
        tile_set(dest, i + k, staged[k]);
}

template <typename TileA, typename TileB>
inline void tile_assign(thread TileA& dest, const thread TileB& src, int i, int j)
{
    const int rows = TileB::shape_type::dim(0);
    const int cols = TileB::shape_type::dim(1);
    typename TileB::value_type staged[TileB::Size];
#pragma clang loop unroll(disable)
    for (int k = 0; k < int(TileB::Size); ++k)
        staged[k] = tile_get(src, k);
#pragma clang loop unroll(disable)
    for (int r = 0; r < rows; ++r)
#pragma clang loop unroll(disable)
        for (int c = 0; c < cols; ++c)
            tile_set(dest, (i + r) * TileA::shape_type::dim(1) + j + c, staged[r * cols + c]);
}

// Returns a square matrix tile with a vector tile added to its diagonal.
template <typename TileA, typename TileB, typename TileC>
inline TileC tile_diag_add(const thread TileA& a, const thread TileB& b, thread TileC& c)
{
    const int n = TileA::shape_type::dim(0);
#pragma clang loop unroll(disable)
    for (int i = 0; i < int(TileA::Size); ++i)
        tile_set(c, i, tile_get(a, i));
#pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i)
        tile_set(c, i * n + i, tile_get(c, i * n + i) + tile_get(b, i));
    return c;
}

// Sorts the keys in ascending order and moves the values with them. An insertion sort, which suits the
// tens of elements that fit in a tile; a tile of thousands needs a bitonic or radix sort like the other devices.
template <typename TileK, typename TileV> inline void tile_sort(thread TileK& keys, thread TileV& values)
{
#pragma clang loop unroll(disable)
    for (int i = 1; i < int(TileK::Size); ++i) {
        const typename TileK::value_type key = tile_get(keys, i);
        const typename TileV::value_type value = tile_get(values, i);
        int j = i;
#pragma clang loop unroll(disable)
        for (; j > 0 && tile_get(keys, j - 1) > key; --j) {
            tile_set(keys, j, tile_get(keys, j - 1));
            tile_set(values, j, tile_get(values, j - 1));
        }
        tile_set(keys, j, key);
        tile_set(values, j, value);
    }
}

// The index of the smallest and of the largest element: the first one where several are equal.
template <typename Tile>
inline tile_register_t<int, tile_layout_register_t<tile_shape_t<1>>> tile_argmin(const thread Tile& t)
{
    tile_register_t<int, tile_layout_register_t<tile_shape_t<1>>> out;
    out.data[0] = 0;
#pragma clang loop unroll(disable)
    for (int i = 1; i < int(Tile::Size); ++i)
        if (tile_get(t, i) < tile_get(t, out.data[0]))
            out.data[0] = i;
    return out;
}

template <typename Tile>
inline tile_register_t<int, tile_layout_register_t<tile_shape_t<1>>> tile_argmax(const thread Tile& t)
{
    tile_register_t<int, tile_layout_register_t<tile_shape_t<1>>> out;
    out.data[0] = 0;
#pragma clang loop unroll(disable)
    for (int i = 1; i < int(Tile::Size); ++i)
        if (tile_get(t, i) > tile_get(t, out.data[0]))
            out.data[0] = i;
    return out;
}

template <typename TileA, typename TileB> inline void tile_add_inplace(thread TileA& a, const thread TileB& b)
{
#pragma clang loop unroll(disable)
    for (int i = 0; i < TileA::Size; ++i)
        tile_set(a, i, add(tile_get(a, i), tile_get(b, i)));
}

template <typename Tile, typename S>
inline tile_register_t<typename Tile::value_type, tile_layout_register_t<typename Tile::shape_type>>
tile_mul(const thread Tile& a, S s)
{
    tile_register_t<typename Tile::value_type, tile_layout_register_t<typename Tile::shape_type>> out;
#pragma clang loop unroll(disable)
    for (int i = 0; i < Tile::Size; ++i)
        out.data[i] = mul(tile_get(a, i), s);
    return out;
}

template <typename Tile>
inline tile_register_t<typename Tile::value_type, tile_layout_register_t<typename Tile::shape_type>>
tile_scan_inclusive(const thread Tile& t)
{
    static_assert(Tile::shape_type::N == 1, "tile_scan_inclusive() on Metal takes a one-dimensional tile");
    tile_register_t<typename Tile::value_type, tile_layout_register_t<typename Tile::shape_type>> out;
    typename Tile::value_type sum = tile_get(t, 0);
    out.data[0] = sum;
#pragma clang loop unroll(disable)
    for (int i = 1; i < Tile::Size; ++i) {
        sum = add(sum, tile_get(t, i));
        out.data[i] = sum;
    }
    return out;
}

// C = alpha * A * B + beta * C. The leading arguments are the handles of CUDA library
// functions, which are unused here.
template <
    typename Fwd,
    typename AdjA,
    typename AdjB,
    typename TileA,
    typename TileB,
    typename TileC,
    typename Alpha,
    typename Beta>
inline TileC tile_matmul(
    Fwd fun_forward,
    AdjA fun_backward_A,
    AdjB fun_backward_B,
    const thread TileA& A,
    const thread TileB& B,
    thread TileC& C,
    Alpha alpha,
    Beta beta
)
{
    typedef typename TileC::value_type T;
    const int rows = TileC::shape_type::dim(0);
    const int cols = TileC::shape_type::dim(1);
    const int inner = TileA::shape_type::dim(1);

#pragma clang loop unroll(disable)
    for (int i = 0; i < rows; ++i)
#pragma clang loop unroll(disable)
        for (int j = 0; j < cols; ++j) {
            T sum = T();
#pragma clang loop unroll(disable)
            for (int k = 0; k < inner; ++k)
                sum += tile_get(A, i * inner + k) * tile_get(B, k * cols + j);
            // As in BLAS, C is not read when beta is zero, so what a new tile holds cannot reach the result.
            const int index = i * cols + j;
            tile_set(C, index, T(beta) == T(0) ? T(alpha) * sum : T(alpha) * sum + T(beta) * tile_get(C, index));
        }
    return C;
}

// Cholesky factorization in place, following the scalar path of tile_cholesky.h. The first
// argument is the handle of a CUDA library function, which is unused here.
template <bool Upper, bool ZeroOpposite, typename Fwd, typename TileA>
inline void tile_cholesky_inplace(Fwd fun_forward, thread TileA& A)
{
    static_assert(TileA::shape_type::N == 2, "tile_cholesky_inplace() takes a square matrix tile");
    typedef typename TileA::value_type T;
    const int n = TileA::shape_type::dim(1);

#pragma clang loop unroll(disable)
    for (int j = 0; j < n; ++j) {
        T diagonal = tile_get(A, j * n + j);
#pragma clang loop unroll(disable)
        for (int k = 0; k < j; ++k) {
            T value = tile_get(A, tile_factor_index(Upper, n, j, k));
            diagonal -= value * value;
        }
        diagonal = sqrt(diagonal);
        T inv_s = T(1) / diagonal;
        tile_set(A, j * n + j, diagonal);

#pragma clang loop unroll(disable)
        for (int i = j + 1; i < n; ++i) {
            T s_i = Upper ? tile_get(A, j * n + i) : tile_get(A, i * n + j);
#pragma clang loop unroll(disable)
            for (int k = 0; k < j; ++k)
                s_i -= tile_get(A, tile_factor_index(Upper, n, i, k)) * tile_get(A, tile_factor_index(Upper, n, j, k));
            tile_set(A, tile_factor_index(Upper, n, i, j), s_i * inv_s);
        }

        if (ZeroOpposite) {
#pragma clang loop unroll(disable)
            for (int k = j + 1; k < n; ++k)
                tile_set(A, tile_factor_index(Upper, n, j, k), T());
        }
    }
}

// Cholesky factorization into another tile, which gets zeros in the triangle opposite to the factor.
// The first three arguments are handles of CUDA library functions, which are unused here.
template <bool Upper, typename Fwd, typename BkwdGemm, typename BkwdTrsm, typename TileA, typename TileOut>
inline TileOut tile_cholesky(
    Fwd fun_forward, BkwdGemm fun_bkwd_gemm, BkwdTrsm fun_bkwd_trsm, const thread TileA& A, thread TileOut& Out
)
{
    static_assert(TileA::shape_type::N == 2, "tile_cholesky() takes a square matrix tile");

#pragma clang loop unroll(disable)
    for (int i = 0; i < int(TileA::Size); ++i)
        tile_set(Out, i, tile_get(A, i));
    tile_cholesky_inplace<Upper, true>(fun_forward, Out);
    return Out;
}

// Solves with a Cholesky factor by forward and back substitution, following tile_solve.h.
template <bool Upper, typename Fwd, typename TileA, typename TileY, typename TileX>
inline TileX tile_cholesky_solve(Fwd fun_forward, const thread TileA& A, const thread TileY& Y, thread TileX& X)
{
    static_assert(TileY::shape_type::N == 1, "tile_cholesky_solve() on Metal takes a vector right-hand side");
    typedef typename TileA::value_type T;
    const int n = TileA::shape_type::dim(1);

#pragma clang loop unroll(disable)
    for (int i = 0; i < n; ++i) {
        T s = tile_get(Y, i);
#pragma clang loop unroll(disable)
        for (int j = 0; j < i; ++j)
            s -= tile_get(A, tile_factor_index(Upper, n, i, j)) * tile_get(X, j);
        T diagonal = tile_get(A, i * n + i);
        tile_set(X, i, (diagonal != T(0)) ? s / diagonal : s);
    }

#pragma clang loop unroll(disable)
    for (int i = n - 1; i >= 0; --i) {
        T s = tile_get(X, i);
#pragma clang loop unroll(disable)
        for (int j = i + 1; j < n; ++j)
            s -= tile_get(A, tile_factor_index(!Upper, n, i, j)) * tile_get(X, j);
        T diagonal = tile_get(A, i * n + i);
        tile_set(X, i, (diagonal != T(0)) ? s / diagonal : s);
    }
    return X;
}

#else  // WP_TILE_BLOCK_DIM > 1

// The threads of a block cooperate on its tiles. A block is a threadgroup, and the index of a
// thread in it is its lane. Every function here takes the lane of the calling thread first, and
// a function that makes a tile takes that tile next, unless it is already among the arguments.
// Code generation passes both.
//
// A register tile is spread over the threads: each keeps the elements whose index leaves its
// lane as the remainder of a division by the block size. The threads therefore work on matching
// elements of register tiles without sharing memory. A shared tile is in threadgroup memory,
// which only a kernel function can declare, so code generation declares the storage that the
// tile points to. Any thread can read any element of a shared tile once the threads that stored
// it have passed a barrier, which is why a function that stores into one ends in tile_sync().
//
// Only some of the functions of a block with one thread have a counterpart here. A kernel that
// uses another one does not compile for this block size, and the launch then runs it with one
// thread in each block.

inline void tile_sync() { metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup); }

template <typename T, typename Layout> struct tile_register_t {
    WP_TILE_MEMBERS(T, Layout)
    T data[(int(Layout::Size) + WP_TILE_BLOCK_DIM - 1) / WP_TILE_BLOCK_DIM];
};

template <typename T, typename Layout, bool Owner = true> struct tile_shared_t {
    WP_TILE_MEMBERS(T, Layout)
    threadgroup T* data;

    inline tile_shared_t(decltype(nullptr))
        : data(nullptr)
    {
    }

    inline tile_shared_t(threadgroup T* storage)
        : data(storage)
    {
    }

    // Copying the elements takes every thread of the block, which only a tile function arranges.
    void operator=(const thread tile_shared_t& other) = delete;
};

// A thread reads and writes the elements of a register tile that it keeps, and any element of a shared tile.
template <typename T, typename Layout> inline T tile_get(const thread tile_register_t<T, Layout>& t, int linear)
{
    return t.data[linear / WP_TILE_BLOCK_DIM];
}

template <typename T, typename Layout, bool Owner>
inline T tile_get(const thread tile_shared_t<T, Layout, Owner>& t, int linear)
{
    return t.data[Layout::offset(linear)];
}

template <typename T, typename Layout>
inline void
tile_set(thread tile_register_t<T, Layout>& t, int linear, typename tile_register_t<T, Layout>::value_type value)
{
    t.data[linear / WP_TILE_BLOCK_DIM] = value;
}

template <typename T, typename Layout, bool Owner>
inline void tile_set(
    const thread tile_shared_t<T, Layout, Owner>& t,
    int linear,
    typename tile_shared_t<T, Layout, Owner>::value_type value
)
{
    t.data[Layout::offset(linear)] = value;
}

// Ends a function in which the threads stored their elements of a tile.
template <typename T, typename Layout> inline void tile_stored(const thread tile_register_t<T, Layout>& t) { }

template <typename T, typename Layout, bool Owner>
inline void tile_stored(const thread tile_shared_t<T, Layout, Owner>& t)
{
    tile_sync();
}

template <typename Tile> inline void tile_fill(uint lane, thread Tile& dest, typename Tile::value_type value)
{
#pragma clang loop unroll(disable)
    for (int i = lane; i < int(Tile::Size); i += WP_TILE_BLOCK_DIM)
        tile_set(dest, i, value);
    tile_stored(dest);
}

template <typename T, unsigned... Shape, typename Tile> inline void tile_zeros(uint lane, thread Tile& dest)
{
    tile_fill(lane, dest, T());
}

template <typename T, unsigned... Shape, typename Tile> inline void tile_ones(uint lane, thread Tile& dest)
{
    tile_fill(lane, dest, T(1));
}

// Builds a tile from the value that each thread of the block holds.
template <typename T, typename Tile> inline void tile(uint lane, thread Tile& dest, T x)
{
    static_assert(int(Tile::Size) == WP_TILE_BLOCK_DIM, "a tile of thread values has one element for each thread");
    tile_set(dest, lane, x);
    tile_stored(dest);
}

template <typename T, int Len, typename Tile>
inline void tile_arange(uint lane, thread Tile& dest, T start, T stop, T step)
{
#pragma clang loop unroll(disable)
    for (int i = lane; i < Len; i += WP_TILE_BLOCK_DIM)
        tile_set(dest, i, start + T(i) * step);
    tile_stored(dest);
}

// With bounds checking, elements past the end of the array load as zero and are not stored.
template <typename T, bool BoundsCheck, bool Aligned, unsigned D0, typename Tile>
inline void tile_load(uint lane, thread Tile& dest, const thread array_t<T>& src, int x)
{
#pragma clang loop unroll(disable)
    for (int i = lane; i < int(D0); i += WP_TILE_BLOCK_DIM) {
        bool valid = !BoundsCheck || x + i < src.shape.dims[0];
        tile_set(dest, i, valid ? *data_at_byte_offset(src, int64_t(x + i) * src.strides[0]) : T());
    }
    tile_stored(dest);
}

template <typename T, bool BoundsCheck, bool Aligned, unsigned D0, unsigned D1, typename Tile>
inline void tile_load(uint lane, thread Tile& dest, const thread array_t<T>& src, int x, int y)
{
#pragma clang loop unroll(disable)
    for (int linear = lane; linear < int(D0 * D1); linear += WP_TILE_BLOCK_DIM) {
        const int i = linear / int(D1);
        const int j = linear % int(D1);
        bool valid = !BoundsCheck || (x + i < src.shape.dims[0] && y + j < src.shape.dims[1]);
        int64_t offset = int64_t(x + i) * src.strides[0] + int64_t(y + j) * src.strides[1];
        tile_set(dest, linear, valid ? *data_at_byte_offset(src, offset) : T());
    }
    tile_stored(dest);
}

// Gathers the elements that a tile of indices selects. An index outside the array loads zero.
template <unsigned D0, typename T, typename IndicesTile, typename Tile>
inline void tile_load_indexed(
    uint lane, thread Tile& dest, const thread array_t<T>& src, const thread IndicesTile& indices, int axis, int x
)
{
#pragma clang loop unroll(disable)
    for (int i = lane; i < int(D0); i += WP_TILE_BLOCK_DIM) {
        int index = x + tile_get(indices, i);
        bool valid = index >= 0 && index < src.shape.dims[0];
        tile_set(dest, i, valid ? *data_at_byte_offset(src, int64_t(index) * src.strides[0]) : T());
    }
    tile_stored(dest);
}

template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline void tile_store(uint lane, const thread array_t<T>& dest, int x, const thread Tile& src)
{
    static_assert(Tile::shape_type::N == 1, "a one-dimensional tile takes one offset");
#pragma clang loop unroll(disable)
    for (int i = lane; i < int(Tile::Size); i += WP_TILE_BLOCK_DIM)
        if (!BoundsCheck || x + i < dest.shape.dims[0])
            *data_at_byte_offset(dest, int64_t(x + i) * dest.strides[0]) = tile_get(src, i);
}

template <typename T, bool BoundsCheck, bool Aligned, typename Tile>
inline void tile_store(uint lane, const thread array_t<T>& dest, int x, int y, const thread Tile& src)
{
    static_assert(Tile::shape_type::N == 2, "a two-dimensional tile takes two offsets");
    const int cols = Tile::shape_type::dim(1);
#pragma clang loop unroll(disable)
    for (int linear = lane; linear < int(Tile::Size); linear += WP_TILE_BLOCK_DIM) {
        const int i = linear / cols;
        const int j = linear % cols;
        if (!BoundsCheck || (x + i < dest.shape.dims[0] && y + j < dest.shape.dims[1])) {
            int64_t offset = int64_t(x + i) * dest.strides[0] + int64_t(y + j) * dest.strides[1];
            *data_at_byte_offset(dest, offset) = tile_get(src, linear);
        }
    }
}

// A view shares the storage of a shared tile, whose elements its layout places differently.
template <typename ReturnTile, typename Tile>
inline void tile_reshape(uint lane, thread ReturnTile& view, const thread Tile& t)
{
    static_assert(int(ReturnTile::Size) == int(Tile::Size), "a reshaped tile keeps its number of elements");
    view.data = t.data;
}

template <typename View, typename Tile> inline void tile_transpose(uint lane, thread View& view, const thread Tile& t)
{
    view.data = t.data;
}

template <unsigned D0, unsigned D1, unsigned S0, unsigned S1, typename View, typename Tile>
inline void tile_broadcast(uint lane, thread View& view, const thread Tile& t)
{
    view.data = t.data;
}

template <typename T, typename Layout, bool Owner>
inline T tile_extract(uint lane, const thread tile_shared_t<T, Layout, Owner>& t, int i)
{
    return tile_get(t, i);
}

template <typename T, typename Layout, bool Owner>
inline T tile_extract(uint lane, const thread tile_shared_t<T, Layout, Owner>& t, int i, int j)
{
    return tile_get(t, i * Layout::shape_type::dim(1) + j);
}

template <typename TileA, typename TileB>
inline void tile_add_inplace(uint lane, thread TileA& a, const thread TileB& b)
{
#pragma clang loop unroll(disable)
    for (int i = lane; i < int(TileA::Size); i += WP_TILE_BLOCK_DIM)
        tile_set(a, i, add(tile_get(a, i), tile_get(b, i)));
    tile_stored(a);
}

template <typename Dest, typename Tile, typename S>
inline void tile_mul(uint lane, thread Dest& dest, const thread Tile& a, S s)
{
#pragma clang loop unroll(disable)
    for (int i = lane; i < int(Tile::Size); i += WP_TILE_BLOCK_DIM)
        tile_set(dest, i, mul(tile_get(a, i), s));
    tile_stored(dest);
}

// C = alpha * A * B + beta * C, where each thread computes its elements of C from the rows of A and the
// columns of B, which are therefore shared tiles. The leading arguments are the handles of CUDA library
// functions, which are unused here.
template <
    typename Fwd,
    typename AdjA,
    typename AdjB,
    typename T,
    typename LayoutA,
    bool OwnerA,
    typename LayoutB,
    bool OwnerB,
    typename TileC,
    typename Alpha,
    typename Beta>
inline void tile_matmul(
    uint lane,
    Fwd fun_forward,
    AdjA fun_backward_A,
    AdjB fun_backward_B,
    const thread tile_shared_t<T, LayoutA, OwnerA>& A,
    const thread tile_shared_t<T, LayoutB, OwnerB>& B,
    thread TileC& C,
    Alpha alpha,
    Beta beta
)
{
    const int cols = TileC::shape_type::dim(1);
    const int inner = LayoutA::shape_type::dim(1);

#pragma clang loop unroll(disable)
    for (int linear = lane; linear < int(TileC::Size); linear += WP_TILE_BLOCK_DIM) {
        const int i = linear / cols;
        const int j = linear % cols;
        T sum = T();
#pragma clang loop unroll(disable)
        for (int k = 0; k < inner; ++k)
            sum += tile_get(A, i * inner + k) * tile_get(B, k * cols + j);
        // As in BLAS, C is not read when beta is zero, so what a new tile holds cannot reach the result.
        tile_set(C, linear, T(beta) == T(0) ? T(alpha) * sum : T(alpha) * sum + T(beta) * tile_get(C, linear));
    }
    tile_stored(C);
}

// The first row from the given one on that the lane computes: row i of a factor or of a solution belongs to
// the thread whose lane is the remainder of i divided by the block size.
inline int tile_lane_row(int from, uint lane)
{
    return from + int((lane + WP_TILE_BLOCK_DIM - uint(from) % WP_TILE_BLOCK_DIM) % WP_TILE_BLOCK_DIM);
}

// Cholesky factorization in place of the triangle of a matrix that holds the factor. Step j completes column
// j: each thread divides the elements of the column in its rows by the square root of the diagonal element,
// and after a barrier the threads subtract the products of the elements of that column from the columns
// that are left. They count through the elements that are left, and each thread takes those whose number
// leaves its lane as the remainder of a division by the block size, so the threads share the work evenly
// however few rows are left. The square root of the diagonal element is stored after the barrier, because
// until then every thread reads the element.
template <bool Upper, typename T, typename Layout, bool Owner>
inline void tile_cholesky_columns(uint lane, const thread tile_shared_t<T, Layout, Owner>& A)
{
    const int n = Layout::shape_type::dim(1);

#pragma clang loop unroll(disable)
    for (int j = 0; j < n; ++j) {
        const T s = sqrt(tile_get(A, j * n + j));
        const T inv_s = T(1) / s;
#pragma clang loop unroll(disable)
        for (int i = tile_lane_row(j + 1, lane); i < n; i += WP_TILE_BLOCK_DIM) {
            const int ij = tile_factor_index(Upper, n, i, j);
            tile_set(A, ij, tile_get(A, ij) * inv_s);
        }
        tile_sync();

        if (lane == 0)
            tile_set(A, j * n + j, s);
        // Element t of what is left is in row j + 1 + r and column j + 1 + c of the matrix, where row r has
        // the columns from 0 to r and therefore starts at element r * (r + 1) / 2.
        const int left = n - 1 - j;
#pragma clang loop unroll(disable)
        for (int t = lane; t < left * (left + 1) / 2; t += WP_TILE_BLOCK_DIM) {
            int r = int((sqrt(float(8 * t + 1)) - 1.0f) * 0.5f);
            int c = t - r * (r + 1) / 2;
            // for the first element of a row, the square root can come out just below a whole number
            if (c > r) {
                c -= r + 1;
                ++r;
            }
            const int i = j + 1 + r;
            const int k = j + 1 + c;
            const int ik = tile_factor_index(Upper, n, i, k);
            const T product
                = tile_get(A, tile_factor_index(Upper, n, i, j)) * tile_get(A, tile_factor_index(Upper, n, k, j));
            tile_set(A, ik, tile_get(A, ik) - product);
        }
        tile_sync();
    }
}

// Whether an element of a square matrix is in the triangle that a Cholesky factor leaves empty.
inline bool tile_factor_opposite(bool upper, int row, int col) { return upper ? row > col : col > row; }

// Cholesky factorization in place. The first argument is the handle of a CUDA library function, which is
// unused here.
template <bool Upper, bool ZeroOpposite, typename Fwd, typename T, typename Layout, bool Owner>
inline void tile_cholesky_inplace(uint lane, Fwd fun_forward, const thread tile_shared_t<T, Layout, Owner>& A)
{
    static_assert(Layout::shape_type::N == 2, "tile_cholesky_inplace() takes a square matrix tile");
    const int n = Layout::shape_type::dim(1);

    // The factorization neither reads nor stores these elements, and its barriers follow the stores.
    if (ZeroOpposite) {
#pragma clang loop unroll(disable)
        for (int linear = lane; linear < n * n; linear += WP_TILE_BLOCK_DIM)
            if (tile_factor_opposite(Upper, linear / n, linear % n))
                tile_set(A, linear, T());
    }
    tile_cholesky_columns<Upper>(lane, A);
}

// Cholesky factorization into another tile, which gets zeros in the triangle opposite to the factor. Only
// the factor's triangle of A is read. The first three arguments are handles of CUDA library functions,
// which are unused here.
template <
    bool Upper,
    typename Fwd,
    typename BkwdGemm,
    typename BkwdTrsm,
    typename TileA,
    typename T,
    typename Layout,
    bool Owner>
inline void tile_cholesky(
    uint lane,
    Fwd fun_forward,
    BkwdGemm fun_bkwd_gemm,
    BkwdTrsm fun_bkwd_trsm,
    const thread TileA& A,
    const thread tile_shared_t<T, Layout, Owner>& Out
)
{
    static_assert(TileA::shape_type::N == 2, "tile_cholesky() takes a square matrix tile");
    const int n = Layout::shape_type::dim(1);

#pragma clang loop unroll(disable)
    for (int linear = lane; linear < n * n; linear += WP_TILE_BLOCK_DIM)
        tile_set(Out, linear, tile_factor_opposite(Upper, linear / n, linear % n) ? T() : tile_get(A, linear));
    tile_sync();
    tile_cholesky_columns<Upper>(lane, Out);
}

template <typename T> inline T tile_divide(T value, T diagonal)
{
    return (diagonal != T(0)) ? value / diagonal : value;
}

// Solves with a Cholesky factor by forward and back substitution. Both go through the columns of the
// factor: a step subtracts the term of a solved element from the elements that are still open, each thread
// for its rows, and the thread whose element just got its last term divides it by the diagonal. The barrier
// that ends the step lets the next one read that element.
template <
    bool Upper,
    typename Fwd,
    typename T,
    typename LayoutA,
    bool OwnerA,
    typename TileY,
    typename LayoutX,
    bool OwnerX>
inline void tile_cholesky_solve(
    uint lane,
    Fwd fun_forward,
    const thread tile_shared_t<T, LayoutA, OwnerA>& A,
    const thread TileY& Y,
    const thread tile_shared_t<T, LayoutX, OwnerX>& X
)
{
    static_assert(TileY::shape_type::N == 1, "tile_cholesky_solve() on Metal takes a vector right-hand side");
    const int n = LayoutA::shape_type::dim(1);
    const int last = n - 1;

#pragma clang loop unroll(disable)
    for (int i = lane; i < n; i += WP_TILE_BLOCK_DIM) {
        T value = tile_get(Y, i);
        if (i == 0) {
            value = tile_divide(value, tile_get(A, 0));
            // a single element is also where the back substitution starts
            if (last == 0)
                value = tile_divide(value, tile_get(A, 0));
        }
        tile_set(X, i, value);
    }
    tile_sync();

#pragma clang loop unroll(disable)
    for (int j = 0; j < last; ++j) {
        const T x_j = tile_get(X, j);
#pragma clang loop unroll(disable)
        for (int i = tile_lane_row(j + 1, lane); i < n; i += WP_TILE_BLOCK_DIM) {
            T value = tile_get(X, i) - tile_get(A, tile_factor_index(Upper, n, i, j)) * x_j;
            if (i == j + 1) {
                const T diagonal = tile_get(A, i * n + i);
                value = tile_divide(value, diagonal);
                // the last element is also where the back substitution starts
                if (i == last)
                    value = tile_divide(value, diagonal);
            }
            tile_set(X, i, value);
        }
        tile_sync();
    }

#pragma clang loop unroll(disable)
    for (int j = last; j >= 1; --j) {
        const T x_j = tile_get(X, j);
#pragma clang loop unroll(disable)
        for (int i = lane; i < j; i += WP_TILE_BLOCK_DIM) {
            T value = tile_get(X, i) - tile_get(A, tile_factor_index(!Upper, n, i, j)) * x_j;
            if (i + 1 == j)
                value = tile_divide(value, tile_get(A, i * n + i));
            tile_set(X, i, value);
        }
        tile_sync();
    }
}

#endif  // WP_TILE_BLOCK_DIM

// Element i of a tile operand, or the operand itself where a map broadcasts a single value.
template <typename T, typename Layout> inline T tile_operand(const thread tile_register_t<T, Layout>& t, int i)
{
    return tile_get(t, i);
}

template <typename T, typename Layout, bool Owner>
inline T tile_operand(const thread tile_shared_t<T, Layout, Owner>& t, int i)
{
    return tile_get(t, i);
}

template <typename T> inline T tile_operand(const thread T& value, int i) { return value; }

}  // namespace wp

#pragma clang attribute pop
