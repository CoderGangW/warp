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

#define WP_NOINLINE __attribute__((noinline))
#define WP_FORCEINLINE inline __attribute__((always_inline))

// Metal kernels cannot print, so wp.printf() compiles to nothing.
#define printf(...)

#define builtin_tid1d() wp::tid(_idx, dim)
#define builtin_tid2d(x, y) wp::tid(x, y, _idx, dim)
#define builtin_tid3d(x, y, z) wp::tid(x, y, z, _idx, dim)
#define builtin_tid4d(x, y, z, w) wp::tid(x, y, z, w, _idx, dim)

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
inline float sqrt(float x) { return metal::sqrt(x); }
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

    inline vec_t()
        : c()
    {
    }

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
        vec_t<Length, Type> ret;                                                                 \
        for (unsigned i = 0; i < Length; ++i)                                                    \
            ret[i] = name(a[i]);                                                                 \
        return ret;                                                                              \
    }

#define WP_VEC_BINARY(name, scalar_name)                                                         \
    template <unsigned Length, typename Type>                                                    \
    inline vec_t<Length, Type> name(vec_t<Length, Type> a, vec_t<Length, Type> b)                \
    {                                                                                            \
        vec_t<Length, Type> ret;                                                                 \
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
    vec_t<Length, Type> ret;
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
    vec_t<Length, Type> ret;
    for (unsigned i = 0; i < Length; ++i)
        ret[i] = a[i] / s;
    return ret;
}

template <unsigned Length, typename Type> inline vec_t<Length, Type> div(Type s, vec_t<Length, Type> a)
{
    vec_t<Length, Type> ret;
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
    vec_t<Length, Type> ret;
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

    inline mat_t()
        : data()
    {
    }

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
        vec_t<Cols, Type> ret;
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
        vec_t<Rows, Type> ret;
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
        WP_MAT_T ret;                                                                            \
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
    WP_MAT_T ret;
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = -a.data[i][j];
    return ret;
}

WP_MAT WP_MAT_T mul(WP_MAT_T a, Type s)
{
    WP_MAT_T ret;
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = a.data[i][j] * s;
    return ret;
}

WP_MAT WP_MAT_T mul(Type s, WP_MAT_T a) { return mul(a, s); }

WP_MAT WP_MAT_T div(WP_MAT_T a, Type s)
{
    WP_MAT_T ret;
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
    mat_t<Rows, ColsOut, Type> ret;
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
    mat_t<Cols, Rows, Type> ret;
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[j][i] = a.data[i][j];
    return ret;
}

WP_MAT WP_MAT_T outer(vec_t<Rows, Type> a, vec_t<Cols, Type> b)
{
    WP_MAT_T ret;
    for (unsigned i = 0; i < Rows; ++i)
        for (unsigned j = 0; j < Cols; ++j)
            ret.data[i][j] = a[i] * b[j];
    return ret;
}

template <unsigned Rows, typename Type> inline mat_t<Rows, Rows, Type> diag(vec_t<Rows, Type> d)
{
    mat_t<Rows, Rows, Type> ret;
    for (unsigned i = 0; i < Rows; ++i)
        ret.data[i][i] = d[i];
    return ret;
}

template <unsigned Rows, typename Type> inline vec_t<Rows, Type> get_diag(mat_t<Rows, Rows, Type> m)
{
    vec_t<Rows, Type> ret;
    for (unsigned i = 0; i < Rows; ++i)
        ret[i] = m.data[i][i];
    return ret;
}

template <unsigned Rows, typename Type> inline mat_t<Rows, Rows, Type> identity()
{
    mat_t<Rows, Rows, Type> ret;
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
    vec_t<SliceLength, Type> ret;
    int ii = 0;
    for (int i = slice.start; slice_contains(slice, i); i += slice.step)
        ret.c[ii++] = a.c[i];
    return ret;
}

template <unsigned RowSliceLength, unsigned Rows, unsigned Cols, typename Type>
inline vec_t<RowSliceLength, Type> extract(const thread WP_MAT_T& m, slice_t row_slice, int col)
{
    col = col_index(m, col);
    vec_t<RowSliceLength, Type> ret;
    int ii = 0;
    for (int i = row_slice.start; slice_contains(row_slice, i); i += row_slice.step)
        ret.c[ii++] = m.data[i][col];
    return ret;
}

template <unsigned ColSliceLength, unsigned Rows, unsigned Cols, typename Type>
inline vec_t<ColSliceLength, Type> extract(const thread WP_MAT_T& m, int row, slice_t col_slice)
{
    row = row_index(m, row);
    vec_t<ColSliceLength, Type> ret;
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
    mat_t<3, 3, Type> ret;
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
    vec_t<Length, Type> ret;
    for (unsigned i = 0; i < Length; ++i)
        ret.c[i] = atomic_add(&address->c[i], value.c[i]);
    return ret;
}

template <unsigned Length, typename Type>
inline vec_t<Length, Type> atomic_sub(device vec_t<Length, Type>* address, vec_t<Length, Type> value)
{
    vec_t<Length, Type> ret;
    for (unsigned i = 0; i < Length; ++i)
        ret.c[i] = atomic_sub(&address->c[i], value.c[i]);
    return ret;
}

WP_MAT WP_MAT_T atomic_add(device WP_MAT_T* address, WP_MAT_T value)
{
    WP_MAT_T ret;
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

}  // namespace wp
