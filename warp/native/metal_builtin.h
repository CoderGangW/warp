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
    }

WP_DECLARE_ARRAY_OPS(WP_PARAMS_1, WP_ARGS_1)
WP_DECLARE_ARRAY_OPS(WP_PARAMS_2, WP_ARGS_2)
WP_DECLARE_ARRAY_OPS(WP_PARAMS_3, WP_ARGS_3)
WP_DECLARE_ARRAY_OPS(WP_PARAMS_4, WP_ARGS_4)

}  // namespace wp
