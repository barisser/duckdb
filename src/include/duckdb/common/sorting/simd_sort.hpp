//===----------------------------------------------------------------------===//
//                         DuckDB
//
// duckdb/common/sorting/simd_sort.hpp
//
//
//===----------------------------------------------------------------------===//

#pragma once

#include "duckdb/common/assert.hpp"
#include "duckdb/common/sorting/sort_key.hpp"
#include "duckdb/common/typedefs.hpp"

#include "pdqsort.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <type_traits>

#if defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
#include <arm64_neon.h>
#else
#include <arm_neon.h>
#endif
#define DUCKDB_SIMD_SORT_NEON 1
#else
#define DUCKDB_SIMD_SORT_NEON 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX512F__)
#include <immintrin.h>
#define DUCKDB_SIMD_SORT_AVX512 1
#else
#define DUCKDB_SIMD_SORT_AVX512 0
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && !DUCKDB_SIMD_SORT_AVX512 && defined(__AVX2__)
#include <immintrin.h>
#define DUCKDB_SIMD_SORT_AVX2 1
#else
#define DUCKDB_SIMD_SORT_AVX2 0
#endif

#if defined(_MSC_VER)
#define DUCKDB_SIMD_SORT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define DUCKDB_SIMD_SORT_NOINLINE __attribute__((noinline))
#else
#define DUCKDB_SIMD_SORT_NOINLINE
#endif

namespace duckdb {

//! Fixed-width sort keys accelerated by SIMD/branchless small-partition sorting networks.
template <class SORT_KEY>
struct HasFixedSimdSmallSort : std::false_type {};

template <>
struct HasFixedSimdSmallSort<SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>> : std::true_type {};

template <>
struct HasFixedSimdSmallSort<SortKey<SortKeyType::PAYLOAD_FIXED_16>> : std::true_type {};

template <>
struct HasFixedSimdSmallSort<SortKey<SortKeyType::NO_PAYLOAD_FIXED_16>> : std::true_type {};

template <>
struct HasFixedSimdSmallSort<SortKey<SortKeyType::PAYLOAD_FIXED_24>> : std::true_type {};

namespace simd_sort_detail {

static constexpr idx_t SMALL_SORT_THRESHOLD = 24;

inline bool FixedKeyLess(const SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> &lhs,
                         const SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> &rhs) {
	return lhs.part0 < rhs.part0;
}

inline bool FixedKeyLess(const SortKey<SortKeyType::PAYLOAD_FIXED_16> &lhs,
                         const SortKey<SortKeyType::PAYLOAD_FIXED_16> &rhs) {
	return lhs.part0 < rhs.part0;
}

inline bool FixedKeyLess(const SortKey<SortKeyType::NO_PAYLOAD_FIXED_16> &lhs,
                         const SortKey<SortKeyType::NO_PAYLOAD_FIXED_16> &rhs) {
#if defined(__SIZEOF_INT128__)
	const auto a = (static_cast<unsigned __int128>(lhs.part0) << 64) | lhs.part1;
	const auto b = (static_cast<unsigned __int128>(rhs.part0) << 64) | rhs.part1;
	return a < b;
#else
	return (lhs.part0 < rhs.part0) || (lhs.part0 == rhs.part0 && lhs.part1 < rhs.part1);
#endif
}

inline bool FixedKeyLess(const SortKey<SortKeyType::PAYLOAD_FIXED_24> &lhs,
                         const SortKey<SortKeyType::PAYLOAD_FIXED_24> &rhs) {
#if defined(__SIZEOF_INT128__)
	const auto a = (static_cast<unsigned __int128>(lhs.part0) << 64) | lhs.part1;
	const auto b = (static_cast<unsigned __int128>(rhs.part0) << 64) | rhs.part1;
	return a < b;
#else
	return (lhs.part0 < rhs.part0) || (lhs.part0 == rhs.part0 && lhs.part1 < rhs.part1);
#endif
}

inline void CompareAndSwap(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> &lhs,
                           SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> &rhs) {
	const auto a = lhs.part0;
	const auto b = rhs.part0;
	const bool swap = b < a;
	lhs.part0 = swap ? b : a;
	rhs.part0 = swap ? a : b;
}

inline void CompareAndSwap(SortKey<SortKeyType::PAYLOAD_FIXED_16> &lhs, SortKey<SortKeyType::PAYLOAD_FIXED_16> &rhs) {
	const auto a = lhs;
	const auto b = rhs;
	const bool swap = b.part0 < a.part0;
	lhs.part0 = swap ? b.part0 : a.part0;
	lhs.payload = swap ? b.payload : a.payload;
	rhs.part0 = swap ? a.part0 : b.part0;
	rhs.payload = swap ? a.payload : b.payload;
}

inline void CompareAndSwap(SortKey<SortKeyType::NO_PAYLOAD_FIXED_16> &lhs,
                           SortKey<SortKeyType::NO_PAYLOAD_FIXED_16> &rhs) {
	const auto a = lhs;
	const auto b = rhs;
	const bool swap = FixedKeyLess(b, a);
	lhs.part0 = swap ? b.part0 : a.part0;
	lhs.part1 = swap ? b.part1 : a.part1;
	rhs.part0 = swap ? a.part0 : b.part0;
	rhs.part1 = swap ? a.part1 : b.part1;
}

inline void CompareAndSwap(SortKey<SortKeyType::PAYLOAD_FIXED_24> &lhs, SortKey<SortKeyType::PAYLOAD_FIXED_24> &rhs) {
	const auto a = lhs;
	const auto b = rhs;
	const bool swap = FixedKeyLess(b, a);
	lhs.part0 = swap ? b.part0 : a.part0;
	lhs.part1 = swap ? b.part1 : a.part1;
	lhs.payload = swap ? b.payload : a.payload;
	rhs.part0 = swap ? a.part0 : b.part0;
	rhs.part1 = swap ? a.part1 : b.part1;
	rhs.payload = swap ? a.payload : b.payload;
}

template <class SORT_KEY>
inline void SortNet2(SORT_KEY *keys) {
	CompareAndSwap(keys[0], keys[1]);
}

template <class SORT_KEY>
inline void SortNet3(SORT_KEY *keys) {
	CompareAndSwap(keys[0], keys[1]);
	CompareAndSwap(keys[1], keys[2]);
	CompareAndSwap(keys[0], keys[1]);
}

template <class SORT_KEY>
inline void SortNet4(SORT_KEY *keys) {
	auto r0 = keys[0];
	auto r1 = keys[1];
	auto r2 = keys[2];
	auto r3 = keys[3];
	CompareAndSwap(r0, r2);
	CompareAndSwap(r1, r3);
	CompareAndSwap(r0, r1);
	CompareAndSwap(r2, r3);
	CompareAndSwap(r1, r2);
	keys[0] = r0;
	keys[1] = r1;
	keys[2] = r2;
	keys[3] = r3;
}

template <class SORT_KEY>
inline void SortNet5(SORT_KEY *keys) {
	auto r0 = keys[0];
	auto r1 = keys[1];
	auto r2 = keys[2];
	auto r3 = keys[3];
	auto r4 = keys[4];
	CompareAndSwap(r0, r1);
	CompareAndSwap(r3, r4);
	CompareAndSwap(r2, r4);
	CompareAndSwap(r2, r3);
	CompareAndSwap(r1, r4);
	CompareAndSwap(r0, r3);
	CompareAndSwap(r0, r2);
	CompareAndSwap(r1, r3);
	CompareAndSwap(r1, r2);
	keys[0] = r0;
	keys[1] = r1;
	keys[2] = r2;
	keys[3] = r3;
	keys[4] = r4;
}

template <class SORT_KEY>
inline void SortNet6(SORT_KEY *keys) {
	auto r0 = keys[0];
	auto r1 = keys[1];
	auto r2 = keys[2];
	auto r3 = keys[3];
	auto r4 = keys[4];
	auto r5 = keys[5];
	CompareAndSwap(r1, r2);
	CompareAndSwap(r4, r5);
	CompareAndSwap(r0, r2);
	CompareAndSwap(r3, r5);
	CompareAndSwap(r0, r1);
	CompareAndSwap(r3, r4);
	CompareAndSwap(r2, r5);
	CompareAndSwap(r0, r3);
	CompareAndSwap(r1, r4);
	CompareAndSwap(r2, r4);
	CompareAndSwap(r1, r3);
	CompareAndSwap(r2, r3);
	keys[0] = r0;
	keys[1] = r1;
	keys[2] = r2;
	keys[3] = r3;
	keys[4] = r4;
	keys[5] = r5;
}

template <class SORT_KEY>
inline void SortNet7(SORT_KEY *keys) {
	auto r0 = keys[0];
	auto r1 = keys[1];
	auto r2 = keys[2];
	auto r3 = keys[3];
	auto r4 = keys[4];
	auto r5 = keys[5];
	auto r6 = keys[6];
	CompareAndSwap(r1, r2);
	CompareAndSwap(r3, r4);
	CompareAndSwap(r5, r6);
	CompareAndSwap(r0, r2);
	CompareAndSwap(r3, r5);
	CompareAndSwap(r4, r6);
	CompareAndSwap(r0, r1);
	CompareAndSwap(r4, r5);
	CompareAndSwap(r2, r6);
	CompareAndSwap(r0, r4);
	CompareAndSwap(r1, r5);
	CompareAndSwap(r0, r3);
	CompareAndSwap(r2, r5);
	CompareAndSwap(r1, r3);
	CompareAndSwap(r2, r4);
	CompareAndSwap(r2, r3);
	keys[0] = r0;
	keys[1] = r1;
	keys[2] = r2;
	keys[3] = r3;
	keys[4] = r4;
	keys[5] = r5;
	keys[6] = r6;
}

template <class SORT_KEY>
inline void SortNet8Scalar(SORT_KEY *keys) {
	auto r0 = keys[0];
	auto r1 = keys[1];
	auto r2 = keys[2];
	auto r3 = keys[3];
	auto r4 = keys[4];
	auto r5 = keys[5];
	auto r6 = keys[6];
	auto r7 = keys[7];
	CompareAndSwap(r0, r1);
	CompareAndSwap(r2, r3);
	CompareAndSwap(r4, r5);
	CompareAndSwap(r6, r7);
	CompareAndSwap(r0, r2);
	CompareAndSwap(r1, r3);
	CompareAndSwap(r4, r6);
	CompareAndSwap(r5, r7);
	CompareAndSwap(r1, r2);
	CompareAndSwap(r5, r6);
	CompareAndSwap(r0, r4);
	CompareAndSwap(r3, r7);
	CompareAndSwap(r1, r5);
	CompareAndSwap(r2, r6);
	CompareAndSwap(r1, r4);
	CompareAndSwap(r3, r6);
	CompareAndSwap(r2, r4);
	CompareAndSwap(r3, r5);
	CompareAndSwap(r3, r4);
	keys[0] = r0;
	keys[1] = r1;
	keys[2] = r2;
	keys[3] = r3;
	keys[4] = r4;
	keys[5] = r5;
	keys[6] = r6;
	keys[7] = r7;
}

#if DUCKDB_SIMD_SORT_NEON

inline void CasNeonU64x2(uint64x2_t &a, uint64x2_t &b) {
	const uint64x2_t mask = vcgtq_u64(a, b);
	const uint64x2_t lo = vbslq_u64(mask, b, a);
	const uint64x2_t hi = vbslq_u64(mask, a, b);
	a = lo;
	b = hi;
}

inline void CasNeonPairU64(uint64x2_t &ka, uint64x2_t &pa, uint64x2_t &kb, uint64x2_t &pb) {
	const uint64x2_t mask = vcgtq_u64(ka, kb);
	const uint64x2_t lo_k = vbslq_u64(mask, kb, ka);
	const uint64x2_t hi_k = vbslq_u64(mask, ka, kb);
	const uint64x2_t lo_p = vbslq_u64(mask, pb, pa);
	const uint64x2_t hi_p = vbslq_u64(mask, pa, pb);
	ka = lo_k;
	kb = hi_k;
	pa = lo_p;
	pb = hi_p;
}

inline void CasNeonPairLex128(uint64x2_t &a0, uint64x2_t &a1, uint64x2_t &b0, uint64x2_t &b1) {
	const uint64x2_t gt0 = vcgtq_u64(a0, b0);
	const uint64x2_t eq0 = vceqq_u64(a0, b0);
	const uint64x2_t gt1 = vcgtq_u64(a1, b1);
	const uint64x2_t mask = vorrq_u64(gt0, vandq_u64(eq0, gt1));
	const uint64x2_t lo0 = vbslq_u64(mask, b0, a0);
	const uint64x2_t hi0 = vbslq_u64(mask, a0, b0);
	const uint64x2_t lo1 = vbslq_u64(mask, b1, a1);
	const uint64x2_t hi1 = vbslq_u64(mask, a1, b1);
	a0 = lo0;
	b0 = hi0;
	a1 = lo1;
	b1 = hi1;
}

inline void CasNeonTripleLex128(uint64x2_t &a0, uint64x2_t &a1, uint64x2_t &a2, uint64x2_t &b0, uint64x2_t &b1,
                                uint64x2_t &b2) {
	const uint64x2_t gt0 = vcgtq_u64(a0, b0);
	const uint64x2_t eq0 = vceqq_u64(a0, b0);
	const uint64x2_t gt1 = vcgtq_u64(a1, b1);
	const uint64x2_t mask = vorrq_u64(gt0, vandq_u64(eq0, gt1));
	const uint64x2_t lo0 = vbslq_u64(mask, b0, a0);
	const uint64x2_t hi0 = vbslq_u64(mask, a0, b0);
	const uint64x2_t lo1 = vbslq_u64(mask, b1, a1);
	const uint64x2_t hi1 = vbslq_u64(mask, a1, b1);
	const uint64x2_t lo2 = vbslq_u64(mask, b2, a2);
	const uint64x2_t hi2 = vbslq_u64(mask, a2, b2);
	a0 = lo0;
	b0 = hi0;
	a1 = lo1;
	b1 = hi1;
	a2 = lo2;
	b2 = hi2;
}

inline void SortNet8(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>) == sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>, part0) == 0, "Unexpected part0 offset");
	auto *ptr = reinterpret_cast<uint64_t *>(keys);
	uint64x2_t v0 = vld1q_u64(ptr + 0);
	uint64x2_t v1 = vld1q_u64(ptr + 2);
	uint64x2_t v2 = vld1q_u64(ptr + 4);
	uint64x2_t v3 = vld1q_u64(ptr + 6);

	// Sort two 4-element columns vertically, then bitonic-merge them.
	CasNeonU64x2(v0, v2);
	CasNeonU64x2(v1, v3);
	CasNeonU64x2(v0, v1);
	CasNeonU64x2(v2, v3);
	CasNeonU64x2(v1, v2);

	uint64x2_t a0 = vtrn1q_u64(v0, v1);
	uint64x2_t a1 = vtrn1q_u64(v2, v3);
	uint64x2_t b0 = vtrn2q_u64(v3, v2);
	uint64x2_t b1 = vtrn2q_u64(v1, v0);

	CasNeonU64x2(a0, b0);
	CasNeonU64x2(a1, b1);
	CasNeonU64x2(a0, a1);
	CasNeonU64x2(b0, b1);

	uint64x2_t t0 = vuzp1q_u64(a0, a1);
	uint64x2_t t1 = vuzp2q_u64(a0, a1);
	uint64x2_t t2 = vuzp1q_u64(b0, b1);
	uint64x2_t t3 = vuzp2q_u64(b0, b1);

	CasNeonU64x2(t0, t1);
	CasNeonU64x2(t2, t3);

	vst1q_u64(ptr + 0, vzip1q_u64(t0, t1));
	vst1q_u64(ptr + 2, vzip2q_u64(t0, t1));
	vst1q_u64(ptr + 4, vzip1q_u64(t2, t3));
	vst1q_u64(ptr + 6, vzip2q_u64(t2, t3));
}

template <void (*CAS_PAIR)(uint64x2_t &, uint64x2_t &, uint64x2_t &, uint64x2_t &)>
inline void SortNet8NeonTwoWord(uint64_t *ptr) {
	const uint64x2x2_t d0 = vld2q_u64(ptr + 0);
	const uint64x2x2_t d1 = vld2q_u64(ptr + 4);
	const uint64x2x2_t d2 = vld2q_u64(ptr + 8);
	const uint64x2x2_t d3 = vld2q_u64(ptr + 12);

	uint64x2_t k0 = d0.val[0];
	uint64x2_t p0 = d0.val[1];
	uint64x2_t k1 = d1.val[0];
	uint64x2_t p1 = d1.val[1];
	uint64x2_t k2 = d2.val[0];
	uint64x2_t p2 = d2.val[1];
	uint64x2_t k3 = d3.val[0];
	uint64x2_t p3 = d3.val[1];

	CAS_PAIR(k0, p0, k2, p2);
	CAS_PAIR(k1, p1, k3, p3);
	CAS_PAIR(k0, p0, k1, p1);
	CAS_PAIR(k2, p2, k3, p3);
	CAS_PAIR(k1, p1, k2, p2);

	uint64x2_t ak0 = vtrn1q_u64(k0, k1);
	uint64x2_t ap0 = vtrn1q_u64(p0, p1);
	uint64x2_t ak1 = vtrn1q_u64(k2, k3);
	uint64x2_t ap1 = vtrn1q_u64(p2, p3);
	uint64x2_t bk0 = vtrn2q_u64(k3, k2);
	uint64x2_t bp0 = vtrn2q_u64(p3, p2);
	uint64x2_t bk1 = vtrn2q_u64(k1, k0);
	uint64x2_t bp1 = vtrn2q_u64(p1, p0);

	CAS_PAIR(ak0, ap0, bk0, bp0);
	CAS_PAIR(ak1, ap1, bk1, bp1);
	CAS_PAIR(ak0, ap0, ak1, ap1);
	CAS_PAIR(bk0, bp0, bk1, bp1);

	uint64x2_t tk0 = vuzp1q_u64(ak0, ak1);
	uint64x2_t tp0 = vuzp1q_u64(ap0, ap1);
	uint64x2_t tk1 = vuzp2q_u64(ak0, ak1);
	uint64x2_t tp1 = vuzp2q_u64(ap0, ap1);
	uint64x2_t tk2 = vuzp1q_u64(bk0, bk1);
	uint64x2_t tp2 = vuzp1q_u64(bp0, bp1);
	uint64x2_t tk3 = vuzp2q_u64(bk0, bk1);
	uint64x2_t tp3 = vuzp2q_u64(bp0, bp1);

	CAS_PAIR(tk0, tp0, tk1, tp1);
	CAS_PAIR(tk2, tp2, tk3, tp3);

	const uint64x2x2_t o0 = {{vzip1q_u64(tk0, tk1), vzip1q_u64(tp0, tp1)}};
	const uint64x2x2_t o1 = {{vzip2q_u64(tk0, tk1), vzip2q_u64(tp0, tp1)}};
	const uint64x2x2_t o2 = {{vzip1q_u64(tk2, tk3), vzip1q_u64(tp2, tp3)}};
	const uint64x2x2_t o3 = {{vzip2q_u64(tk2, tk3), vzip2q_u64(tp2, tp3)}};
	vst2q_u64(ptr + 0, o0);
	vst2q_u64(ptr + 4, o1);
	vst2q_u64(ptr + 8, o2);
	vst2q_u64(ptr + 12, o3);
}

inline void SortNet8(SortKey<SortKeyType::PAYLOAD_FIXED_16> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::PAYLOAD_FIXED_16>) == 2 * sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_16>, part0) == 0, "Unexpected part0 offset");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_16>, payload) == sizeof(uint64_t),
	              "Unexpected payload offset");
	SortNet8NeonTwoWord<CasNeonPairU64>(reinterpret_cast<uint64_t *>(keys));
}

inline void SortNet8(SortKey<SortKeyType::NO_PAYLOAD_FIXED_16> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_16>) == 2 * sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_16>, part0) == 0, "Unexpected part0 offset");
	static_assert(offsetof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_16>, part1) == sizeof(uint64_t),
	              "Unexpected part1 offset");
	SortNet8NeonTwoWord<CasNeonPairLex128>(reinterpret_cast<uint64_t *>(keys));
}

inline void SortNet8(SortKey<SortKeyType::PAYLOAD_FIXED_24> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::PAYLOAD_FIXED_24>) == 3 * sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_24>, part0) == 0, "Unexpected part0 offset");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_24>, part1) == sizeof(uint64_t),
	              "Unexpected part1 offset");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_24>, payload) == 2 * sizeof(uint64_t),
	              "Unexpected payload offset");
	auto *ptr = reinterpret_cast<uint64_t *>(keys);
	const uint64x2x3_t d0 = vld3q_u64(ptr + 0);
	const uint64x2x3_t d1 = vld3q_u64(ptr + 6);
	const uint64x2x3_t d2 = vld3q_u64(ptr + 12);
	const uint64x2x3_t d3 = vld3q_u64(ptr + 18);

	uint64x2_t a0 = d0.val[0];
	uint64x2_t b0 = d0.val[1];
	uint64x2_t c0 = d0.val[2];
	uint64x2_t a1 = d1.val[0];
	uint64x2_t b1 = d1.val[1];
	uint64x2_t c1 = d1.val[2];
	uint64x2_t a2 = d2.val[0];
	uint64x2_t b2 = d2.val[1];
	uint64x2_t c2 = d2.val[2];
	uint64x2_t a3 = d3.val[0];
	uint64x2_t b3 = d3.val[1];
	uint64x2_t c3 = d3.val[2];

	CasNeonTripleLex128(a0, b0, c0, a2, b2, c2);
	CasNeonTripleLex128(a1, b1, c1, a3, b3, c3);
	CasNeonTripleLex128(a0, b0, c0, a1, b1, c1);
	CasNeonTripleLex128(a2, b2, c2, a3, b3, c3);
	CasNeonTripleLex128(a1, b1, c1, a2, b2, c2);

	uint64x2_t la0 = vtrn1q_u64(a0, a1);
	uint64x2_t lb0 = vtrn1q_u64(b0, b1);
	uint64x2_t lc0 = vtrn1q_u64(c0, c1);
	uint64x2_t la1 = vtrn1q_u64(a2, a3);
	uint64x2_t lb1 = vtrn1q_u64(b2, b3);
	uint64x2_t lc1 = vtrn1q_u64(c2, c3);
	uint64x2_t ra0 = vtrn2q_u64(a3, a2);
	uint64x2_t rb0 = vtrn2q_u64(b3, b2);
	uint64x2_t rc0 = vtrn2q_u64(c3, c2);
	uint64x2_t ra1 = vtrn2q_u64(a1, a0);
	uint64x2_t rb1 = vtrn2q_u64(b1, b0);
	uint64x2_t rc1 = vtrn2q_u64(c1, c0);

	CasNeonTripleLex128(la0, lb0, lc0, ra0, rb0, rc0);
	CasNeonTripleLex128(la1, lb1, lc1, ra1, rb1, rc1);
	CasNeonTripleLex128(la0, lb0, lc0, la1, lb1, lc1);
	CasNeonTripleLex128(ra0, rb0, rc0, ra1, rb1, rc1);

	uint64x2_t ta0 = vuzp1q_u64(la0, la1);
	uint64x2_t tb0 = vuzp1q_u64(lb0, lb1);
	uint64x2_t tc0 = vuzp1q_u64(lc0, lc1);
	uint64x2_t ta1 = vuzp2q_u64(la0, la1);
	uint64x2_t tb1 = vuzp2q_u64(lb0, lb1);
	uint64x2_t tc1 = vuzp2q_u64(lc0, lc1);
	uint64x2_t ta2 = vuzp1q_u64(ra0, ra1);
	uint64x2_t tb2 = vuzp1q_u64(rb0, rb1);
	uint64x2_t tc2 = vuzp1q_u64(rc0, rc1);
	uint64x2_t ta3 = vuzp2q_u64(ra0, ra1);
	uint64x2_t tb3 = vuzp2q_u64(rb0, rb1);
	uint64x2_t tc3 = vuzp2q_u64(rc0, rc1);

	CasNeonTripleLex128(ta0, tb0, tc0, ta1, tb1, tc1);
	CasNeonTripleLex128(ta2, tb2, tc2, ta3, tb3, tc3);

	const uint64x2x3_t o0 = {{vzip1q_u64(ta0, ta1), vzip1q_u64(tb0, tb1), vzip1q_u64(tc0, tc1)}};
	const uint64x2x3_t o1 = {{vzip2q_u64(ta0, ta1), vzip2q_u64(tb0, tb1), vzip2q_u64(tc0, tc1)}};
	const uint64x2x3_t o2 = {{vzip1q_u64(ta2, ta3), vzip1q_u64(tb2, tb3), vzip1q_u64(tc2, tc3)}};
	const uint64x2x3_t o3 = {{vzip2q_u64(ta2, ta3), vzip2q_u64(tb2, tb3), vzip2q_u64(tc2, tc3)}};
	vst3q_u64(ptr + 0, o0);
	vst3q_u64(ptr + 6, o1);
	vst3q_u64(ptr + 12, o2);
	vst3q_u64(ptr + 18, o3);
}

#elif DUCKDB_SIMD_SORT_AVX512

inline __m512i BitonicStepAvx512(__m512i vec, __m512i perm_idx, __mmask8 hi_mask) {
	const __m512i peer = _mm512_permutexvar_epi64(perm_idx, vec);
	const __m512i lo = _mm512_min_epu64(vec, peer);
	const __m512i hi = _mm512_max_epu64(vec, peer);
	return _mm512_mask_mov_epi64(lo, hi_mask, hi);
}

inline void BitonicStepAvx512KV(__m512i &keys, __m512i &payloads, __m512i perm_idx, __mmask8 hi_mask) {
	const __m512i peer_k = _mm512_permutexvar_epi64(perm_idx, keys);
	const __m512i peer_p = _mm512_permutexvar_epi64(perm_idx, payloads);
	const __mmask8 gt = _mm512_cmpgt_epu64_mask(keys, peer_k);
	const __mmask8 lt = _mm512_cmplt_epu64_mask(keys, peer_k);
	const __mmask8 do_swap = static_cast<__mmask8>((static_cast<__mmask8>(~hi_mask) & gt) | (hi_mask & lt));
	keys = _mm512_mask_mov_epi64(keys, do_swap, peer_k);
	payloads = _mm512_mask_mov_epi64(payloads, do_swap, peer_p);
}

inline void SortNet8(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>) == sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>, part0) == 0, "Unexpected part0 offset");
	__m512i vec = _mm512_loadu_si512(keys);
	const __m512i perm1 = _mm512_setr_epi64(1, 0, 3, 2, 5, 4, 7, 6);
	const __m512i perm2 = _mm512_setr_epi64(2, 3, 0, 1, 6, 7, 4, 5);
	const __m512i perm4 = _mm512_setr_epi64(4, 5, 6, 7, 0, 1, 2, 3);
	vec = BitonicStepAvx512(vec, perm1, 0x66);
	vec = BitonicStepAvx512(vec, perm2, 0x3C);
	vec = BitonicStepAvx512(vec, perm1, 0x5A);
	vec = BitonicStepAvx512(vec, perm4, 0xF0);
	vec = BitonicStepAvx512(vec, perm2, 0xCC);
	vec = BitonicStepAvx512(vec, perm1, 0xAA);
	_mm512_storeu_si512(keys, vec);
}

inline void SortNet8(SortKey<SortKeyType::PAYLOAD_FIXED_16> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::PAYLOAD_FIXED_16>) == 2 * sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_16>, part0) == 0, "Unexpected part0 offset");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_16>, payload) == sizeof(uint64_t),
	              "Unexpected payload offset");
	const __m512i lo4 = _mm512_loadu_si512(keys);
	const __m512i hi4 = _mm512_loadu_si512(keys + 4);
	const __m512i idx_k = _mm512_setr_epi64(0, 2, 4, 6, 8, 10, 12, 14);
	const __m512i idx_p = _mm512_setr_epi64(1, 3, 5, 7, 9, 11, 13, 15);
	__m512i key_vec = _mm512_permutex2var_epi64(lo4, idx_k, hi4);
	__m512i pay_vec = _mm512_permutex2var_epi64(lo4, idx_p, hi4);

	const __m512i perm1 = _mm512_setr_epi64(1, 0, 3, 2, 5, 4, 7, 6);
	const __m512i perm2 = _mm512_setr_epi64(2, 3, 0, 1, 6, 7, 4, 5);
	const __m512i perm4 = _mm512_setr_epi64(4, 5, 6, 7, 0, 1, 2, 3);
	BitonicStepAvx512KV(key_vec, pay_vec, perm1, 0x66);
	BitonicStepAvx512KV(key_vec, pay_vec, perm2, 0x3C);
	BitonicStepAvx512KV(key_vec, pay_vec, perm1, 0x5A);
	BitonicStepAvx512KV(key_vec, pay_vec, perm4, 0xF0);
	BitonicStepAvx512KV(key_vec, pay_vec, perm2, 0xCC);
	BitonicStepAvx512KV(key_vec, pay_vec, perm1, 0xAA);

	const __m512i pack_lo = _mm512_setr_epi64(0, 8, 1, 9, 2, 10, 3, 11);
	const __m512i pack_hi = _mm512_setr_epi64(4, 12, 5, 13, 6, 14, 7, 15);
	_mm512_storeu_si512(keys, _mm512_permutex2var_epi64(key_vec, pack_lo, pay_vec));
	_mm512_storeu_si512(keys + 4, _mm512_permutex2var_epi64(key_vec, pack_hi, pay_vec));
}

template <class SORT_KEY>
inline void SortNet8(SORT_KEY *keys) {
	SortNet8Scalar(keys);
}

#elif DUCKDB_SIMD_SORT_AVX2

template <int32_t BLEND_MASK>
inline __m256i CasIntraAvx2(__m256i vec, __m256i peer) {
	const __m256i gt = _mm256_cmpgt_epi64(vec, peer);
	const __m256i lo = _mm256_blendv_epi8(vec, peer, gt);
	const __m256i hi = _mm256_blendv_epi8(peer, vec, gt);
	return _mm256_blend_epi32(lo, hi, BLEND_MASK);
}

template <int32_t BLEND_MASK>
inline void CasIntraAvx2KV(__m256i &keys, __m256i &payloads, __m256i peer_k, __m256i peer_p) {
	const __m256i gt = _mm256_cmpgt_epi64(keys, peer_k);
	const __m256i lt = _mm256_cmpgt_epi64(peer_k, keys);
	const __m256i do_swap = _mm256_blend_epi32(gt, lt, BLEND_MASK);
	keys = _mm256_blendv_epi8(keys, peer_k, do_swap);
	payloads = _mm256_blendv_epi8(payloads, peer_p, do_swap);
}

inline void SortNet8(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>) == sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::NO_PAYLOAD_FIXED_8>, part0) == 0, "Unexpected part0 offset");
	const __m256i sign_flip = _mm256_set1_epi64x(std::numeric_limits<int64_t>::min());
	__m256i a = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(keys)), sign_flip);
	__m256i b = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(keys + 4)), sign_flip);

	a = CasIntraAvx2<0x3C>(a, _mm256_shuffle_epi32(a, 0x4E));
	b = CasIntraAvx2<0x3C>(b, _mm256_shuffle_epi32(b, 0x4E));
	a = CasIntraAvx2<0xF0>(a, _mm256_permute4x64_epi64(a, 0x4E));
	b = CasIntraAvx2<0x0F>(b, _mm256_permute4x64_epi64(b, 0x4E));
	a = CasIntraAvx2<0xCC>(a, _mm256_shuffle_epi32(a, 0x4E));
	b = CasIntraAvx2<0x33>(b, _mm256_shuffle_epi32(b, 0x4E));

	const __m256i gt = _mm256_cmpgt_epi64(a, b);
	const __m256i lo = _mm256_blendv_epi8(a, b, gt);
	const __m256i hi = _mm256_blendv_epi8(b, a, gt);

	a = CasIntraAvx2<0xF0>(lo, _mm256_permute4x64_epi64(lo, 0x4E));
	b = CasIntraAvx2<0xF0>(hi, _mm256_permute4x64_epi64(hi, 0x4E));
	a = CasIntraAvx2<0xCC>(a, _mm256_shuffle_epi32(a, 0x4E));
	b = CasIntraAvx2<0xCC>(b, _mm256_shuffle_epi32(b, 0x4E));

	_mm256_storeu_si256(reinterpret_cast<__m256i *>(keys), _mm256_xor_si256(a, sign_flip));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(keys + 4), _mm256_xor_si256(b, sign_flip));
}

inline void SortNet8(SortKey<SortKeyType::PAYLOAD_FIXED_16> *keys) {
	static_assert(sizeof(SortKey<SortKeyType::PAYLOAD_FIXED_16>) == 2 * sizeof(uint64_t), "Unexpected key size");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_16>, part0) == 0, "Unexpected part0 offset");
	static_assert(offsetof(SortKey<SortKeyType::PAYLOAD_FIXED_16>, payload) == sizeof(uint64_t),
	              "Unexpected payload offset");
	const __m256i sign_flip = _mm256_set1_epi64x(std::numeric_limits<int64_t>::min());
	const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(keys + 0));
	const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(keys + 2));
	const __m256i r2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(keys + 4));
	const __m256i r3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(keys + 6));

	__m256i ka = _mm256_xor_si256(_mm256_permute4x64_epi64(_mm256_unpacklo_epi64(r0, r1), 0xD8), sign_flip);
	__m256i pa = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(r0, r1), 0xD8);
	__m256i kb = _mm256_xor_si256(_mm256_permute4x64_epi64(_mm256_unpacklo_epi64(r2, r3), 0xD8), sign_flip);
	__m256i pb = _mm256_permute4x64_epi64(_mm256_unpackhi_epi64(r2, r3), 0xD8);

	CasIntraAvx2KV<0x3C>(ka, pa, _mm256_shuffle_epi32(ka, 0x4E), _mm256_shuffle_epi32(pa, 0x4E));
	CasIntraAvx2KV<0x3C>(kb, pb, _mm256_shuffle_epi32(kb, 0x4E), _mm256_shuffle_epi32(pb, 0x4E));
	CasIntraAvx2KV<0xF0>(ka, pa, _mm256_permute4x64_epi64(ka, 0x4E), _mm256_permute4x64_epi64(pa, 0x4E));
	CasIntraAvx2KV<0x0F>(kb, pb, _mm256_permute4x64_epi64(kb, 0x4E), _mm256_permute4x64_epi64(pb, 0x4E));
	CasIntraAvx2KV<0xCC>(ka, pa, _mm256_shuffle_epi32(ka, 0x4E), _mm256_shuffle_epi32(pa, 0x4E));
	CasIntraAvx2KV<0x33>(kb, pb, _mm256_shuffle_epi32(kb, 0x4E), _mm256_shuffle_epi32(pb, 0x4E));

	const __m256i gt = _mm256_cmpgt_epi64(ka, kb);
	const __m256i lo_k = _mm256_blendv_epi8(ka, kb, gt);
	const __m256i hi_k = _mm256_blendv_epi8(kb, ka, gt);
	const __m256i lo_p = _mm256_blendv_epi8(pa, pb, gt);
	const __m256i hi_p = _mm256_blendv_epi8(pb, pa, gt);
	ka = lo_k;
	kb = hi_k;
	pa = lo_p;
	pb = hi_p;

	CasIntraAvx2KV<0xF0>(ka, pa, _mm256_permute4x64_epi64(ka, 0x4E), _mm256_permute4x64_epi64(pa, 0x4E));
	CasIntraAvx2KV<0xF0>(kb, pb, _mm256_permute4x64_epi64(kb, 0x4E), _mm256_permute4x64_epi64(pb, 0x4E));
	CasIntraAvx2KV<0xCC>(ka, pa, _mm256_shuffle_epi32(ka, 0x4E), _mm256_shuffle_epi32(pa, 0x4E));
	CasIntraAvx2KV<0xCC>(kb, pb, _mm256_shuffle_epi32(kb, 0x4E), _mm256_shuffle_epi32(pb, 0x4E));

	ka = _mm256_xor_si256(ka, sign_flip);
	kb = _mm256_xor_si256(kb, sign_flip);
	const __m256i tka = _mm256_permute4x64_epi64(ka, 0xD8);
	const __m256i tpa = _mm256_permute4x64_epi64(pa, 0xD8);
	const __m256i tkb = _mm256_permute4x64_epi64(kb, 0xD8);
	const __m256i tpb = _mm256_permute4x64_epi64(pb, 0xD8);
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(keys + 0), _mm256_unpacklo_epi64(tka, tpa));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(keys + 2), _mm256_unpackhi_epi64(tka, tpa));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(keys + 4), _mm256_unpacklo_epi64(tkb, tpb));
	_mm256_storeu_si256(reinterpret_cast<__m256i *>(keys + 6), _mm256_unpackhi_epi64(tkb, tpb));
}

template <class SORT_KEY>
inline void SortNet8(SORT_KEY *keys) {
	SortNet8Scalar(keys);
}

#else

template <class SORT_KEY>
inline void SortNet8(SORT_KEY *keys) {
	SortNet8Scalar(keys);
}

#endif

template <class SORT_KEY>
inline void SortFixedUpTo8(SORT_KEY *keys, const idx_t count) {
	switch (count) {
	case 0:
	case 1:
		return;
	case 2:
		SortNet2(keys);
		return;
	case 3:
		SortNet3(keys);
		return;
	case 4:
		SortNet4(keys);
		return;
	case 5:
		SortNet5(keys);
		return;
	case 6:
		SortNet6(keys);
		return;
	case 7:
		SortNet7(keys);
		return;
	case 8:
		SortNet8(keys);
		return;
	default:
		D_ASSERT(false);
		return;
	}
}

//! Bidirectional branchless merge for balanced halves (n_left <= n_right <= n_left + 1).
template <class SORT_KEY>
inline void BranchlessBalancedMerge(const SORT_KEY *left, const idx_t n_left, const SORT_KEY *right,
                                    const idx_t n_right, SORT_KEY *out) {
	D_ASSERT(n_left > 0 && n_right >= n_left && n_right <= n_left + 1);
	int64_t left_lo = 0;
	int64_t right_lo = 0;
	int64_t left_hi = static_cast<int64_t>(n_left) - 1;
	int64_t right_hi = static_cast<int64_t>(n_right) - 1;
	const idx_t total = n_left + n_right;
	for (idx_t i = 0; i < n_left; i++) {
		const bool take_right = FixedKeyLess(right[right_lo], left[left_lo]);
		out[i] = take_right ? right[right_lo] : left[left_lo];
		right_lo += take_right;
		left_lo += !take_right;

		const bool take_left = FixedKeyLess(right[right_hi], left[left_hi]);
		out[total - 1 - i] = take_left ? left[left_hi] : right[right_hi];
		left_hi -= take_left;
		right_hi -= !take_left;
	}
	if (n_left != n_right) {
		out[n_left] = (left_lo <= left_hi) ? left[left_lo] : right[right_lo];
	}
}

template <class SORT_KEY>
inline void SortFixedUpTo16(SORT_KEY *keys, const idx_t count) {
	if (count <= 8) {
		SortFixedUpTo8(keys, count);
		return;
	}
	const idx_t mid = count / 2;
	SortFixedUpTo8(keys, mid);
	SortFixedUpTo8(keys + mid, count - mid);
	if (!FixedKeyLess(keys[mid], keys[mid - 1])) {
		return;
	}
	SORT_KEY tmp[16];
	BranchlessBalancedMerge(keys, mid, keys + mid, count - mid, tmp);
	std::memcpy(keys, tmp, count * sizeof(SORT_KEY));
}

template <class SORT_KEY>
DUCKDB_SIMD_SORT_NOINLINE inline void SortFixedUpTo24(SORT_KEY *keys, const idx_t count) {
	if (count <= 16) {
		SortFixedUpTo16(keys, count);
		return;
	}
	const idx_t mid = count / 2;
	SortFixedUpTo16(keys, mid);
	SortFixedUpTo16(keys + mid, count - mid);
	if (!FixedKeyLess(keys[mid], keys[mid - 1])) {
		return;
	}
	SORT_KEY tmp[SMALL_SORT_THRESHOLD];
	BranchlessBalancedMerge(keys, mid, keys + mid, count - mid, tmp);
	std::memcpy(keys, tmp, count * sizeof(SORT_KEY));
}

} // namespace simd_sort_detail

//! Sort a contiguous array of sort keys using pdqsort with SIMD/branchless small-partition networks.
template <class SORT_KEY>
DUCKDB_SIMD_SORT_NOINLINE inline void PdqSortFixedKeys(SORT_KEY *begin, SORT_KEY *end) {
	if constexpr (HasFixedSimdSmallSort<SORT_KEY>::value) {
		static_assert(std::is_trivially_copyable<SORT_KEY>::value, "Fixed SIMD sort key must be trivially copyable");
		const auto count = static_cast<idx_t>(end - begin);
		if (count <= simd_sort_detail::SMALL_SORT_THRESHOLD) {
			simd_sort_detail::SortFixedUpTo24(begin, count);
			return;
		}
		struct SimdSmallSort {
			inline void operator()(SORT_KEY *b, SORT_KEY *e, std::less<SORT_KEY>, bool) const {
				simd_sort_detail::SortFixedUpTo24(b, static_cast<idx_t>(e - b));
			}
		};
		duckdb_pdqsort::pdqsort_branchless_small_sort(begin, end, std::less<SORT_KEY>(), SimdSmallSort());
	} else {
		duckdb_pdqsort::pdqsort_branchless(begin, end);
	}
}

//! Sort a small block_iterator_t range (< 128 elements), fast-pathing contiguous single-block slices.
template <class SORT_KEY, class ITERATOR>
DUCKDB_SIMD_SORT_NOINLINE inline void SortSmallBlockRange(const ITERATOR &begin, const ITERATOR &end,
                                                          const idx_t count) {
	if (count <= 1) {
		return;
	}
	if (begin.IsContiguous(count)) {
		auto *raw = &*begin;
		PdqSortFixedKeys(raw, raw + count);
		return;
	}
	if constexpr (HasFixedSimdSmallSort<SORT_KEY>::value) {
		static constexpr idx_t MAX_STACK_KEYS = 128;
		if (count <= MAX_STACK_KEYS) {
			SORT_KEY buffer[MAX_STACK_KEYS];
			auto it = begin;
			for (idx_t i = 0; i < count; i++, ++it) {
				buffer[i] = *it;
			}
			PdqSortFixedKeys(buffer, buffer + count);
			it = begin;
			for (idx_t i = 0; i < count; i++, ++it) {
				*it = buffer[i];
			}
			return;
		}
	}
	duckdb_pdqsort::pdqsort_branchless(begin, end);
}

//! Stable insertion sort for tiny top-level ranges (< 24 elements), preserving tie order on small queries.
template <class SORT_KEY, class ITERATOR>
inline void SortTinyBlockRangeStable(const ITERATOR &begin, const ITERATOR &end, const idx_t count) {
	if (count <= 1) {
		return;
	}
	if (begin.IsContiguous(count)) {
		auto *raw = &*begin;
		duckdb_pdqsort::pdqsort_detail::insertion_sort(raw, raw + count, std::less<SORT_KEY>());
		return;
	}
	duckdb_pdqsort::pdqsort_detail::insertion_sort(begin, end, std::less<SORT_KEY>());
}

} // namespace duckdb

#undef DUCKDB_SIMD_SORT_NEON
#undef DUCKDB_SIMD_SORT_AVX512
#undef DUCKDB_SIMD_SORT_AVX2
#undef DUCKDB_SIMD_SORT_NOINLINE
