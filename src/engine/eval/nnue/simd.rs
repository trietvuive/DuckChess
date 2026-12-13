//! SIMD-accelerated operations for quantized NNUE inference.
//!
//! Provides vectorized implementations for:
//! - Fused feature accumulation into a hidden-layer accumulator (`accumulate_features`)
//! - Single-pass multi-feature accumulator diffing for Finny table refreshes (`add_sub_many`)
//! - Elementwise `i16` vector add/sub and fused copy-update kernels (incremental accumulator updates)
//! - Overflow-free `SCReLU` dot products (`i64` accumulation) for arbitrary `i16` weights
//!   (`screlu_dot`, `screlu_dot_pair`)
//! - Fast `vpmaddwd` / `vmlal_s16` `SCReLU` dot products (`screlu_dot_fast`, `screlu_dot_pair_fast`)
//!   for quantized output weights satisfying `|w| <= MAX_FAST_WEIGHT` (`128`), keeping separate `i32`
//!   accumulators per perspective and widening to `i64` before horizontal reduction
//! - Overflow-free and fast `vpmaddwd` / `vmlal_s16` split-half `CReLU` `PairwiseMul` dot products
//!   (`pairwise_dot`, `pairwise_dot_fast`, `pairwise_dot_pair`, `pairwise_dot_pair_fast`) for NNUE v3
//!
//! Automatically selects the best available instruction set (with compile-time fast paths
//! when target features are enabled via `-C target-cpu=...`):
//! - `x86_64`: AVX-512 (`avx512bw` + `avx512vl`) -> AVX2 -> SSE4.1 -> scalar
//! - `aarch64`: NEON (always available on `AArch64`)
//! - Other: scalar fallback

use super::QA;

/// Maximum absolute output-layer weight supported by [`screlu_dot_fast`] and
/// [`screlu_dot_pair_fast`].
///
/// With `QA = 255`, `QA * 128 = 32_640 <= i16::MAX`, so the intermediate `i16`
/// product `clamp(a, 0, QA) * w` never overflows `i16` and the subsequent
/// `vpmaddwd` / `vmlal_s16` accumulation into `i32` lanes is exact.
#[allow(dead_code)]
pub const MAX_FAST_WEIGHT: i16 = 128;

/// Returns `true` if every weight satisfies `|w| <= MAX_FAST_WEIGHT`, making it
/// safe to evaluate with [`screlu_dot_fast`] and [`screlu_dot_pair_fast`].
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn weights_fit_fast(weights: &[i16]) -> bool {
    weights
        .iter()
        .all(|&w| (-MAX_FAST_WEIGHT..=MAX_FAST_WEIGHT).contains(&w))
}

/// Dispatch helper for `x86_64` following priority:
/// `avx512bw && avx512vl` -> `avx2` -> `sse4.1` -> `scalar`.
///
/// When higher instruction sets are enabled at compile time (e.g.
/// `-C target-cpu=x86-64-v4` or `native`), lower tiers and runtime CPUID
/// checks are eliminated at compile time for zero dispatch overhead.
#[cfg(target_arch = "x86_64")]
macro_rules! dispatch_x86 {
    ($fn_name:ident($($arg:expr),* $(,)?)) => {{
        #[cfg(all(target_feature = "avx512bw", target_feature = "avx512vl"))]
        {
            // SAFETY: avx512bw + avx512vl enabled at compile time; caller verified slice invariants.
            return unsafe { avx512::$fn_name($($arg),*) };
        }

        #[cfg(all(
            not(all(target_feature = "avx512bw", target_feature = "avx512vl")),
            target_feature = "avx2"
        ))]
        {
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                // SAFETY: avx512bw + avx512vl verified at runtime; caller verified slice invariants.
                return unsafe { avx512::$fn_name($($arg),*) };
            }
            // SAFETY: avx2 enabled at compile time; caller verified slice invariants.
            return unsafe { avx2::$fn_name($($arg),*) };
        }

        #[cfg(all(not(target_feature = "avx2"), target_feature = "sse4.1"))]
        {
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                // SAFETY: avx512bw + avx512vl verified at runtime; caller verified slice invariants.
                return unsafe { avx512::$fn_name($($arg),*) };
            }
            if is_x86_feature_detected!("avx2") {
                // SAFETY: avx2 verified at runtime; caller verified slice invariants.
                return unsafe { avx2::$fn_name($($arg),*) };
            }
            // SAFETY: sse4.1 enabled at compile time; caller verified slice invariants.
            return unsafe { sse41::$fn_name($($arg),*) };
        }

        #[cfg(not(target_feature = "sse4.1"))]
        {
            if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                // SAFETY: avx512bw + avx512vl verified at runtime; caller verified slice invariants.
                return unsafe { avx512::$fn_name($($arg),*) };
            }
            if is_x86_feature_detected!("avx2") {
                // SAFETY: avx2 verified at runtime; caller verified slice invariants.
                return unsafe { avx2::$fn_name($($arg),*) };
            }
            if is_x86_feature_detected!("sse4.1") {
                // SAFETY: sse4.1 verified at runtime; caller verified slice invariants.
                return unsafe { sse41::$fn_name($($arg),*) };
            }
            return scalar::$fn_name($($arg),*);
        }
    }};
}

/// Compute `dst = biases + sum_{f in features} ft_weights[f]` (wrapping `i16`).
#[inline]
pub fn accumulate_features<const H: usize>(
    dst: &mut [i16; H],
    biases: &[i16; H],
    ft_weights: &[[i16; H]],
    features: &[usize],
) {
    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(accumulate_features(dst, biases, ft_weights, features));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64.
        unsafe { neon::accumulate_features(dst, biases, ft_weights, features) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::accumulate_features(dst, biases, ft_weights, features);
}

/// Single-pass register-tiled accumulator diff:
/// `acc[i] = acc[i] + sum_{a in added} a[i] - sum_{r in removed} r[i]` (wrapping `i16`).
///
/// Updates `acc` in one memory pass over register-sized chunks (ideal for Finny table
/// refreshes where multiple pieces are added and removed at once).
///
/// # Panics
/// Panics if any slice in `added` or `removed` has length differing from `acc.len()`.
#[allow(dead_code)]
#[inline]
pub fn add_sub_many(acc: &mut [i16], added: &[&[i16]], removed: &[&[i16]]) {
    let len = acc.len();
    for a in added {
        assert_eq!(a.len(), len);
    }
    for r in removed {
        assert_eq!(r.len(), len);
    }
    if len == 0 || (added.is_empty() && removed.is_empty()) {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(add_sub_many(acc, added, removed));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::add_sub_many(acc, added, removed) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::add_sub_many(acc, added, removed);
}

/// Elementwise wrapping `dst[i] += src[i]` for `i16` slices.
///
/// # Panics
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn vec_add_i16(dst: &mut [i16], src: &[i16]) {
    assert_eq!(dst.len(), src.len());

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(vec_add(dst, src));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        unsafe { neon::vec_add(dst, src) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::vec_add(dst, src);
}

/// Elementwise wrapping `dst[i] -= src[i]` for `i16` slices.
///
/// # Panics
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn vec_sub_i16(dst: &mut [i16], src: &[i16]) {
    assert_eq!(dst.len(), src.len());

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(vec_sub(dst, src));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        unsafe { neon::vec_sub(dst, src) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::vec_sub(dst, src);
}

/// Fused single-pass `dst[i] = src[i] - sub[i] + add[i]` (wrapping `i16`).
///
/// Used for incremental updates on quiet moves and non-capture promotions.
///
/// # Panics
/// Panics if any slice length differs from `dst.len()`.
#[inline]
pub fn copy_sub_add_i16(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    assert_eq!(dst.len(), src.len());
    assert_eq!(dst.len(), sub.len());
    assert_eq!(dst.len(), add.len());

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(copy_sub_add(dst, src, sub, add));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::copy_sub_add(dst, src, sub, add) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::copy_sub_add(dst, src, sub, add);
}

/// Fused single-pass `dst[i] = src[i] - sub1[i] - sub2[i] + add[i]` (wrapping `i16`).
///
/// Used for incremental updates on captures, capture-promotions, and en passant.
///
/// # Panics
/// Panics if any slice length differs from `dst.len()`.
#[inline]
pub fn copy_sub_sub_add_i16(dst: &mut [i16], src: &[i16], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    assert_eq!(dst.len(), src.len());
    assert_eq!(dst.len(), sub1.len());
    assert_eq!(dst.len(), sub2.len());
    assert_eq!(dst.len(), add.len());

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(copy_sub_sub_add(dst, src, sub1, sub2, add));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::copy_sub_sub_add(dst, src, sub1, sub2, add) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::copy_sub_sub_add(dst, src, sub1, sub2, add);
}

/// Fused single-pass `dst[i] = src[i] - sub1[i] - sub2[i] + add1[i] + add2[i]` (wrapping `i16`).
///
/// Used for incremental updates on castling moves.
///
/// # Panics
/// Panics if any slice length differs from `dst.len()`.
#[inline]
pub fn copy_sub_sub_add_add_i16(
    dst: &mut [i16],
    src: &[i16],
    sub1: &[i16],
    sub2: &[i16],
    add1: &[i16],
    add2: &[i16],
) {
    assert_eq!(dst.len(), src.len());
    assert_eq!(dst.len(), sub1.len());
    assert_eq!(dst.len(), sub2.len());
    assert_eq!(dst.len(), add1.len());
    assert_eq!(dst.len(), add2.len());

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(copy_sub_sub_add_add(dst, src, sub1, sub2, add1, add2));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::copy_sub_sub_add_add(dst, src, sub1, sub2, add1, add2) };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::copy_sub_sub_add_add(dst, src, sub1, sub2, add1, add2);
}

/// Overflow-free `SCReLU` dot product: `sum(clamp(acc[i], 0, QA)^2 * weights[i])` in `i64`.
///
/// Safe for arbitrary `i16::MIN..=i16::MAX` weights and arbitrary slice lengths.
/// The result is at scale `QA^2 * QB`.
///
/// # Panics
/// Panics if `acc.len() != weights.len()`.
#[must_use]
#[inline]
pub fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
    assert_eq!(acc.len(), weights.len());

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(screlu_dot(acc, weights));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        unsafe { neon::screlu_dot(acc, weights) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::screlu_dot(acc, weights)
}

/// Fast `vpmaddwd` / `vmlal_s16` `SCReLU` dot product:
/// `sum(clamp(acc[i], 0, QA)^2 * weights[i])` in `i64`.
///
/// # Precondition
/// Every element of `weights` MUST satisfy `|w| <= MAX_FAST_WEIGHT` (`128`), which
/// can be verified once at network load time via [`weights_fit_fast`]. Overflow-free
/// for arbitrary slice lengths (periodic `i32 -> i64` widening prevents `i32` wrap).
///
/// # Panics
/// Panics if `acc.len() != weights.len()`.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn screlu_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
    assert_eq!(acc.len(), weights.len());
    debug_assert!(
        weights_fit_fast(weights),
        "screlu_dot_fast requires all weights within [-{MAX_FAST_WEIGHT}, {MAX_FAST_WEIGHT}]",
    );

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(screlu_dot_fast(acc, weights));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        unsafe { neon::screlu_dot_fast(acc, weights) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::screlu_dot(acc, weights)
}

/// Dual-perspective overflow-free `SCReLU` dot product:
/// `screlu_dot(us_acc, us_weights) + screlu_dot(them_acc, them_weights)` in `i64`.
///
/// Safe for arbitrary `i16::MIN..=i16::MAX` weights. For quantized networks verified
/// with [`weights_fit_fast`], prefer [`screlu_dot_pair_fast`].
///
/// # Panics
/// Panics if the four slices do not all have equal length.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn screlu_dot_pair(
    us_acc: &[i16],
    them_acc: &[i16],
    us_weights: &[i16],
    them_weights: &[i16],
) -> i64 {
    assert_eq!(us_acc.len(), them_acc.len());
    assert_eq!(us_acc.len(), us_weights.len());
    assert_eq!(us_acc.len(), them_weights.len());
    screlu_dot(us_acc, us_weights) + screlu_dot(them_acc, them_weights)
}

/// Fused dual-perspective fast `vpmaddwd` / `vmlal_s16` `SCReLU` dot product:
/// `sum(clamp(us[i], 0, QA)^2 * us_w[i] + clamp(them[i], 0, QA)^2 * them_w[i])` in `i64`.
///
/// Maintains separate `i32` accumulators per perspective and widens each perspective
/// to `i64` before horizontal reduction, keeping the `i32` path overflow-free up to
/// `HIDDEN_SIZE = 2048` per block (and arbitrarily long slices via block flushing).
///
/// # Precondition
/// Every element of `us_weights` and `them_weights` MUST satisfy
/// `|w| <= MAX_FAST_WEIGHT` (`128`), verified once at load time via [`weights_fit_fast`].
///
/// # Panics
/// Panics if the four slices do not all have equal length.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn screlu_dot_pair_fast(
    us_acc: &[i16],
    them_acc: &[i16],
    us_weights: &[i16],
    them_weights: &[i16],
) -> i64 {
    assert_eq!(us_acc.len(), them_acc.len());
    assert_eq!(us_acc.len(), us_weights.len());
    assert_eq!(us_acc.len(), them_weights.len());
    debug_assert!(
        weights_fit_fast(us_weights) && weights_fit_fast(them_weights),
        "screlu_dot_pair_fast requires all weights within [-{MAX_FAST_WEIGHT}, {MAX_FAST_WEIGHT}]",
    );

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(screlu_dot_pair_fast(
        us_acc,
        them_acc,
        us_weights,
        them_weights
    ));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::screlu_dot_pair_fast(us_acc, them_acc, us_weights, them_weights) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::screlu_dot_pair_fast(us_acc, them_acc, us_weights, them_weights)
}

/// Overflow-free split-half `CReLU` `PairwiseMul` dot product:
/// `sum_{i=0..half} clamp(acc[i], 0, QA) * clamp(acc[i + half], 0, QA) * weights[i]` in `i64`.
///
/// Safe for arbitrary `i16::MIN..=i16::MAX` weights and arbitrary slice lengths.
/// The result is at scale `QA^2 * QB`.
///
/// # Panics
/// Panics if `acc.len() != weights.len() * 2`.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn pairwise_dot(acc: &[i16], weights: &[i16]) -> i64 {
    assert_eq!(acc.len(), weights.len() * 2);

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(pairwise_dot(acc, weights));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted.
        unsafe { neon::pairwise_dot(acc, weights) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::pairwise_dot(acc, weights)
}

/// Fast `vpmaddwd` / `vmlal_s16` split-half `CReLU` `PairwiseMul` dot product:
/// `sum_{i=0..half} clamp(acc[i], 0, QA) * clamp(acc[i + half], 0, QA) * weights[i]` in `i64`.
///
/// # Precondition
/// Every element of `weights` MUST satisfy `|w| <= MAX_FAST_WEIGHT` (`128`), verified once
/// at load time via [`weights_fit_fast`]. Overflow-free for arbitrary slice lengths.
///
/// # Panics
/// Panics if `acc.len() != weights.len() * 2`.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn pairwise_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
    assert_eq!(acc.len(), weights.len() * 2);
    debug_assert!(
        weights_fit_fast(weights),
        "pairwise_dot_fast requires all weights within [-{MAX_FAST_WEIGHT}, {MAX_FAST_WEIGHT}]",
    );

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(pairwise_dot_fast(acc, weights));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted.
        unsafe { neon::pairwise_dot_fast(acc, weights) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::pairwise_dot(acc, weights)
}

/// Dual-perspective overflow-free split-half `CReLU` `PairwiseMul` dot product:
/// `pairwise_dot(us_acc, us_weights) + pairwise_dot(them_acc, them_weights)` in `i64`.
///
/// Safe for arbitrary `i16::MIN..=i16::MAX` weights. For quantized networks verified
/// with [`weights_fit_fast`], prefer [`pairwise_dot_pair_fast`].
///
/// # Panics
/// Panics if `us_acc.len() != them_acc.len()`, `us_weights.len() != them_weights.len()`,
/// or `us_acc.len() != us_weights.len() * 2`.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn pairwise_dot_pair(
    us_acc: &[i16],
    them_acc: &[i16],
    us_weights: &[i16],
    them_weights: &[i16],
) -> i64 {
    assert_eq!(us_acc.len(), them_acc.len());
    assert_eq!(us_weights.len(), them_weights.len());
    assert_eq!(us_acc.len(), us_weights.len() * 2);
    pairwise_dot(us_acc, us_weights) + pairwise_dot(them_acc, them_weights)
}

/// Fused dual-perspective fast `vpmaddwd` / `vmlal_s16` split-half `CReLU` `PairwiseMul`
/// dot product:
/// `sum_{i=0..half} (clamp(us[i], 0, QA) * clamp(us[i + half], 0, QA) * us_w[i]`
/// `               + clamp(them[i], 0, QA) * clamp(them[i + half], 0, QA) * them_w[i])` in `i64`.
///
/// Uses the exact overflow-safe `i16` intermediate `(clamp(a, 0, QA) * w) * clamp(b, 0, QA)`
/// (`|clamp(a, 0, QA) * w| <= 255 * 128 = 32,640 <= i16::MAX`) accumulated via `vpmaddwd` /
/// `vmlal_s16` into separate per-perspective `i32` accumulators with periodic `i64` widening.
///
/// # Precondition
/// Every element of `us_weights` and `them_weights` MUST satisfy
/// `|w| <= MAX_FAST_WEIGHT` (`128`), verified once at load time via [`weights_fit_fast`].
///
/// # Panics
/// Panics if `us_acc.len() != them_acc.len()`, `us_weights.len() != them_weights.len()`,
/// or `us_acc.len() != us_weights.len() * 2`.
#[allow(dead_code)]
#[must_use]
#[inline]
pub fn pairwise_dot_pair_fast(
    us_acc: &[i16],
    them_acc: &[i16],
    us_weights: &[i16],
    them_weights: &[i16],
) -> i64 {
    assert_eq!(us_acc.len(), them_acc.len());
    assert_eq!(us_weights.len(), them_weights.len());
    assert_eq!(us_acc.len(), us_weights.len() * 2);
    debug_assert!(
        weights_fit_fast(us_weights) && weights_fit_fast(them_weights),
        "pairwise_dot_pair_fast requires all weights within [-{MAX_FAST_WEIGHT}, {MAX_FAST_WEIGHT}]",
    );

    #[cfg(target_arch = "x86_64")]
    dispatch_x86!(pairwise_dot_pair_fast(
        us_acc,
        them_acc,
        us_weights,
        them_weights
    ));

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted.
        unsafe { neon::pairwise_dot_pair_fast(us_acc, them_acc, us_weights, them_weights) }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    scalar::pairwise_dot_pair_fast(us_acc, them_acc, us_weights, them_weights)
}

#[cfg(any(
    all(target_arch = "x86_64", not(target_feature = "sse4.1")),
    not(any(target_arch = "x86_64", target_arch = "aarch64")),
    test
))]
mod scalar {
    use super::QA;

    pub fn accumulate_features<const H: usize>(
        dst: &mut [i16; H],
        biases: &[i16; H],
        ft_weights: &[[i16; H]],
        features: &[usize],
    ) {
        *dst = *biases;
        for &f in features {
            vec_add(dst, &ft_weights[f]);
        }
    }

    #[allow(dead_code)]
    pub fn add_sub_many(acc: &mut [i16], added: &[&[i16]], removed: &[&[i16]]) {
        for a in added {
            vec_add(acc, a);
        }
        for r in removed {
            vec_sub(acc, r);
        }
    }

    pub fn vec_add(dst: &mut [i16], src: &[i16]) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = d.wrapping_add(s);
        }
    }

    pub fn vec_sub(dst: &mut [i16], src: &[i16]) {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = d.wrapping_sub(s);
        }
    }

    pub fn copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
        let len = dst.len();
        let src = &src[..len];
        let sub = &sub[..len];
        let add = &add[..len];
        for i in 0..len {
            dst[i] = src[i].wrapping_sub(sub[i]).wrapping_add(add[i]);
        }
    }

    pub fn copy_sub_sub_add(dst: &mut [i16], src: &[i16], sub1: &[i16], sub2: &[i16], add: &[i16]) {
        let len = dst.len();
        let src = &src[..len];
        let sub1 = &sub1[..len];
        let sub2 = &sub2[..len];
        let add = &add[..len];
        for i in 0..len {
            dst[i] = src[i]
                .wrapping_sub(sub1[i])
                .wrapping_sub(sub2[i])
                .wrapping_add(add[i]);
        }
    }

    pub fn copy_sub_sub_add_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add1: &[i16],
        add2: &[i16],
    ) {
        let len = dst.len();
        let src = &src[..len];
        let sub1 = &sub1[..len];
        let sub2 = &sub2[..len];
        let add1 = &add1[..len];
        let add2 = &add2[..len];
        for i in 0..len {
            dst[i] = src[i]
                .wrapping_sub(sub1[i])
                .wrapping_sub(sub2[i])
                .wrapping_add(add1[i])
                .wrapping_add(add2[i]);
        }
    }

    pub fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        let mut sum = 0i64;
        for (&a, &w) in acc.iter().zip(weights) {
            let clamped = i64::from(a.clamp(0, QA));
            sum += clamped * clamped * i64::from(w);
        }
        sum
    }

    #[allow(dead_code)]
    #[inline]
    pub fn screlu_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        screlu_dot(acc, weights)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn screlu_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        screlu_dot(us_acc, us_weights) + screlu_dot(them_acc, them_weights)
    }

    #[allow(dead_code)]
    pub fn pairwise_dot(acc: &[i16], weights: &[i16]) -> i64 {
        let half = weights.len();
        let (lo, hi) = acc.split_at(half);
        let mut sum = 0i64;
        for i in 0..half {
            let ca = i64::from(lo[i].clamp(0, QA));
            let cb = i64::from(hi[i].clamp(0, QA));
            sum += ca * cb * i64::from(weights[i]);
        }
        sum
    }

    #[allow(dead_code)]
    #[inline]
    pub fn pairwise_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        pairwise_dot(acc, weights)
    }

    #[allow(dead_code)]
    #[inline]
    pub fn pairwise_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        pairwise_dot(us_acc, us_weights) + pairwise_dot(them_acc, them_weights)
    }
}

#[cfg(any(
    all(target_arch = "x86_64", not(target_feature = "avx2")),
    all(target_arch = "x86_64", test)
))]
mod sse41 {
    use std::arch::x86_64::{
        __m128i, _mm_add_epi16, _mm_add_epi32, _mm_add_epi64, _mm_cvtepi32_epi64,
        _mm_cvtsi128_si64, _mm_loadu_si128, _mm_madd_epi16, _mm_max_epi16, _mm_min_epi16,
        _mm_mul_epi32, _mm_mullo_epi16, _mm_set1_epi16, _mm_setzero_si128, _mm_srai_epi16,
        _mm_srli_epi64, _mm_srli_si128, _mm_storeu_si128, _mm_sub_epi16, _mm_unpackhi_epi16,
        _mm_unpackhi_epi64, _mm_unpacklo_epi16,
    };

    use super::{MAX_FAST_WEIGHT, QA};

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn accumulate_features<const H: usize>(
        dst: &mut [i16; H],
        biases: &[i16; H],
        ft_weights: &[[i16; H]],
        features: &[usize],
    ) {
        const CHUNK: usize = 64; // 8 x 8 i16 lanes in 8 XMM registers
        let mut offset = 0;

        while offset + CHUNK <= H {
            // SAFETY: offset + 64 <= H; ft_weights[f] is bounds-checked.
            unsafe {
                let b_ptr = biases.as_ptr().add(offset);
                let mut r0 = _mm_loadu_si128(b_ptr.cast());
                let mut r1 = _mm_loadu_si128(b_ptr.add(8).cast());
                let mut r2 = _mm_loadu_si128(b_ptr.add(16).cast());
                let mut r3 = _mm_loadu_si128(b_ptr.add(24).cast());
                let mut r4 = _mm_loadu_si128(b_ptr.add(32).cast());
                let mut r5 = _mm_loadu_si128(b_ptr.add(40).cast());
                let mut r6 = _mm_loadu_si128(b_ptr.add(48).cast());
                let mut r7 = _mm_loadu_si128(b_ptr.add(56).cast());

                for &f in features {
                    let w_ptr = ft_weights[f].as_ptr().add(offset);
                    r0 = _mm_add_epi16(r0, _mm_loadu_si128(w_ptr.cast()));
                    r1 = _mm_add_epi16(r1, _mm_loadu_si128(w_ptr.add(8).cast()));
                    r2 = _mm_add_epi16(r2, _mm_loadu_si128(w_ptr.add(16).cast()));
                    r3 = _mm_add_epi16(r3, _mm_loadu_si128(w_ptr.add(24).cast()));
                    r4 = _mm_add_epi16(r4, _mm_loadu_si128(w_ptr.add(32).cast()));
                    r5 = _mm_add_epi16(r5, _mm_loadu_si128(w_ptr.add(40).cast()));
                    r6 = _mm_add_epi16(r6, _mm_loadu_si128(w_ptr.add(48).cast()));
                    r7 = _mm_add_epi16(r7, _mm_loadu_si128(w_ptr.add(56).cast()));
                }

                let d_ptr = dst.as_mut_ptr().add(offset);
                _mm_storeu_si128(d_ptr.cast(), r0);
                _mm_storeu_si128(d_ptr.add(8).cast(), r1);
                _mm_storeu_si128(d_ptr.add(16).cast(), r2);
                _mm_storeu_si128(d_ptr.add(24).cast(), r3);
                _mm_storeu_si128(d_ptr.add(32).cast(), r4);
                _mm_storeu_si128(d_ptr.add(40).cast(), r5);
                _mm_storeu_si128(d_ptr.add(48).cast(), r6);
                _mm_storeu_si128(d_ptr.add(56).cast(), r7);
            }
            offset += CHUNK;
        }
        while offset + 8 <= H {
            // SAFETY: offset + 8 <= H; ft_weights[f] is bounds-checked.
            unsafe {
                let mut r0 = _mm_loadu_si128(biases.as_ptr().add(offset).cast());
                for &f in features {
                    r0 = _mm_add_epi16(
                        r0,
                        _mm_loadu_si128(ft_weights[f].as_ptr().add(offset).cast()),
                    );
                }
                _mm_storeu_si128(dst.as_mut_ptr().add(offset).cast(), r0);
            }
            offset += 8;
        }
        while offset < H {
            let mut v = biases[offset];
            for &f in features {
                v = v.wrapping_add(ft_weights[f][offset]);
            }
            dst[offset] = v;
            offset += 1;
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn add_sub_many(acc: &mut [i16], added: &[&[i16]], removed: &[&[i16]]) {
        let len = acc.len();
        let acc_ptr = acc.as_mut_ptr();
        let mut offset = 0;

        while offset + 64 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 64 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm_loadu_si128(p.cast());
                let mut r1 = _mm_loadu_si128(p.add(8).cast());
                let mut r2 = _mm_loadu_si128(p.add(16).cast());
                let mut r3 = _mm_loadu_si128(p.add(24).cast());
                let mut r4 = _mm_loadu_si128(p.add(32).cast());
                let mut r5 = _mm_loadu_si128(p.add(40).cast());
                let mut r6 = _mm_loadu_si128(p.add(48).cast());
                let mut r7 = _mm_loadu_si128(p.add(56).cast());

                for a in added {
                    let ap = a.as_ptr().add(offset);
                    r0 = _mm_add_epi16(r0, _mm_loadu_si128(ap.cast()));
                    r1 = _mm_add_epi16(r1, _mm_loadu_si128(ap.add(8).cast()));
                    r2 = _mm_add_epi16(r2, _mm_loadu_si128(ap.add(16).cast()));
                    r3 = _mm_add_epi16(r3, _mm_loadu_si128(ap.add(24).cast()));
                    r4 = _mm_add_epi16(r4, _mm_loadu_si128(ap.add(32).cast()));
                    r5 = _mm_add_epi16(r5, _mm_loadu_si128(ap.add(40).cast()));
                    r6 = _mm_add_epi16(r6, _mm_loadu_si128(ap.add(48).cast()));
                    r7 = _mm_add_epi16(r7, _mm_loadu_si128(ap.add(56).cast()));
                }
                for r in removed {
                    let rp = r.as_ptr().add(offset);
                    r0 = _mm_sub_epi16(r0, _mm_loadu_si128(rp.cast()));
                    r1 = _mm_sub_epi16(r1, _mm_loadu_si128(rp.add(8).cast()));
                    r2 = _mm_sub_epi16(r2, _mm_loadu_si128(rp.add(16).cast()));
                    r3 = _mm_sub_epi16(r3, _mm_loadu_si128(rp.add(24).cast()));
                    r4 = _mm_sub_epi16(r4, _mm_loadu_si128(rp.add(32).cast()));
                    r5 = _mm_sub_epi16(r5, _mm_loadu_si128(rp.add(40).cast()));
                    r6 = _mm_sub_epi16(r6, _mm_loadu_si128(rp.add(48).cast()));
                    r7 = _mm_sub_epi16(r7, _mm_loadu_si128(rp.add(56).cast()));
                }

                _mm_storeu_si128(p.cast(), r0);
                _mm_storeu_si128(p.add(8).cast(), r1);
                _mm_storeu_si128(p.add(16).cast(), r2);
                _mm_storeu_si128(p.add(24).cast(), r3);
                _mm_storeu_si128(p.add(32).cast(), r4);
                _mm_storeu_si128(p.add(40).cast(), r5);
                _mm_storeu_si128(p.add(48).cast(), r6);
                _mm_storeu_si128(p.add(56).cast(), r7);
            }
            offset += 64;
        }
        while offset + 8 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 8 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm_loadu_si128(p.cast());
                for a in added {
                    r0 = _mm_add_epi16(r0, _mm_loadu_si128(a.as_ptr().add(offset).cast()));
                }
                for r in removed {
                    r0 = _mm_sub_epi16(r0, _mm_loadu_si128(r.as_ptr().add(offset).cast()));
                }
                _mm_storeu_si128(p.cast(), r0);
            }
            offset += 8;
        }
        while offset < len {
            // SAFETY: caller ensures all slices have length == len and offset < len.
            unsafe {
                let mut v = *acc.get_unchecked(offset);
                for a in added {
                    v = v.wrapping_add(*a.get_unchecked(offset));
                }
                for r in removed {
                    v = v.wrapping_sub(*r.get_unchecked(offset));
                }
                *acc.get_unchecked_mut(offset) = v;
            }
            offset += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn vec_add(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 32 <= len.
            unsafe {
                let v0 = _mm_add_epi16(
                    _mm_loadu_si128(dst_ptr.add(i).cast()),
                    _mm_loadu_si128(src_ptr.add(i).cast()),
                );
                let v1 = _mm_add_epi16(
                    _mm_loadu_si128(dst_ptr.add(i + 8).cast()),
                    _mm_loadu_si128(src_ptr.add(i + 8).cast()),
                );
                let v2 = _mm_add_epi16(
                    _mm_loadu_si128(dst_ptr.add(i + 16).cast()),
                    _mm_loadu_si128(src_ptr.add(i + 16).cast()),
                );
                let v3 = _mm_add_epi16(
                    _mm_loadu_si128(dst_ptr.add(i + 24).cast()),
                    _mm_loadu_si128(src_ptr.add(i + 24).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v0);
                _mm_storeu_si128(dst_ptr.add(i + 8).cast(), v1);
                _mm_storeu_si128(dst_ptr.add(i + 16).cast(), v2);
                _mm_storeu_si128(dst_ptr.add(i + 24).cast(), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 8 <= len.
            unsafe {
                let a = _mm_loadu_si128(dst_ptr.add(i).cast());
                let b = _mm_loadu_si128(src_ptr.add(i).cast());
                _mm_storeu_si128(dst_ptr.add(i).cast(), _mm_add_epi16(a, b));
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_add(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn vec_sub(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 32 <= len.
            unsafe {
                let v0 = _mm_sub_epi16(
                    _mm_loadu_si128(dst_ptr.add(i).cast()),
                    _mm_loadu_si128(src_ptr.add(i).cast()),
                );
                let v1 = _mm_sub_epi16(
                    _mm_loadu_si128(dst_ptr.add(i + 8).cast()),
                    _mm_loadu_si128(src_ptr.add(i + 8).cast()),
                );
                let v2 = _mm_sub_epi16(
                    _mm_loadu_si128(dst_ptr.add(i + 16).cast()),
                    _mm_loadu_si128(src_ptr.add(i + 16).cast()),
                );
                let v3 = _mm_sub_epi16(
                    _mm_loadu_si128(dst_ptr.add(i + 24).cast()),
                    _mm_loadu_si128(src_ptr.add(i + 24).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v0);
                _mm_storeu_si128(dst_ptr.add(i + 8).cast(), v1);
                _mm_storeu_si128(dst_ptr.add(i + 16).cast(), v2);
                _mm_storeu_si128(dst_ptr.add(i + 24).cast(), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 8 <= len.
            unsafe {
                let a = _mm_loadu_si128(dst_ptr.add(i).cast());
                let b = _mm_loadu_si128(src_ptr.add(i).cast());
                _mm_storeu_si128(dst_ptr.add(i).cast(), _mm_sub_epi16(a, b));
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_sub(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub_ptr = sub.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v0 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(src_ptr.add(i).cast()),
                        _mm_loadu_si128(sub_ptr.add(i).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i).cast()),
                );
                let v1 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(src_ptr.add(i + 8).cast()),
                        _mm_loadu_si128(sub_ptr.add(i + 8).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i + 8).cast()),
                );
                let v2 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(src_ptr.add(i + 16).cast()),
                        _mm_loadu_si128(sub_ptr.add(i + 16).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i + 16).cast()),
                );
                let v3 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(src_ptr.add(i + 24).cast()),
                        _mm_loadu_si128(sub_ptr.add(i + 24).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i + 24).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v0);
                _mm_storeu_si128(dst_ptr.add(i + 8).cast(), v1);
                _mm_storeu_si128(dst_ptr.add(i + 16).cast(), v2);
                _mm_storeu_si128(dst_ptr.add(i + 24).cast(), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 8 <= len.
            unsafe {
                let v = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_loadu_si128(src_ptr.add(i).cast()),
                        _mm_loadu_si128(sub_ptr.add(i).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn copy_sub_sub_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v0 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_sub_epi16(
                            _mm_loadu_si128(src_ptr.add(i).cast()),
                            _mm_loadu_si128(sub1_ptr.add(i).cast()),
                        ),
                        _mm_loadu_si128(sub2_ptr.add(i).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i).cast()),
                );
                let v1 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_sub_epi16(
                            _mm_loadu_si128(src_ptr.add(i + 8).cast()),
                            _mm_loadu_si128(sub1_ptr.add(i + 8).cast()),
                        ),
                        _mm_loadu_si128(sub2_ptr.add(i + 8).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i + 8).cast()),
                );
                let v2 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_sub_epi16(
                            _mm_loadu_si128(src_ptr.add(i + 16).cast()),
                            _mm_loadu_si128(sub1_ptr.add(i + 16).cast()),
                        ),
                        _mm_loadu_si128(sub2_ptr.add(i + 16).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i + 16).cast()),
                );
                let v3 = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_sub_epi16(
                            _mm_loadu_si128(src_ptr.add(i + 24).cast()),
                            _mm_loadu_si128(sub1_ptr.add(i + 24).cast()),
                        ),
                        _mm_loadu_si128(sub2_ptr.add(i + 24).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i + 24).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v0);
                _mm_storeu_si128(dst_ptr.add(i + 8).cast(), v1);
                _mm_storeu_si128(dst_ptr.add(i + 16).cast(), v2);
                _mm_storeu_si128(dst_ptr.add(i + 24).cast(), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 8 <= len.
            unsafe {
                let v = _mm_add_epi16(
                    _mm_sub_epi16(
                        _mm_sub_epi16(
                            _mm_loadu_si128(src_ptr.add(i).cast()),
                            _mm_loadu_si128(sub1_ptr.add(i).cast()),
                        ),
                        _mm_loadu_si128(sub2_ptr.add(i).cast()),
                    ),
                    _mm_loadu_si128(add_ptr.add(i).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn copy_sub_sub_add_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add1: &[i16],
        add2: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add1_ptr = add1.as_ptr();
        let add2_ptr = add2.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v0 = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_sub_epi16(
                            _mm_sub_epi16(
                                _mm_loadu_si128(src_ptr.add(i).cast()),
                                _mm_loadu_si128(sub1_ptr.add(i).cast()),
                            ),
                            _mm_loadu_si128(sub2_ptr.add(i).cast()),
                        ),
                        _mm_loadu_si128(add1_ptr.add(i).cast()),
                    ),
                    _mm_loadu_si128(add2_ptr.add(i).cast()),
                );
                let v1 = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_sub_epi16(
                            _mm_sub_epi16(
                                _mm_loadu_si128(src_ptr.add(i + 8).cast()),
                                _mm_loadu_si128(sub1_ptr.add(i + 8).cast()),
                            ),
                            _mm_loadu_si128(sub2_ptr.add(i + 8).cast()),
                        ),
                        _mm_loadu_si128(add1_ptr.add(i + 8).cast()),
                    ),
                    _mm_loadu_si128(add2_ptr.add(i + 8).cast()),
                );
                let v2 = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_sub_epi16(
                            _mm_sub_epi16(
                                _mm_loadu_si128(src_ptr.add(i + 16).cast()),
                                _mm_loadu_si128(sub1_ptr.add(i + 16).cast()),
                            ),
                            _mm_loadu_si128(sub2_ptr.add(i + 16).cast()),
                        ),
                        _mm_loadu_si128(add1_ptr.add(i + 16).cast()),
                    ),
                    _mm_loadu_si128(add2_ptr.add(i + 16).cast()),
                );
                let v3 = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_sub_epi16(
                            _mm_sub_epi16(
                                _mm_loadu_si128(src_ptr.add(i + 24).cast()),
                                _mm_loadu_si128(sub1_ptr.add(i + 24).cast()),
                            ),
                            _mm_loadu_si128(sub2_ptr.add(i + 24).cast()),
                        ),
                        _mm_loadu_si128(add1_ptr.add(i + 24).cast()),
                    ),
                    _mm_loadu_si128(add2_ptr.add(i + 24).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v0);
                _mm_storeu_si128(dst_ptr.add(i + 8).cast(), v1);
                _mm_storeu_si128(dst_ptr.add(i + 16).cast(), v2);
                _mm_storeu_si128(dst_ptr.add(i + 24).cast(), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 8 <= len.
            unsafe {
                let v = _mm_add_epi16(
                    _mm_add_epi16(
                        _mm_sub_epi16(
                            _mm_sub_epi16(
                                _mm_loadu_si128(src_ptr.add(i).cast()),
                                _mm_loadu_si128(sub1_ptr.add(i).cast()),
                            ),
                            _mm_loadu_si128(sub2_ptr.add(i).cast()),
                        ),
                        _mm_loadu_si128(add1_ptr.add(i).cast()),
                    ),
                    _mm_loadu_si128(add2_ptr.add(i).cast()),
                );
                _mm_storeu_si128(dst_ptr.add(i).cast(), v);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add1.get_unchecked(i))
                    .wrapping_add(*add2.get_unchecked(i));
            }
            i += 1;
        }
    }

    /// Overflow-free `SCReLU` dot product accumulating directly into `i64` lanes via `pmuldq`.
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        const { assert!(QA >= 0 && (QA as u32) * (QA as u32) <= u16::MAX as u32) };

        let len = acc.len();
        let mut sum0 = _mm_setzero_si128();
        let mut sum1 = _mm_setzero_si128();
        let mut sum2 = _mm_setzero_si128();
        let mut sum3 = _mm_setzero_si128();
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA);

        let mut i = 0;
        while i + 8 <= len {
            // SAFETY: caller ensures acc.len() == weights.len() and i + 8 <= len.
            unsafe {
                let a = _mm_loadu_si128(acc.as_ptr().add(i).cast());
                let w = _mm_loadu_si128(weights.as_ptr().add(i).cast());
                let clamped = _mm_min_epi16(_mm_max_epi16(a, zero), qa);

                let sq = _mm_mullo_epi16(clamped, clamped);
                let w_sign = _mm_srai_epi16(w, 15);

                let sq_lo = _mm_unpacklo_epi16(sq, zero);
                let w_lo = _mm_unpacklo_epi16(w, w_sign);
                sum0 = _mm_add_epi64(sum0, _mm_mul_epi32(sq_lo, w_lo));
                sum1 = _mm_add_epi64(
                    sum1,
                    _mm_mul_epi32(_mm_srli_epi64(sq_lo, 32), _mm_srli_epi64(w_lo, 32)),
                );

                let sq_hi = _mm_unpackhi_epi16(sq, zero);
                let w_hi = _mm_unpackhi_epi16(w, w_sign);
                sum2 = _mm_add_epi64(sum2, _mm_mul_epi32(sq_hi, w_hi));
                sum3 = _mm_add_epi64(
                    sum3,
                    _mm_mul_epi32(_mm_srli_epi64(sq_hi, 32), _mm_srli_epi64(w_hi, 32)),
                );
            }
            i += 8;
        }

        let sum = _mm_add_epi64(_mm_add_epi64(sum0, sum1), _mm_add_epi64(sum2, sum3));
        let mut result = hsum_epi64(sum);

        while i < len {
            // SAFETY: caller ensures acc.len() == weights.len() and i < len.
            let (a, w) = unsafe { (*acc.get_unchecked(i), *weights.get_unchecked(i)) };
            let c = i64::from(a.clamp(0, QA));
            result += c * c * i64::from(w);
            i += 1;
        }
        result
    }

    /// Fast `pmaddwd` `SCReLU` dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn screlu_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 2 XMM accumulators = 8 i32 lanes -> 1024 / 8 = 128 neurons/lane (<= 1.07e9 < i32::MAX).
        const BLOCK: usize = 1024;

        let len = acc.len();
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 8 <= len {
            let block_end = (i + BLOCK).min(len);
            let mut sum0 = _mm_setzero_si128();
            let mut sum1 = _mm_setzero_si128();

            while i + 16 <= block_end {
                // SAFETY: caller ensures acc.len() == weights.len() and i + 16 <= len.
                unsafe {
                    let a0 = _mm_loadu_si128(acc.as_ptr().add(i).cast());
                    let w0 = _mm_loadu_si128(weights.as_ptr().add(i).cast());
                    let c0 = _mm_min_epi16(_mm_max_epi16(a0, zero), qa);
                    let vw0 = _mm_mullo_epi16(c0, w0);
                    sum0 = _mm_add_epi32(sum0, _mm_madd_epi16(vw0, c0));

                    let a1 = _mm_loadu_si128(acc.as_ptr().add(i + 8).cast());
                    let w1 = _mm_loadu_si128(weights.as_ptr().add(i + 8).cast());
                    let c1 = _mm_min_epi16(_mm_max_epi16(a1, zero), qa);
                    let vw1 = _mm_mullo_epi16(c1, w1);
                    sum1 = _mm_add_epi32(sum1, _mm_madd_epi16(vw1, c1));
                }
                i += 16;
            }
            while i + 8 <= block_end {
                // SAFETY: caller ensures acc.len() == weights.len() and i + 8 <= len.
                unsafe {
                    let a = _mm_loadu_si128(acc.as_ptr().add(i).cast());
                    let w = _mm_loadu_si128(weights.as_ptr().add(i).cast());
                    let c = _mm_min_epi16(_mm_max_epi16(a, zero), qa);
                    let vw = _mm_mullo_epi16(c, w);
                    sum0 = _mm_add_epi32(sum0, _mm_madd_epi16(vw, c));
                }
                i += 8;
            }

            total += hsum_epi32_as_i64(sum0) + hsum_epi32_as_i64(sum1);
        }

        while i < len {
            // SAFETY: caller ensures acc.len() == weights.len() and i < len.
            let (a, w) = unsafe { (*acc.get_unchecked(i), *weights.get_unchecked(i)) };
            let c = i64::from(a.clamp(0, QA));
            total += c * c * i64::from(w);
            i += 1;
        }
        total
    }

    /// Fused dual-perspective `pmaddwd` `SCReLU` dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn screlu_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 1024;

        let len = us_acc.len();
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 8 <= len {
            let block_end = (i + BLOCK).min(len);
            let mut us0 = _mm_setzero_si128();
            let mut us1 = _mm_setzero_si128();
            let mut them0 = _mm_setzero_si128();
            let mut them1 = _mm_setzero_si128();

            while i + 16 <= block_end {
                // SAFETY: caller ensures all four slice lengths == len and i + 16 <= len.
                unsafe {
                    let ua0 = _mm_loadu_si128(us_acc.as_ptr().add(i).cast());
                    let uw0 = _mm_loadu_si128(us_weights.as_ptr().add(i).cast());
                    let uc0 = _mm_min_epi16(_mm_max_epi16(ua0, zero), qa);
                    us0 = _mm_add_epi32(us0, _mm_madd_epi16(_mm_mullo_epi16(uc0, uw0), uc0));

                    let ta0 = _mm_loadu_si128(them_acc.as_ptr().add(i).cast());
                    let tw0 = _mm_loadu_si128(them_weights.as_ptr().add(i).cast());
                    let tc0 = _mm_min_epi16(_mm_max_epi16(ta0, zero), qa);
                    them0 = _mm_add_epi32(them0, _mm_madd_epi16(_mm_mullo_epi16(tc0, tw0), tc0));

                    let ua1 = _mm_loadu_si128(us_acc.as_ptr().add(i + 8).cast());
                    let uw1 = _mm_loadu_si128(us_weights.as_ptr().add(i + 8).cast());
                    let uc1 = _mm_min_epi16(_mm_max_epi16(ua1, zero), qa);
                    us1 = _mm_add_epi32(us1, _mm_madd_epi16(_mm_mullo_epi16(uc1, uw1), uc1));

                    let ta1 = _mm_loadu_si128(them_acc.as_ptr().add(i + 8).cast());
                    let tw1 = _mm_loadu_si128(them_weights.as_ptr().add(i + 8).cast());
                    let tc1 = _mm_min_epi16(_mm_max_epi16(ta1, zero), qa);
                    them1 = _mm_add_epi32(them1, _mm_madd_epi16(_mm_mullo_epi16(tc1, tw1), tc1));
                }
                i += 16;
            }
            while i + 8 <= block_end {
                // SAFETY: caller ensures all four slice lengths == len and i + 8 <= len.
                unsafe {
                    let ua = _mm_loadu_si128(us_acc.as_ptr().add(i).cast());
                    let uw = _mm_loadu_si128(us_weights.as_ptr().add(i).cast());
                    let uc = _mm_min_epi16(_mm_max_epi16(ua, zero), qa);
                    us0 = _mm_add_epi32(us0, _mm_madd_epi16(_mm_mullo_epi16(uc, uw), uc));

                    let ta = _mm_loadu_si128(them_acc.as_ptr().add(i).cast());
                    let tw = _mm_loadu_si128(them_weights.as_ptr().add(i).cast());
                    let tc = _mm_min_epi16(_mm_max_epi16(ta, zero), qa);
                    them0 = _mm_add_epi32(them0, _mm_madd_epi16(_mm_mullo_epi16(tc, tw), tc));
                }
                i += 8;
            }

            total += hsum_epi32_as_i64(us0)
                + hsum_epi32_as_i64(us1)
                + hsum_epi32_as_i64(them0)
                + hsum_epi32_as_i64(them1);
        }

        while i < len {
            // SAFETY: caller ensures all four slice lengths == len and i < len.
            let (ua, uw, ta, tw) = unsafe {
                (
                    *us_acc.get_unchecked(i),
                    *us_weights.get_unchecked(i),
                    *them_acc.get_unchecked(i),
                    *them_weights.get_unchecked(i),
                )
            };
            let uc = i64::from(ua.clamp(0, QA));
            let tc = i64::from(ta.clamp(0, QA));
            total += uc * uc * i64::from(uw) + tc * tc * i64::from(tw);
            i += 1;
        }
        total
    }

    /// Overflow-free split-half `CReLU` `PairwiseMul` dot product accumulating into `i64` via `pmuldq`.
    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn pairwise_dot(acc: &[i16], weights: &[i16]) -> i64 {
        const { assert!(QA >= 0 && (QA as u32) * (QA as u32) <= u16::MAX as u32) };

        let half = weights.len();
        let lo_ptr = acc.as_ptr();
        // SAFETY: caller ensures acc.len() == 2 * half.
        let hi_ptr = unsafe { acc.as_ptr().add(half) };
        let w_ptr = weights.as_ptr();

        let mut sum0 = _mm_setzero_si128();
        let mut sum1 = _mm_setzero_si128();
        let mut sum2 = _mm_setzero_si128();
        let mut sum3 = _mm_setzero_si128();
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA);

        let mut i = 0;
        while i + 8 <= half {
            // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i + 8 <= half.
            unsafe {
                let a = _mm_loadu_si128(lo_ptr.add(i).cast());
                let b = _mm_loadu_si128(hi_ptr.add(i).cast());
                let w = _mm_loadu_si128(w_ptr.add(i).cast());
                let ca = _mm_min_epi16(_mm_max_epi16(a, zero), qa);
                let cb = _mm_min_epi16(_mm_max_epi16(b, zero), qa);

                // ca, cb in [0, QA], so ca * cb fits exactly in u16 (<= 65025).
                let prod = _mm_mullo_epi16(ca, cb);
                let w_sign = _mm_srai_epi16(w, 15);

                let prod_lo = _mm_unpacklo_epi16(prod, zero);
                let w_lo = _mm_unpacklo_epi16(w, w_sign);
                sum0 = _mm_add_epi64(sum0, _mm_mul_epi32(prod_lo, w_lo));
                sum1 = _mm_add_epi64(
                    sum1,
                    _mm_mul_epi32(_mm_srli_epi64(prod_lo, 32), _mm_srli_epi64(w_lo, 32)),
                );

                let prod_hi = _mm_unpackhi_epi16(prod, zero);
                let w_hi = _mm_unpackhi_epi16(w, w_sign);
                sum2 = _mm_add_epi64(sum2, _mm_mul_epi32(prod_hi, w_hi));
                sum3 = _mm_add_epi64(
                    sum3,
                    _mm_mul_epi32(_mm_srli_epi64(prod_hi, 32), _mm_srli_epi64(w_hi, 32)),
                );
            }
            i += 8;
        }

        let sum = _mm_add_epi64(_mm_add_epi64(sum0, sum1), _mm_add_epi64(sum2, sum3));
        let mut result = hsum_epi64(sum);

        while i < half {
            // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i < half.
            let (a, b, w) = unsafe {
                (
                    *acc.get_unchecked(i),
                    *acc.get_unchecked(half + i),
                    *weights.get_unchecked(i),
                )
            };
            result += i64::from(a.clamp(0, QA)) * i64::from(b.clamp(0, QA)) * i64::from(w);
            i += 1;
        }
        result
    }

    /// Fast `pmaddwd` split-half `CReLU` `PairwiseMul` dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn pairwise_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 2 XMM accumulators = 8 i32 lanes -> 1024 / 8 = 128 pairs/lane (<= 1.07e9 < i32::MAX).
        const BLOCK: usize = 1024;

        let half = weights.len();
        let lo_ptr = acc.as_ptr();
        // SAFETY: caller ensures acc.len() == 2 * half.
        let hi_ptr = unsafe { acc.as_ptr().add(half) };
        let w_ptr = weights.as_ptr();
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 8 <= half {
            let block_end = (i + BLOCK).min(half);
            let mut sum0 = _mm_setzero_si128();
            let mut sum1 = _mm_setzero_si128();

            while i + 16 <= block_end {
                // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i + 16 <= half.
                unsafe {
                    let a0 = _mm_loadu_si128(lo_ptr.add(i).cast());
                    let b0 = _mm_loadu_si128(hi_ptr.add(i).cast());
                    let w0 = _mm_loadu_si128(w_ptr.add(i).cast());
                    let ca0 = _mm_min_epi16(_mm_max_epi16(a0, zero), qa);
                    let cb0 = _mm_min_epi16(_mm_max_epi16(b0, zero), qa);
                    let vw0 = _mm_mullo_epi16(ca0, w0);
                    sum0 = _mm_add_epi32(sum0, _mm_madd_epi16(vw0, cb0));

                    let a1 = _mm_loadu_si128(lo_ptr.add(i + 8).cast());
                    let b1 = _mm_loadu_si128(hi_ptr.add(i + 8).cast());
                    let w1 = _mm_loadu_si128(w_ptr.add(i + 8).cast());
                    let ca1 = _mm_min_epi16(_mm_max_epi16(a1, zero), qa);
                    let cb1 = _mm_min_epi16(_mm_max_epi16(b1, zero), qa);
                    let vw1 = _mm_mullo_epi16(ca1, w1);
                    sum1 = _mm_add_epi32(sum1, _mm_madd_epi16(vw1, cb1));
                }
                i += 16;
            }
            while i + 8 <= block_end {
                // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i + 8 <= half.
                unsafe {
                    let a = _mm_loadu_si128(lo_ptr.add(i).cast());
                    let b = _mm_loadu_si128(hi_ptr.add(i).cast());
                    let w = _mm_loadu_si128(w_ptr.add(i).cast());
                    let ca = _mm_min_epi16(_mm_max_epi16(a, zero), qa);
                    let cb = _mm_min_epi16(_mm_max_epi16(b, zero), qa);
                    let vw = _mm_mullo_epi16(ca, w);
                    sum0 = _mm_add_epi32(sum0, _mm_madd_epi16(vw, cb));
                }
                i += 8;
            }

            total += hsum_epi32_as_i64(sum0) + hsum_epi32_as_i64(sum1);
        }

        while i < half {
            // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i < half.
            let (a, b, w) = unsafe {
                (
                    *acc.get_unchecked(i),
                    *acc.get_unchecked(half + i),
                    *weights.get_unchecked(i),
                )
            };
            total += i64::from(a.clamp(0, QA)) * i64::from(b.clamp(0, QA)) * i64::from(w);
            i += 1;
        }
        total
    }

    /// Fused dual-perspective `pmaddwd` split-half `CReLU` `PairwiseMul` dot product
    /// for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    pub unsafe fn pairwise_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 1024;

        let half = us_weights.len();
        let us_lo = us_acc.as_ptr();
        let them_lo = them_acc.as_ptr();
        // SAFETY: caller ensures us_acc.len() == them_acc.len() == 2 * half.
        let (us_hi, them_hi) = unsafe { (us_acc.as_ptr().add(half), them_acc.as_ptr().add(half)) };
        let uw_ptr = us_weights.as_ptr();
        let tw_ptr = them_weights.as_ptr();
        let zero = _mm_setzero_si128();
        let qa = _mm_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 8 <= half {
            let block_end = (i + BLOCK).min(half);
            let mut us0 = _mm_setzero_si128();
            let mut us1 = _mm_setzero_si128();
            let mut them0 = _mm_setzero_si128();
            let mut them1 = _mm_setzero_si128();

            while i + 16 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 16 <= half.
                unsafe {
                    let ua0 = _mm_loadu_si128(us_lo.add(i).cast());
                    let ub0 = _mm_loadu_si128(us_hi.add(i).cast());
                    let uw0 = _mm_loadu_si128(uw_ptr.add(i).cast());
                    let uca0 = _mm_min_epi16(_mm_max_epi16(ua0, zero), qa);
                    let ucb0 = _mm_min_epi16(_mm_max_epi16(ub0, zero), qa);
                    us0 = _mm_add_epi32(us0, _mm_madd_epi16(_mm_mullo_epi16(uca0, uw0), ucb0));

                    let ta0 = _mm_loadu_si128(them_lo.add(i).cast());
                    let tb0 = _mm_loadu_si128(them_hi.add(i).cast());
                    let tw0 = _mm_loadu_si128(tw_ptr.add(i).cast());
                    let tca0 = _mm_min_epi16(_mm_max_epi16(ta0, zero), qa);
                    let tcb0 = _mm_min_epi16(_mm_max_epi16(tb0, zero), qa);
                    them0 = _mm_add_epi32(them0, _mm_madd_epi16(_mm_mullo_epi16(tca0, tw0), tcb0));

                    let ua1 = _mm_loadu_si128(us_lo.add(i + 8).cast());
                    let ub1 = _mm_loadu_si128(us_hi.add(i + 8).cast());
                    let uw1 = _mm_loadu_si128(uw_ptr.add(i + 8).cast());
                    let uca1 = _mm_min_epi16(_mm_max_epi16(ua1, zero), qa);
                    let ucb1 = _mm_min_epi16(_mm_max_epi16(ub1, zero), qa);
                    us1 = _mm_add_epi32(us1, _mm_madd_epi16(_mm_mullo_epi16(uca1, uw1), ucb1));

                    let ta1 = _mm_loadu_si128(them_lo.add(i + 8).cast());
                    let tb1 = _mm_loadu_si128(them_hi.add(i + 8).cast());
                    let tw1 = _mm_loadu_si128(tw_ptr.add(i + 8).cast());
                    let tca1 = _mm_min_epi16(_mm_max_epi16(ta1, zero), qa);
                    let tcb1 = _mm_min_epi16(_mm_max_epi16(tb1, zero), qa);
                    them1 = _mm_add_epi32(them1, _mm_madd_epi16(_mm_mullo_epi16(tca1, tw1), tcb1));
                }
                i += 16;
            }
            while i + 8 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 8 <= half.
                unsafe {
                    let ua = _mm_loadu_si128(us_lo.add(i).cast());
                    let ub = _mm_loadu_si128(us_hi.add(i).cast());
                    let uw = _mm_loadu_si128(uw_ptr.add(i).cast());
                    let uca = _mm_min_epi16(_mm_max_epi16(ua, zero), qa);
                    let ucb = _mm_min_epi16(_mm_max_epi16(ub, zero), qa);
                    us0 = _mm_add_epi32(us0, _mm_madd_epi16(_mm_mullo_epi16(uca, uw), ucb));

                    let ta = _mm_loadu_si128(them_lo.add(i).cast());
                    let tb = _mm_loadu_si128(them_hi.add(i).cast());
                    let tw = _mm_loadu_si128(tw_ptr.add(i).cast());
                    let tca = _mm_min_epi16(_mm_max_epi16(ta, zero), qa);
                    let tcb = _mm_min_epi16(_mm_max_epi16(tb, zero), qa);
                    them0 = _mm_add_epi32(them0, _mm_madd_epi16(_mm_mullo_epi16(tca, tw), tcb));
                }
                i += 8;
            }

            total += hsum_epi32_as_i64(us0)
                + hsum_epi32_as_i64(us1)
                + hsum_epi32_as_i64(them0)
                + hsum_epi32_as_i64(them1);
        }

        while i < half {
            // SAFETY: caller ensures valid lengths and i < half.
            let (ua, ub, uw, ta, tb, tw) = unsafe {
                (
                    *us_acc.get_unchecked(i),
                    *us_acc.get_unchecked(half + i),
                    *us_weights.get_unchecked(i),
                    *them_acc.get_unchecked(i),
                    *them_acc.get_unchecked(half + i),
                    *them_weights.get_unchecked(i),
                )
            };
            total += i64::from(ua.clamp(0, QA)) * i64::from(ub.clamp(0, QA)) * i64::from(uw)
                + i64::from(ta.clamp(0, QA)) * i64::from(tb.clamp(0, QA)) * i64::from(tw);
            i += 1;
        }
        total
    }

    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn hsum_epi64(v: __m128i) -> i64 {
        let hi64 = _mm_unpackhi_epi64(v, v);
        _mm_cvtsi128_si64(_mm_add_epi64(v, hi64))
    }

    #[allow(dead_code)]
    #[target_feature(enable = "sse4.1")]
    #[inline]
    fn hsum_epi32_as_i64(v: __m128i) -> i64 {
        let lo64 = _mm_cvtepi32_epi64(v);
        let hi64 = _mm_cvtepi32_epi64(_mm_srli_si128::<8>(v));
        hsum_epi64(_mm_add_epi64(lo64, hi64))
    }
}

#[cfg(any(
    all(
        target_arch = "x86_64",
        not(all(target_feature = "avx512bw", target_feature = "avx512vl"))
    ),
    all(target_arch = "x86_64", test)
))]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64, _mm256_add_epi16,
        _mm256_add_epi32, _mm256_add_epi64, _mm256_castsi256_si128, _mm256_cvtepi32_epi64,
        _mm256_extracti128_si256, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_max_epi16,
        _mm256_min_epi16, _mm256_mul_epi32, _mm256_mullo_epi16, _mm256_set1_epi16,
        _mm256_setzero_si256, _mm256_srai_epi16, _mm256_srli_epi64, _mm256_storeu_si256,
        _mm256_sub_epi16, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    };

    use super::{MAX_FAST_WEIGHT, QA};

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn accumulate_features<const H: usize>(
        dst: &mut [i16; H],
        biases: &[i16; H],
        ft_weights: &[[i16; H]],
        features: &[usize],
    ) {
        const CHUNK: usize = 128; // 8 x 16 i16 lanes in 8 YMM registers
        let mut offset = 0;

        while offset + CHUNK <= H {
            // SAFETY: offset + 128 <= H for every iteration; ft_weights[f] bounds-checked.
            unsafe {
                let b_ptr = biases.as_ptr().add(offset);
                let mut r0 = _mm256_loadu_si256(b_ptr.cast());
                let mut r1 = _mm256_loadu_si256(b_ptr.add(16).cast());
                let mut r2 = _mm256_loadu_si256(b_ptr.add(32).cast());
                let mut r3 = _mm256_loadu_si256(b_ptr.add(48).cast());
                let mut r4 = _mm256_loadu_si256(b_ptr.add(64).cast());
                let mut r5 = _mm256_loadu_si256(b_ptr.add(80).cast());
                let mut r6 = _mm256_loadu_si256(b_ptr.add(96).cast());
                let mut r7 = _mm256_loadu_si256(b_ptr.add(112).cast());

                for &f in features {
                    let w_ptr = ft_weights[f].as_ptr().add(offset);
                    r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(w_ptr.cast()));
                    r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(w_ptr.add(16).cast()));
                    r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(w_ptr.add(32).cast()));
                    r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(w_ptr.add(48).cast()));
                    r4 = _mm256_add_epi16(r4, _mm256_loadu_si256(w_ptr.add(64).cast()));
                    r5 = _mm256_add_epi16(r5, _mm256_loadu_si256(w_ptr.add(80).cast()));
                    r6 = _mm256_add_epi16(r6, _mm256_loadu_si256(w_ptr.add(96).cast()));
                    r7 = _mm256_add_epi16(r7, _mm256_loadu_si256(w_ptr.add(112).cast()));
                }

                let d_ptr = dst.as_mut_ptr().add(offset);
                _mm256_storeu_si256(d_ptr.cast(), r0);
                _mm256_storeu_si256(d_ptr.add(16).cast(), r1);
                _mm256_storeu_si256(d_ptr.add(32).cast(), r2);
                _mm256_storeu_si256(d_ptr.add(48).cast(), r3);
                _mm256_storeu_si256(d_ptr.add(64).cast(), r4);
                _mm256_storeu_si256(d_ptr.add(80).cast(), r5);
                _mm256_storeu_si256(d_ptr.add(96).cast(), r6);
                _mm256_storeu_si256(d_ptr.add(112).cast(), r7);
            }
            offset += CHUNK;
        }
        while offset + 16 <= H {
            // SAFETY: offset + 16 <= H; ft_weights[f] bounds-checked.
            unsafe {
                let mut r0 = _mm256_loadu_si256(biases.as_ptr().add(offset).cast());
                for &f in features {
                    r0 = _mm256_add_epi16(
                        r0,
                        _mm256_loadu_si256(ft_weights[f].as_ptr().add(offset).cast()),
                    );
                }
                _mm256_storeu_si256(dst.as_mut_ptr().add(offset).cast(), r0);
            }
            offset += 16;
        }
        while offset < H {
            let mut v = biases[offset];
            for &f in features {
                v = v.wrapping_add(ft_weights[f][offset]);
            }
            dst[offset] = v;
            offset += 1;
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn add_sub_many(acc: &mut [i16], added: &[&[i16]], removed: &[&[i16]]) {
        let len = acc.len();
        let acc_ptr = acc.as_mut_ptr();
        let mut offset = 0;

        while offset + 128 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 128 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm256_loadu_si256(p.cast());
                let mut r1 = _mm256_loadu_si256(p.add(16).cast());
                let mut r2 = _mm256_loadu_si256(p.add(32).cast());
                let mut r3 = _mm256_loadu_si256(p.add(48).cast());
                let mut r4 = _mm256_loadu_si256(p.add(64).cast());
                let mut r5 = _mm256_loadu_si256(p.add(80).cast());
                let mut r6 = _mm256_loadu_si256(p.add(96).cast());
                let mut r7 = _mm256_loadu_si256(p.add(112).cast());

                for a in added {
                    let ap = a.as_ptr().add(offset);
                    r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(ap.cast()));
                    r1 = _mm256_add_epi16(r1, _mm256_loadu_si256(ap.add(16).cast()));
                    r2 = _mm256_add_epi16(r2, _mm256_loadu_si256(ap.add(32).cast()));
                    r3 = _mm256_add_epi16(r3, _mm256_loadu_si256(ap.add(48).cast()));
                    r4 = _mm256_add_epi16(r4, _mm256_loadu_si256(ap.add(64).cast()));
                    r5 = _mm256_add_epi16(r5, _mm256_loadu_si256(ap.add(80).cast()));
                    r6 = _mm256_add_epi16(r6, _mm256_loadu_si256(ap.add(96).cast()));
                    r7 = _mm256_add_epi16(r7, _mm256_loadu_si256(ap.add(112).cast()));
                }
                for r in removed {
                    let rp = r.as_ptr().add(offset);
                    r0 = _mm256_sub_epi16(r0, _mm256_loadu_si256(rp.cast()));
                    r1 = _mm256_sub_epi16(r1, _mm256_loadu_si256(rp.add(16).cast()));
                    r2 = _mm256_sub_epi16(r2, _mm256_loadu_si256(rp.add(32).cast()));
                    r3 = _mm256_sub_epi16(r3, _mm256_loadu_si256(rp.add(48).cast()));
                    r4 = _mm256_sub_epi16(r4, _mm256_loadu_si256(rp.add(64).cast()));
                    r5 = _mm256_sub_epi16(r5, _mm256_loadu_si256(rp.add(80).cast()));
                    r6 = _mm256_sub_epi16(r6, _mm256_loadu_si256(rp.add(96).cast()));
                    r7 = _mm256_sub_epi16(r7, _mm256_loadu_si256(rp.add(112).cast()));
                }

                _mm256_storeu_si256(p.cast(), r0);
                _mm256_storeu_si256(p.add(16).cast(), r1);
                _mm256_storeu_si256(p.add(32).cast(), r2);
                _mm256_storeu_si256(p.add(48).cast(), r3);
                _mm256_storeu_si256(p.add(64).cast(), r4);
                _mm256_storeu_si256(p.add(80).cast(), r5);
                _mm256_storeu_si256(p.add(96).cast(), r6);
                _mm256_storeu_si256(p.add(112).cast(), r7);
            }
            offset += 128;
        }
        while offset + 16 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 16 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm256_loadu_si256(p.cast());
                for a in added {
                    r0 = _mm256_add_epi16(r0, _mm256_loadu_si256(a.as_ptr().add(offset).cast()));
                }
                for r in removed {
                    r0 = _mm256_sub_epi16(r0, _mm256_loadu_si256(r.as_ptr().add(offset).cast()));
                }
                _mm256_storeu_si256(p.cast(), r0);
            }
            offset += 16;
        }
        while offset < len {
            // SAFETY: caller ensures all slices have length == len and offset < len.
            unsafe {
                let mut v = *acc.get_unchecked(offset);
                for a in added {
                    v = v.wrapping_add(*a.get_unchecked(offset));
                }
                for r in removed {
                    v = v.wrapping_sub(*r.get_unchecked(offset));
                }
                *acc.get_unchecked_mut(offset) = v;
            }
            offset += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn vec_add(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 64 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 64 <= len.
            unsafe {
                let v0 = _mm256_add_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i).cast()),
                    _mm256_loadu_si256(src_ptr.add(i).cast()),
                );
                let v1 = _mm256_add_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i + 16).cast()),
                    _mm256_loadu_si256(src_ptr.add(i + 16).cast()),
                );
                let v2 = _mm256_add_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i + 32).cast()),
                    _mm256_loadu_si256(src_ptr.add(i + 32).cast()),
                );
                let v3 = _mm256_add_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i + 48).cast()),
                    _mm256_loadu_si256(src_ptr.add(i + 48).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v0);
                _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), v1);
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), v2);
                _mm256_storeu_si256(dst_ptr.add(i + 48).cast(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 16 <= len.
            unsafe {
                let a = _mm256_loadu_si256(dst_ptr.add(i).cast());
                let b = _mm256_loadu_si256(src_ptr.add(i).cast());
                _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_add_epi16(a, b));
            }
            i += 16;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_add(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn vec_sub(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 64 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 64 <= len.
            unsafe {
                let v0 = _mm256_sub_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i).cast()),
                    _mm256_loadu_si256(src_ptr.add(i).cast()),
                );
                let v1 = _mm256_sub_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i + 16).cast()),
                    _mm256_loadu_si256(src_ptr.add(i + 16).cast()),
                );
                let v2 = _mm256_sub_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i + 32).cast()),
                    _mm256_loadu_si256(src_ptr.add(i + 32).cast()),
                );
                let v3 = _mm256_sub_epi16(
                    _mm256_loadu_si256(dst_ptr.add(i + 48).cast()),
                    _mm256_loadu_si256(src_ptr.add(i + 48).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v0);
                _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), v1);
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), v2);
                _mm256_storeu_si256(dst_ptr.add(i + 48).cast(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 16 <= len.
            unsafe {
                let a = _mm256_loadu_si256(dst_ptr.add(i).cast());
                let b = _mm256_loadu_si256(src_ptr.add(i).cast());
                _mm256_storeu_si256(dst_ptr.add(i).cast(), _mm256_sub_epi16(a, b));
            }
            i += 16;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_sub(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub_ptr = sub.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 64 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 64 <= len.
            unsafe {
                let v0 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(src_ptr.add(i).cast()),
                        _mm256_loadu_si256(sub_ptr.add(i).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i).cast()),
                );
                let v1 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(src_ptr.add(i + 16).cast()),
                        _mm256_loadu_si256(sub_ptr.add(i + 16).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i + 16).cast()),
                );
                let v2 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(src_ptr.add(i + 32).cast()),
                        _mm256_loadu_si256(sub_ptr.add(i + 32).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i + 32).cast()),
                );
                let v3 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(src_ptr.add(i + 48).cast()),
                        _mm256_loadu_si256(sub_ptr.add(i + 48).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i + 48).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v0);
                _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), v1);
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), v2);
                _mm256_storeu_si256(dst_ptr.add(i + 48).cast(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 16 <= len.
            unsafe {
                let v = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_loadu_si256(src_ptr.add(i).cast()),
                        _mm256_loadu_si256(sub_ptr.add(i).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v);
            }
            i += 16;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn copy_sub_sub_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 64 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 64 <= len.
            unsafe {
                let v0 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(src_ptr.add(i).cast()),
                            _mm256_loadu_si256(sub1_ptr.add(i).cast()),
                        ),
                        _mm256_loadu_si256(sub2_ptr.add(i).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i).cast()),
                );
                let v1 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(src_ptr.add(i + 16).cast()),
                            _mm256_loadu_si256(sub1_ptr.add(i + 16).cast()),
                        ),
                        _mm256_loadu_si256(sub2_ptr.add(i + 16).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i + 16).cast()),
                );
                let v2 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(src_ptr.add(i + 32).cast()),
                            _mm256_loadu_si256(sub1_ptr.add(i + 32).cast()),
                        ),
                        _mm256_loadu_si256(sub2_ptr.add(i + 32).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i + 32).cast()),
                );
                let v3 = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(src_ptr.add(i + 48).cast()),
                            _mm256_loadu_si256(sub1_ptr.add(i + 48).cast()),
                        ),
                        _mm256_loadu_si256(sub2_ptr.add(i + 48).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i + 48).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v0);
                _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), v1);
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), v2);
                _mm256_storeu_si256(dst_ptr.add(i + 48).cast(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 16 <= len.
            unsafe {
                let v = _mm256_add_epi16(
                    _mm256_sub_epi16(
                        _mm256_sub_epi16(
                            _mm256_loadu_si256(src_ptr.add(i).cast()),
                            _mm256_loadu_si256(sub1_ptr.add(i).cast()),
                        ),
                        _mm256_loadu_si256(sub2_ptr.add(i).cast()),
                    ),
                    _mm256_loadu_si256(add_ptr.add(i).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v);
            }
            i += 16;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn copy_sub_sub_add_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add1: &[i16],
        add2: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add1_ptr = add1.as_ptr();
        let add2_ptr = add2.as_ptr();
        let mut i = 0;

        while i + 64 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 64 <= len.
            unsafe {
                let v0 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(src_ptr.add(i).cast()),
                                _mm256_loadu_si256(sub1_ptr.add(i).cast()),
                            ),
                            _mm256_loadu_si256(sub2_ptr.add(i).cast()),
                        ),
                        _mm256_loadu_si256(add1_ptr.add(i).cast()),
                    ),
                    _mm256_loadu_si256(add2_ptr.add(i).cast()),
                );
                let v1 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(src_ptr.add(i + 16).cast()),
                                _mm256_loadu_si256(sub1_ptr.add(i + 16).cast()),
                            ),
                            _mm256_loadu_si256(sub2_ptr.add(i + 16).cast()),
                        ),
                        _mm256_loadu_si256(add1_ptr.add(i + 16).cast()),
                    ),
                    _mm256_loadu_si256(add2_ptr.add(i + 16).cast()),
                );
                let v2 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(src_ptr.add(i + 32).cast()),
                                _mm256_loadu_si256(sub1_ptr.add(i + 32).cast()),
                            ),
                            _mm256_loadu_si256(sub2_ptr.add(i + 32).cast()),
                        ),
                        _mm256_loadu_si256(add1_ptr.add(i + 32).cast()),
                    ),
                    _mm256_loadu_si256(add2_ptr.add(i + 32).cast()),
                );
                let v3 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(src_ptr.add(i + 48).cast()),
                                _mm256_loadu_si256(sub1_ptr.add(i + 48).cast()),
                            ),
                            _mm256_loadu_si256(sub2_ptr.add(i + 48).cast()),
                        ),
                        _mm256_loadu_si256(add1_ptr.add(i + 48).cast()),
                    ),
                    _mm256_loadu_si256(add2_ptr.add(i + 48).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v0);
                _mm256_storeu_si256(dst_ptr.add(i + 16).cast(), v1);
                _mm256_storeu_si256(dst_ptr.add(i + 32).cast(), v2);
                _mm256_storeu_si256(dst_ptr.add(i + 48).cast(), v3);
            }
            i += 64;
        }
        while i + 16 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 16 <= len.
            unsafe {
                let v = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_sub_epi16(
                            _mm256_sub_epi16(
                                _mm256_loadu_si256(src_ptr.add(i).cast()),
                                _mm256_loadu_si256(sub1_ptr.add(i).cast()),
                            ),
                            _mm256_loadu_si256(sub2_ptr.add(i).cast()),
                        ),
                        _mm256_loadu_si256(add1_ptr.add(i).cast()),
                    ),
                    _mm256_loadu_si256(add2_ptr.add(i).cast()),
                );
                _mm256_storeu_si256(dst_ptr.add(i).cast(), v);
            }
            i += 16;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add1.get_unchecked(i))
                    .wrapping_add(*add2.get_unchecked(i));
            }
            i += 1;
        }
    }

    /// Overflow-free `SCReLU` dot product accumulating directly into `i64` lanes.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        const { assert!(QA >= 0 && (QA as u32) * (QA as u32) <= u16::MAX as u32) };

        let len = acc.len();
        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();
        let mut sum2 = _mm256_setzero_si256();
        let mut sum3 = _mm256_setzero_si256();
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);

        let mut i = 0;
        while i + 16 <= len {
            // SAFETY: caller ensures acc.len() == weights.len() and i + 16 <= len.
            unsafe {
                let a = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
                let w = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
                let clamped = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);

                // clamped is in [0, QA], so clamped^2 fits exactly in u16 (<= 65025).
                // Zero-extending sq and sign-extending w in-lane avoids vpmulld and vextracti128.
                let sq = _mm256_mullo_epi16(clamped, clamped);
                let w_sign = _mm256_srai_epi16(w, 15);

                let sq_lo = _mm256_unpacklo_epi16(sq, zero);
                let w_lo = _mm256_unpacklo_epi16(w, w_sign);
                sum0 = _mm256_add_epi64(sum0, _mm256_mul_epi32(sq_lo, w_lo));
                sum1 = _mm256_add_epi64(
                    sum1,
                    _mm256_mul_epi32(_mm256_srli_epi64(sq_lo, 32), _mm256_srli_epi64(w_lo, 32)),
                );

                let sq_hi = _mm256_unpackhi_epi16(sq, zero);
                let w_hi = _mm256_unpackhi_epi16(w, w_sign);
                sum2 = _mm256_add_epi64(sum2, _mm256_mul_epi32(sq_hi, w_hi));
                sum3 = _mm256_add_epi64(
                    sum3,
                    _mm256_mul_epi32(_mm256_srli_epi64(sq_hi, 32), _mm256_srli_epi64(w_hi, 32)),
                );
            }
            i += 16;
        }

        let sum = _mm256_add_epi64(_mm256_add_epi64(sum0, sum1), _mm256_add_epi64(sum2, sum3));
        let mut result = hsum_epi64(sum);

        while i < len {
            // SAFETY: caller ensures acc.len() == weights.len() and i < len.
            let (a, w) = unsafe { (*acc.get_unchecked(i), *weights.get_unchecked(i)) };
            let c = i64::from(a.clamp(0, QA));
            result += c * c * i64::from(w);
            i += 1;
        }
        result
    }

    /// Fast `vpmaddwd` `SCReLU` dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn screlu_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 8 i32 lanes per combined YMM: 2048 / 8 = 256 neurons/lane -> <= 2.131e9 < i32::MAX.
        const BLOCK: usize = 2048;

        let len = acc.len();
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 16 <= len {
            let block_end = (i + BLOCK).min(len);
            let mut sum0 = _mm256_setzero_si256();
            let mut sum1 = _mm256_setzero_si256();

            while i + 32 <= block_end {
                // SAFETY: caller ensures acc.len() == weights.len() and i + 32 <= len.
                unsafe {
                    let a0 = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
                    let w0 = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
                    let c0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa);
                    let vw0 = _mm256_mullo_epi16(c0, w0);
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(vw0, c0));

                    let a1 = _mm256_loadu_si256(acc.as_ptr().add(i + 16).cast());
                    let w1 = _mm256_loadu_si256(weights.as_ptr().add(i + 16).cast());
                    let c1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qa);
                    let vw1 = _mm256_mullo_epi16(c1, w1);
                    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(vw1, c1));
                }
                i += 32;
            }
            while i + 16 <= block_end {
                // SAFETY: caller ensures acc.len() == weights.len() and i + 16 <= len.
                unsafe {
                    let a = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
                    let w = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
                    let c = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
                    let vw = _mm256_mullo_epi16(c, w);
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(vw, c));
                }
                i += 16;
            }

            total += hsum_epi32_as_i64(_mm256_add_epi32(sum0, sum1));
        }

        while i < len {
            // SAFETY: caller ensures acc.len() == weights.len() and i < len.
            let (a, w) = unsafe { (*acc.get_unchecked(i), *weights.get_unchecked(i)) };
            let c = i64::from(a.clamp(0, QA));
            total += c * c * i64::from(w);
            i += 1;
        }
        total
    }

    /// Fused dual-perspective `vpmaddwd` `SCReLU` dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn screlu_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // Separate per-perspective i32 accumulators widened to i64 before adding us + them.
        // 8 i32 lanes per perspective: 2048 / 8 = 256 neurons/lane -> <= 2.131e9 < i32::MAX.
        const BLOCK: usize = 2048;

        let len = us_acc.len();
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 16 <= len {
            let block_end = (i + BLOCK).min(len);
            let mut us0 = _mm256_setzero_si256();
            let mut us1 = _mm256_setzero_si256();
            let mut them0 = _mm256_setzero_si256();
            let mut them1 = _mm256_setzero_si256();

            while i + 32 <= block_end {
                // SAFETY: caller ensures all four slice lengths == len and i + 32 <= len.
                unsafe {
                    let ua0 = _mm256_loadu_si256(us_acc.as_ptr().add(i).cast());
                    let uw0 = _mm256_loadu_si256(us_weights.as_ptr().add(i).cast());
                    let uc0 = _mm256_min_epi16(_mm256_max_epi16(ua0, zero), qa);
                    us0 =
                        _mm256_add_epi32(us0, _mm256_madd_epi16(_mm256_mullo_epi16(uc0, uw0), uc0));

                    let ta0 = _mm256_loadu_si256(them_acc.as_ptr().add(i).cast());
                    let tw0 = _mm256_loadu_si256(them_weights.as_ptr().add(i).cast());
                    let tc0 = _mm256_min_epi16(_mm256_max_epi16(ta0, zero), qa);
                    them0 = _mm256_add_epi32(
                        them0,
                        _mm256_madd_epi16(_mm256_mullo_epi16(tc0, tw0), tc0),
                    );

                    let ua1 = _mm256_loadu_si256(us_acc.as_ptr().add(i + 16).cast());
                    let uw1 = _mm256_loadu_si256(us_weights.as_ptr().add(i + 16).cast());
                    let uc1 = _mm256_min_epi16(_mm256_max_epi16(ua1, zero), qa);
                    us1 =
                        _mm256_add_epi32(us1, _mm256_madd_epi16(_mm256_mullo_epi16(uc1, uw1), uc1));

                    let ta1 = _mm256_loadu_si256(them_acc.as_ptr().add(i + 16).cast());
                    let tw1 = _mm256_loadu_si256(them_weights.as_ptr().add(i + 16).cast());
                    let tc1 = _mm256_min_epi16(_mm256_max_epi16(ta1, zero), qa);
                    them1 = _mm256_add_epi32(
                        them1,
                        _mm256_madd_epi16(_mm256_mullo_epi16(tc1, tw1), tc1),
                    );
                }
                i += 32;
            }
            while i + 16 <= block_end {
                // SAFETY: caller ensures all four slice lengths == len and i + 16 <= len.
                unsafe {
                    let ua = _mm256_loadu_si256(us_acc.as_ptr().add(i).cast());
                    let uw = _mm256_loadu_si256(us_weights.as_ptr().add(i).cast());
                    let uc = _mm256_min_epi16(_mm256_max_epi16(ua, zero), qa);
                    us0 = _mm256_add_epi32(us0, _mm256_madd_epi16(_mm256_mullo_epi16(uc, uw), uc));

                    let ta = _mm256_loadu_si256(them_acc.as_ptr().add(i).cast());
                    let tw = _mm256_loadu_si256(them_weights.as_ptr().add(i).cast());
                    let tc = _mm256_min_epi16(_mm256_max_epi16(ta, zero), qa);
                    them0 =
                        _mm256_add_epi32(them0, _mm256_madd_epi16(_mm256_mullo_epi16(tc, tw), tc));
                }
                i += 16;
            }

            total += hsum_epi32_as_i64(_mm256_add_epi32(us0, us1))
                + hsum_epi32_as_i64(_mm256_add_epi32(them0, them1));
        }

        while i < len {
            // SAFETY: caller ensures all four slice lengths == len and i < len.
            let (ua, uw, ta, tw) = unsafe {
                (
                    *us_acc.get_unchecked(i),
                    *us_weights.get_unchecked(i),
                    *them_acc.get_unchecked(i),
                    *them_weights.get_unchecked(i),
                )
            };
            let uc = i64::from(ua.clamp(0, QA));
            let tc = i64::from(ta.clamp(0, QA));
            total += uc * uc * i64::from(uw) + tc * tc * i64::from(tw);
            i += 1;
        }
        total
    }

    /// Overflow-free split-half `CReLU` `PairwiseMul` dot product accumulating into `i64` lanes.
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn pairwise_dot(acc: &[i16], weights: &[i16]) -> i64 {
        const { assert!(QA >= 0 && (QA as u32) * (QA as u32) <= u16::MAX as u32) };

        let half = weights.len();
        let lo_ptr = acc.as_ptr();
        // SAFETY: caller ensures acc.len() == 2 * half.
        let hi_ptr = unsafe { acc.as_ptr().add(half) };
        let w_ptr = weights.as_ptr();

        let mut sum0 = _mm256_setzero_si256();
        let mut sum1 = _mm256_setzero_si256();
        let mut sum2 = _mm256_setzero_si256();
        let mut sum3 = _mm256_setzero_si256();
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);

        let mut i = 0;
        while i + 16 <= half {
            // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i + 16 <= half.
            unsafe {
                let a = _mm256_loadu_si256(lo_ptr.add(i).cast());
                let b = _mm256_loadu_si256(hi_ptr.add(i).cast());
                let w = _mm256_loadu_si256(w_ptr.add(i).cast());
                let ca = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
                let cb = _mm256_min_epi16(_mm256_max_epi16(b, zero), qa);

                let prod = _mm256_mullo_epi16(ca, cb);
                let w_sign = _mm256_srai_epi16(w, 15);

                let prod_lo = _mm256_unpacklo_epi16(prod, zero);
                let w_lo = _mm256_unpacklo_epi16(w, w_sign);
                sum0 = _mm256_add_epi64(sum0, _mm256_mul_epi32(prod_lo, w_lo));
                sum1 = _mm256_add_epi64(
                    sum1,
                    _mm256_mul_epi32(_mm256_srli_epi64(prod_lo, 32), _mm256_srli_epi64(w_lo, 32)),
                );

                let prod_hi = _mm256_unpackhi_epi16(prod, zero);
                let w_hi = _mm256_unpackhi_epi16(w, w_sign);
                sum2 = _mm256_add_epi64(sum2, _mm256_mul_epi32(prod_hi, w_hi));
                sum3 = _mm256_add_epi64(
                    sum3,
                    _mm256_mul_epi32(_mm256_srli_epi64(prod_hi, 32), _mm256_srli_epi64(w_hi, 32)),
                );
            }
            i += 16;
        }

        let sum = _mm256_add_epi64(_mm256_add_epi64(sum0, sum1), _mm256_add_epi64(sum2, sum3));
        let mut result = hsum_epi64(sum);

        while i < half {
            // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i < half.
            let (a, b, w) = unsafe {
                (
                    *acc.get_unchecked(i),
                    *acc.get_unchecked(half + i),
                    *weights.get_unchecked(i),
                )
            };
            result += i64::from(a.clamp(0, QA)) * i64::from(b.clamp(0, QA)) * i64::from(w);
            i += 1;
        }
        result
    }

    /// Fast `vpmaddwd` split-half `CReLU` `PairwiseMul` dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn pairwise_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 8 i32 lanes per combined YMM: 2048 / 8 = 256 pairs/lane -> <= 2.131e9 < i32::MAX.
        const BLOCK: usize = 2048;

        let half = weights.len();
        let lo_ptr = acc.as_ptr();
        // SAFETY: caller ensures acc.len() == 2 * half.
        let hi_ptr = unsafe { acc.as_ptr().add(half) };
        let w_ptr = weights.as_ptr();
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 16 <= half {
            let block_end = (i + BLOCK).min(half);
            let mut sum0 = _mm256_setzero_si256();
            let mut sum1 = _mm256_setzero_si256();

            while i + 32 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 32 <= half.
                unsafe {
                    let a0 = _mm256_loadu_si256(lo_ptr.add(i).cast());
                    let b0 = _mm256_loadu_si256(hi_ptr.add(i).cast());
                    let w0 = _mm256_loadu_si256(w_ptr.add(i).cast());
                    let ca0 = _mm256_min_epi16(_mm256_max_epi16(a0, zero), qa);
                    let cb0 = _mm256_min_epi16(_mm256_max_epi16(b0, zero), qa);
                    let vw0 = _mm256_mullo_epi16(ca0, w0);
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(vw0, cb0));

                    let a1 = _mm256_loadu_si256(lo_ptr.add(i + 16).cast());
                    let b1 = _mm256_loadu_si256(hi_ptr.add(i + 16).cast());
                    let w1 = _mm256_loadu_si256(w_ptr.add(i + 16).cast());
                    let ca1 = _mm256_min_epi16(_mm256_max_epi16(a1, zero), qa);
                    let cb1 = _mm256_min_epi16(_mm256_max_epi16(b1, zero), qa);
                    let vw1 = _mm256_mullo_epi16(ca1, w1);
                    sum1 = _mm256_add_epi32(sum1, _mm256_madd_epi16(vw1, cb1));
                }
                i += 32;
            }
            while i + 16 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 16 <= half.
                unsafe {
                    let a = _mm256_loadu_si256(lo_ptr.add(i).cast());
                    let b = _mm256_loadu_si256(hi_ptr.add(i).cast());
                    let w = _mm256_loadu_si256(w_ptr.add(i).cast());
                    let ca = _mm256_min_epi16(_mm256_max_epi16(a, zero), qa);
                    let cb = _mm256_min_epi16(_mm256_max_epi16(b, zero), qa);
                    let vw = _mm256_mullo_epi16(ca, w);
                    sum0 = _mm256_add_epi32(sum0, _mm256_madd_epi16(vw, cb));
                }
                i += 16;
            }

            total += hsum_epi32_as_i64(_mm256_add_epi32(sum0, sum1));
        }

        while i < half {
            // SAFETY: caller ensures valid lengths and i < half.
            let (a, b, w) = unsafe {
                (
                    *acc.get_unchecked(i),
                    *acc.get_unchecked(half + i),
                    *weights.get_unchecked(i),
                )
            };
            total += i64::from(a.clamp(0, QA)) * i64::from(b.clamp(0, QA)) * i64::from(w);
            i += 1;
        }
        total
    }

    /// Fused dual-perspective `vpmaddwd` split-half `CReLU` `PairwiseMul` dot product
    /// for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn pairwise_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 2048;

        let half = us_weights.len();
        let us_lo = us_acc.as_ptr();
        let them_lo = them_acc.as_ptr();
        // SAFETY: caller ensures us_acc.len() == them_acc.len() == 2 * half.
        let (us_hi, them_hi) = unsafe { (us_acc.as_ptr().add(half), them_acc.as_ptr().add(half)) };
        let uw_ptr = us_weights.as_ptr();
        let tw_ptr = them_weights.as_ptr();
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 16 <= half {
            let block_end = (i + BLOCK).min(half);
            let mut us0 = _mm256_setzero_si256();
            let mut us1 = _mm256_setzero_si256();
            let mut them0 = _mm256_setzero_si256();
            let mut them1 = _mm256_setzero_si256();

            while i + 32 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 32 <= half.
                unsafe {
                    let ua0 = _mm256_loadu_si256(us_lo.add(i).cast());
                    let ub0 = _mm256_loadu_si256(us_hi.add(i).cast());
                    let uw0 = _mm256_loadu_si256(uw_ptr.add(i).cast());
                    let uca0 = _mm256_min_epi16(_mm256_max_epi16(ua0, zero), qa);
                    let ucb0 = _mm256_min_epi16(_mm256_max_epi16(ub0, zero), qa);
                    us0 = _mm256_add_epi32(
                        us0,
                        _mm256_madd_epi16(_mm256_mullo_epi16(uca0, uw0), ucb0),
                    );

                    let ta0 = _mm256_loadu_si256(them_lo.add(i).cast());
                    let tb0 = _mm256_loadu_si256(them_hi.add(i).cast());
                    let tw0 = _mm256_loadu_si256(tw_ptr.add(i).cast());
                    let tca0 = _mm256_min_epi16(_mm256_max_epi16(ta0, zero), qa);
                    let tcb0 = _mm256_min_epi16(_mm256_max_epi16(tb0, zero), qa);
                    them0 = _mm256_add_epi32(
                        them0,
                        _mm256_madd_epi16(_mm256_mullo_epi16(tca0, tw0), tcb0),
                    );

                    let ua1 = _mm256_loadu_si256(us_lo.add(i + 16).cast());
                    let ub1 = _mm256_loadu_si256(us_hi.add(i + 16).cast());
                    let uw1 = _mm256_loadu_si256(uw_ptr.add(i + 16).cast());
                    let uca1 = _mm256_min_epi16(_mm256_max_epi16(ua1, zero), qa);
                    let ucb1 = _mm256_min_epi16(_mm256_max_epi16(ub1, zero), qa);
                    us1 = _mm256_add_epi32(
                        us1,
                        _mm256_madd_epi16(_mm256_mullo_epi16(uca1, uw1), ucb1),
                    );

                    let ta1 = _mm256_loadu_si256(them_lo.add(i + 16).cast());
                    let tb1 = _mm256_loadu_si256(them_hi.add(i + 16).cast());
                    let tw1 = _mm256_loadu_si256(tw_ptr.add(i + 16).cast());
                    let tca1 = _mm256_min_epi16(_mm256_max_epi16(ta1, zero), qa);
                    let tcb1 = _mm256_min_epi16(_mm256_max_epi16(tb1, zero), qa);
                    them1 = _mm256_add_epi32(
                        them1,
                        _mm256_madd_epi16(_mm256_mullo_epi16(tca1, tw1), tcb1),
                    );
                }
                i += 32;
            }
            while i + 16 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 16 <= half.
                unsafe {
                    let ua = _mm256_loadu_si256(us_lo.add(i).cast());
                    let ub = _mm256_loadu_si256(us_hi.add(i).cast());
                    let uw = _mm256_loadu_si256(uw_ptr.add(i).cast());
                    let uca = _mm256_min_epi16(_mm256_max_epi16(ua, zero), qa);
                    let ucb = _mm256_min_epi16(_mm256_max_epi16(ub, zero), qa);
                    us0 =
                        _mm256_add_epi32(us0, _mm256_madd_epi16(_mm256_mullo_epi16(uca, uw), ucb));

                    let ta = _mm256_loadu_si256(them_lo.add(i).cast());
                    let tb = _mm256_loadu_si256(them_hi.add(i).cast());
                    let tw = _mm256_loadu_si256(tw_ptr.add(i).cast());
                    let tca = _mm256_min_epi16(_mm256_max_epi16(ta, zero), qa);
                    let tcb = _mm256_min_epi16(_mm256_max_epi16(tb, zero), qa);
                    them0 = _mm256_add_epi32(
                        them0,
                        _mm256_madd_epi16(_mm256_mullo_epi16(tca, tw), tcb),
                    );
                }
                i += 16;
            }

            total += hsum_epi32_as_i64(_mm256_add_epi32(us0, us1))
                + hsum_epi32_as_i64(_mm256_add_epi32(them0, them1));
        }

        while i < half {
            // SAFETY: caller ensures valid lengths and i < half.
            let (ua, ub, uw, ta, tb, tw) = unsafe {
                (
                    *us_acc.get_unchecked(i),
                    *us_acc.get_unchecked(half + i),
                    *us_weights.get_unchecked(i),
                    *them_acc.get_unchecked(i),
                    *them_acc.get_unchecked(half + i),
                    *them_weights.get_unchecked(i),
                )
            };
            total += i64::from(ua.clamp(0, QA)) * i64::from(ub.clamp(0, QA)) * i64::from(uw)
                + i64::from(ta.clamp(0, QA)) * i64::from(tb.clamp(0, QA)) * i64::from(tw);
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum_epi64(v: __m256i) -> i64 {
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo128 = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi64(sum128, hi64);
        _mm_cvtsi128_si64(sum64)
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx2")]
    #[inline]
    fn hsum_epi32_as_i64(v: __m256i) -> i64 {
        let lo128 = _mm256_castsi256_si128(v);
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo64 = _mm256_cvtepi32_epi64(lo128);
        let hi64 = _mm256_cvtepi32_epi64(hi128);
        hsum_epi64(_mm256_add_epi64(lo64, hi64))
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::{
        __m512i, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64, _mm256_add_epi64,
        _mm256_castsi256_si128, _mm256_extracti128_si256, _mm512_add_epi16, _mm512_add_epi32,
        _mm512_add_epi64, _mm512_castsi512_si256, _mm512_cvtepi32_epi64, _mm512_extracti64x4_epi64,
        _mm512_loadu_si512, _mm512_madd_epi16, _mm512_max_epi16, _mm512_min_epi16,
        _mm512_mul_epi32, _mm512_mullo_epi16, _mm512_set1_epi16, _mm512_setzero_si512,
        _mm512_srai_epi16, _mm512_srli_epi64, _mm512_storeu_si512, _mm512_sub_epi16,
        _mm512_unpackhi_epi16, _mm512_unpacklo_epi16,
    };

    use super::{MAX_FAST_WEIGHT, QA};

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn accumulate_features<const H: usize>(
        dst: &mut [i16; H],
        biases: &[i16; H],
        ft_weights: &[[i16; H]],
        features: &[usize],
    ) {
        const CHUNK: usize = 512; // 16 x 32 i16 lanes in 16 ZMM registers (1 pass for 512, 2 passes for 1024)
        let mut offset = 0;

        while offset + CHUNK <= H {
            // SAFETY: offset + 512 <= H; ft_weights[f] is bounds-checked.
            unsafe {
                let b_ptr = biases.as_ptr().add(offset);
                let mut r0 = _mm512_loadu_si512(b_ptr.cast());
                let mut r1 = _mm512_loadu_si512(b_ptr.add(32).cast());
                let mut r2 = _mm512_loadu_si512(b_ptr.add(64).cast());
                let mut r3 = _mm512_loadu_si512(b_ptr.add(96).cast());
                let mut r4 = _mm512_loadu_si512(b_ptr.add(128).cast());
                let mut r5 = _mm512_loadu_si512(b_ptr.add(160).cast());
                let mut r6 = _mm512_loadu_si512(b_ptr.add(192).cast());
                let mut r7 = _mm512_loadu_si512(b_ptr.add(224).cast());
                let mut r8 = _mm512_loadu_si512(b_ptr.add(256).cast());
                let mut r9 = _mm512_loadu_si512(b_ptr.add(288).cast());
                let mut r10 = _mm512_loadu_si512(b_ptr.add(320).cast());
                let mut r11 = _mm512_loadu_si512(b_ptr.add(352).cast());
                let mut r12 = _mm512_loadu_si512(b_ptr.add(384).cast());
                let mut r13 = _mm512_loadu_si512(b_ptr.add(416).cast());
                let mut r14 = _mm512_loadu_si512(b_ptr.add(448).cast());
                let mut r15 = _mm512_loadu_si512(b_ptr.add(480).cast());

                for &f in features {
                    let w_ptr = ft_weights[f].as_ptr().add(offset);
                    r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(w_ptr.cast()));
                    r1 = _mm512_add_epi16(r1, _mm512_loadu_si512(w_ptr.add(32).cast()));
                    r2 = _mm512_add_epi16(r2, _mm512_loadu_si512(w_ptr.add(64).cast()));
                    r3 = _mm512_add_epi16(r3, _mm512_loadu_si512(w_ptr.add(96).cast()));
                    r4 = _mm512_add_epi16(r4, _mm512_loadu_si512(w_ptr.add(128).cast()));
                    r5 = _mm512_add_epi16(r5, _mm512_loadu_si512(w_ptr.add(160).cast()));
                    r6 = _mm512_add_epi16(r6, _mm512_loadu_si512(w_ptr.add(192).cast()));
                    r7 = _mm512_add_epi16(r7, _mm512_loadu_si512(w_ptr.add(224).cast()));
                    r8 = _mm512_add_epi16(r8, _mm512_loadu_si512(w_ptr.add(256).cast()));
                    r9 = _mm512_add_epi16(r9, _mm512_loadu_si512(w_ptr.add(288).cast()));
                    r10 = _mm512_add_epi16(r10, _mm512_loadu_si512(w_ptr.add(320).cast()));
                    r11 = _mm512_add_epi16(r11, _mm512_loadu_si512(w_ptr.add(352).cast()));
                    r12 = _mm512_add_epi16(r12, _mm512_loadu_si512(w_ptr.add(384).cast()));
                    r13 = _mm512_add_epi16(r13, _mm512_loadu_si512(w_ptr.add(416).cast()));
                    r14 = _mm512_add_epi16(r14, _mm512_loadu_si512(w_ptr.add(448).cast()));
                    r15 = _mm512_add_epi16(r15, _mm512_loadu_si512(w_ptr.add(480).cast()));
                }

                let d_ptr = dst.as_mut_ptr().add(offset);
                _mm512_storeu_si512(d_ptr.cast(), r0);
                _mm512_storeu_si512(d_ptr.add(32).cast(), r1);
                _mm512_storeu_si512(d_ptr.add(64).cast(), r2);
                _mm512_storeu_si512(d_ptr.add(96).cast(), r3);
                _mm512_storeu_si512(d_ptr.add(128).cast(), r4);
                _mm512_storeu_si512(d_ptr.add(160).cast(), r5);
                _mm512_storeu_si512(d_ptr.add(192).cast(), r6);
                _mm512_storeu_si512(d_ptr.add(224).cast(), r7);
                _mm512_storeu_si512(d_ptr.add(256).cast(), r8);
                _mm512_storeu_si512(d_ptr.add(288).cast(), r9);
                _mm512_storeu_si512(d_ptr.add(320).cast(), r10);
                _mm512_storeu_si512(d_ptr.add(352).cast(), r11);
                _mm512_storeu_si512(d_ptr.add(384).cast(), r12);
                _mm512_storeu_si512(d_ptr.add(416).cast(), r13);
                _mm512_storeu_si512(d_ptr.add(448).cast(), r14);
                _mm512_storeu_si512(d_ptr.add(480).cast(), r15);
            }
            offset += CHUNK;
        }
        while offset + 32 <= H {
            // SAFETY: offset + 32 <= H; ft_weights[f] is bounds-checked.
            unsafe {
                let mut r0 = _mm512_loadu_si512(biases.as_ptr().add(offset).cast());
                for &f in features {
                    r0 = _mm512_add_epi16(
                        r0,
                        _mm512_loadu_si512(ft_weights[f].as_ptr().add(offset).cast()),
                    );
                }
                _mm512_storeu_si512(dst.as_mut_ptr().add(offset).cast(), r0);
            }
            offset += 32;
        }
        while offset < H {
            let mut v = biases[offset];
            for &f in features {
                v = v.wrapping_add(ft_weights[f][offset]);
            }
            dst[offset] = v;
            offset += 1;
        }
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn add_sub_many(acc: &mut [i16], added: &[&[i16]], removed: &[&[i16]]) {
        let len = acc.len();
        let acc_ptr = acc.as_mut_ptr();
        let mut offset = 0;

        while offset + 512 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 512 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm512_loadu_si512(p.cast());
                let mut r1 = _mm512_loadu_si512(p.add(32).cast());
                let mut r2 = _mm512_loadu_si512(p.add(64).cast());
                let mut r3 = _mm512_loadu_si512(p.add(96).cast());
                let mut r4 = _mm512_loadu_si512(p.add(128).cast());
                let mut r5 = _mm512_loadu_si512(p.add(160).cast());
                let mut r6 = _mm512_loadu_si512(p.add(192).cast());
                let mut r7 = _mm512_loadu_si512(p.add(224).cast());
                let mut r8 = _mm512_loadu_si512(p.add(256).cast());
                let mut r9 = _mm512_loadu_si512(p.add(288).cast());
                let mut r10 = _mm512_loadu_si512(p.add(320).cast());
                let mut r11 = _mm512_loadu_si512(p.add(352).cast());
                let mut r12 = _mm512_loadu_si512(p.add(384).cast());
                let mut r13 = _mm512_loadu_si512(p.add(416).cast());
                let mut r14 = _mm512_loadu_si512(p.add(448).cast());
                let mut r15 = _mm512_loadu_si512(p.add(480).cast());

                for a in added {
                    let ap = a.as_ptr().add(offset);
                    r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(ap.cast()));
                    r1 = _mm512_add_epi16(r1, _mm512_loadu_si512(ap.add(32).cast()));
                    r2 = _mm512_add_epi16(r2, _mm512_loadu_si512(ap.add(64).cast()));
                    r3 = _mm512_add_epi16(r3, _mm512_loadu_si512(ap.add(96).cast()));
                    r4 = _mm512_add_epi16(r4, _mm512_loadu_si512(ap.add(128).cast()));
                    r5 = _mm512_add_epi16(r5, _mm512_loadu_si512(ap.add(160).cast()));
                    r6 = _mm512_add_epi16(r6, _mm512_loadu_si512(ap.add(192).cast()));
                    r7 = _mm512_add_epi16(r7, _mm512_loadu_si512(ap.add(224).cast()));
                    r8 = _mm512_add_epi16(r8, _mm512_loadu_si512(ap.add(256).cast()));
                    r9 = _mm512_add_epi16(r9, _mm512_loadu_si512(ap.add(288).cast()));
                    r10 = _mm512_add_epi16(r10, _mm512_loadu_si512(ap.add(320).cast()));
                    r11 = _mm512_add_epi16(r11, _mm512_loadu_si512(ap.add(352).cast()));
                    r12 = _mm512_add_epi16(r12, _mm512_loadu_si512(ap.add(384).cast()));
                    r13 = _mm512_add_epi16(r13, _mm512_loadu_si512(ap.add(416).cast()));
                    r14 = _mm512_add_epi16(r14, _mm512_loadu_si512(ap.add(448).cast()));
                    r15 = _mm512_add_epi16(r15, _mm512_loadu_si512(ap.add(480).cast()));
                }
                for r in removed {
                    let rp = r.as_ptr().add(offset);
                    r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512(rp.cast()));
                    r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512(rp.add(32).cast()));
                    r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512(rp.add(64).cast()));
                    r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512(rp.add(96).cast()));
                    r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512(rp.add(128).cast()));
                    r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512(rp.add(160).cast()));
                    r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512(rp.add(192).cast()));
                    r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512(rp.add(224).cast()));
                    r8 = _mm512_sub_epi16(r8, _mm512_loadu_si512(rp.add(256).cast()));
                    r9 = _mm512_sub_epi16(r9, _mm512_loadu_si512(rp.add(288).cast()));
                    r10 = _mm512_sub_epi16(r10, _mm512_loadu_si512(rp.add(320).cast()));
                    r11 = _mm512_sub_epi16(r11, _mm512_loadu_si512(rp.add(352).cast()));
                    r12 = _mm512_sub_epi16(r12, _mm512_loadu_si512(rp.add(384).cast()));
                    r13 = _mm512_sub_epi16(r13, _mm512_loadu_si512(rp.add(416).cast()));
                    r14 = _mm512_sub_epi16(r14, _mm512_loadu_si512(rp.add(448).cast()));
                    r15 = _mm512_sub_epi16(r15, _mm512_loadu_si512(rp.add(480).cast()));
                }

                _mm512_storeu_si512(p.cast(), r0);
                _mm512_storeu_si512(p.add(32).cast(), r1);
                _mm512_storeu_si512(p.add(64).cast(), r2);
                _mm512_storeu_si512(p.add(96).cast(), r3);
                _mm512_storeu_si512(p.add(128).cast(), r4);
                _mm512_storeu_si512(p.add(160).cast(), r5);
                _mm512_storeu_si512(p.add(192).cast(), r6);
                _mm512_storeu_si512(p.add(224).cast(), r7);
                _mm512_storeu_si512(p.add(256).cast(), r8);
                _mm512_storeu_si512(p.add(288).cast(), r9);
                _mm512_storeu_si512(p.add(320).cast(), r10);
                _mm512_storeu_si512(p.add(352).cast(), r11);
                _mm512_storeu_si512(p.add(384).cast(), r12);
                _mm512_storeu_si512(p.add(416).cast(), r13);
                _mm512_storeu_si512(p.add(448).cast(), r14);
                _mm512_storeu_si512(p.add(480).cast(), r15);
            }
            offset += 512;
        }
        while offset + 256 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 256 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm512_loadu_si512(p.cast());
                let mut r1 = _mm512_loadu_si512(p.add(32).cast());
                let mut r2 = _mm512_loadu_si512(p.add(64).cast());
                let mut r3 = _mm512_loadu_si512(p.add(96).cast());
                let mut r4 = _mm512_loadu_si512(p.add(128).cast());
                let mut r5 = _mm512_loadu_si512(p.add(160).cast());
                let mut r6 = _mm512_loadu_si512(p.add(192).cast());
                let mut r7 = _mm512_loadu_si512(p.add(224).cast());

                for a in added {
                    let ap = a.as_ptr().add(offset);
                    r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(ap.cast()));
                    r1 = _mm512_add_epi16(r1, _mm512_loadu_si512(ap.add(32).cast()));
                    r2 = _mm512_add_epi16(r2, _mm512_loadu_si512(ap.add(64).cast()));
                    r3 = _mm512_add_epi16(r3, _mm512_loadu_si512(ap.add(96).cast()));
                    r4 = _mm512_add_epi16(r4, _mm512_loadu_si512(ap.add(128).cast()));
                    r5 = _mm512_add_epi16(r5, _mm512_loadu_si512(ap.add(160).cast()));
                    r6 = _mm512_add_epi16(r6, _mm512_loadu_si512(ap.add(192).cast()));
                    r7 = _mm512_add_epi16(r7, _mm512_loadu_si512(ap.add(224).cast()));
                }
                for r in removed {
                    let rp = r.as_ptr().add(offset);
                    r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512(rp.cast()));
                    r1 = _mm512_sub_epi16(r1, _mm512_loadu_si512(rp.add(32).cast()));
                    r2 = _mm512_sub_epi16(r2, _mm512_loadu_si512(rp.add(64).cast()));
                    r3 = _mm512_sub_epi16(r3, _mm512_loadu_si512(rp.add(96).cast()));
                    r4 = _mm512_sub_epi16(r4, _mm512_loadu_si512(rp.add(128).cast()));
                    r5 = _mm512_sub_epi16(r5, _mm512_loadu_si512(rp.add(160).cast()));
                    r6 = _mm512_sub_epi16(r6, _mm512_loadu_si512(rp.add(192).cast()));
                    r7 = _mm512_sub_epi16(r7, _mm512_loadu_si512(rp.add(224).cast()));
                }

                _mm512_storeu_si512(p.cast(), r0);
                _mm512_storeu_si512(p.add(32).cast(), r1);
                _mm512_storeu_si512(p.add(64).cast(), r2);
                _mm512_storeu_si512(p.add(96).cast(), r3);
                _mm512_storeu_si512(p.add(128).cast(), r4);
                _mm512_storeu_si512(p.add(160).cast(), r5);
                _mm512_storeu_si512(p.add(192).cast(), r6);
                _mm512_storeu_si512(p.add(224).cast(), r7);
            }
            offset += 256;
        }
        while offset + 32 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 32 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = _mm512_loadu_si512(p.cast());
                for a in added {
                    r0 = _mm512_add_epi16(r0, _mm512_loadu_si512(a.as_ptr().add(offset).cast()));
                }
                for r in removed {
                    r0 = _mm512_sub_epi16(r0, _mm512_loadu_si512(r.as_ptr().add(offset).cast()));
                }
                _mm512_storeu_si512(p.cast(), r0);
            }
            offset += 32;
        }
        while offset < len {
            // SAFETY: caller ensures all slices have length == len and offset < len.
            unsafe {
                let mut v = *acc.get_unchecked(offset);
                for a in added {
                    v = v.wrapping_add(*a.get_unchecked(offset));
                }
                for r in removed {
                    v = v.wrapping_sub(*r.get_unchecked(offset));
                }
                *acc.get_unchecked_mut(offset) = v;
            }
            offset += 1;
        }
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn vec_add(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 128 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 128 <= len.
            unsafe {
                let v0 = _mm512_add_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i).cast()),
                    _mm512_loadu_si512(src_ptr.add(i).cast()),
                );
                let v1 = _mm512_add_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i + 32).cast()),
                    _mm512_loadu_si512(src_ptr.add(i + 32).cast()),
                );
                let v2 = _mm512_add_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i + 64).cast()),
                    _mm512_loadu_si512(src_ptr.add(i + 64).cast()),
                );
                let v3 = _mm512_add_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i + 96).cast()),
                    _mm512_loadu_si512(src_ptr.add(i + 96).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v0);
                _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), v1);
                _mm512_storeu_si512(dst_ptr.add(i + 64).cast(), v2);
                _mm512_storeu_si512(dst_ptr.add(i + 96).cast(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 32 <= len.
            unsafe {
                let a = _mm512_loadu_si512(dst_ptr.add(i).cast());
                let b = _mm512_loadu_si512(src_ptr.add(i).cast());
                _mm512_storeu_si512(dst_ptr.add(i).cast(), _mm512_add_epi16(a, b));
            }
            i += 32;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_add(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn vec_sub(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 128 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 128 <= len.
            unsafe {
                let v0 = _mm512_sub_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i).cast()),
                    _mm512_loadu_si512(src_ptr.add(i).cast()),
                );
                let v1 = _mm512_sub_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i + 32).cast()),
                    _mm512_loadu_si512(src_ptr.add(i + 32).cast()),
                );
                let v2 = _mm512_sub_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i + 64).cast()),
                    _mm512_loadu_si512(src_ptr.add(i + 64).cast()),
                );
                let v3 = _mm512_sub_epi16(
                    _mm512_loadu_si512(dst_ptr.add(i + 96).cast()),
                    _mm512_loadu_si512(src_ptr.add(i + 96).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v0);
                _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), v1);
                _mm512_storeu_si512(dst_ptr.add(i + 64).cast(), v2);
                _mm512_storeu_si512(dst_ptr.add(i + 96).cast(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 32 <= len.
            unsafe {
                let a = _mm512_loadu_si512(dst_ptr.add(i).cast());
                let b = _mm512_loadu_si512(src_ptr.add(i).cast());
                _mm512_storeu_si512(dst_ptr.add(i).cast(), _mm512_sub_epi16(a, b));
            }
            i += 32;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_sub(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub_ptr = sub.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 128 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 128 <= len.
            unsafe {
                let v0 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_loadu_si512(src_ptr.add(i).cast()),
                        _mm512_loadu_si512(sub_ptr.add(i).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i).cast()),
                );
                let v1 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_loadu_si512(src_ptr.add(i + 32).cast()),
                        _mm512_loadu_si512(sub_ptr.add(i + 32).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i + 32).cast()),
                );
                let v2 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_loadu_si512(src_ptr.add(i + 64).cast()),
                        _mm512_loadu_si512(sub_ptr.add(i + 64).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i + 64).cast()),
                );
                let v3 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_loadu_si512(src_ptr.add(i + 96).cast()),
                        _mm512_loadu_si512(sub_ptr.add(i + 96).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i + 96).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v0);
                _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), v1);
                _mm512_storeu_si512(dst_ptr.add(i + 64).cast(), v2);
                _mm512_storeu_si512(dst_ptr.add(i + 96).cast(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_loadu_si512(src_ptr.add(i).cast()),
                        _mm512_loadu_si512(sub_ptr.add(i).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v);
            }
            i += 32;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn copy_sub_sub_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 128 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 128 <= len.
            unsafe {
                let v0 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_sub_epi16(
                            _mm512_loadu_si512(src_ptr.add(i).cast()),
                            _mm512_loadu_si512(sub1_ptr.add(i).cast()),
                        ),
                        _mm512_loadu_si512(sub2_ptr.add(i).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i).cast()),
                );
                let v1 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_sub_epi16(
                            _mm512_loadu_si512(src_ptr.add(i + 32).cast()),
                            _mm512_loadu_si512(sub1_ptr.add(i + 32).cast()),
                        ),
                        _mm512_loadu_si512(sub2_ptr.add(i + 32).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i + 32).cast()),
                );
                let v2 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_sub_epi16(
                            _mm512_loadu_si512(src_ptr.add(i + 64).cast()),
                            _mm512_loadu_si512(sub1_ptr.add(i + 64).cast()),
                        ),
                        _mm512_loadu_si512(sub2_ptr.add(i + 64).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i + 64).cast()),
                );
                let v3 = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_sub_epi16(
                            _mm512_loadu_si512(src_ptr.add(i + 96).cast()),
                            _mm512_loadu_si512(sub1_ptr.add(i + 96).cast()),
                        ),
                        _mm512_loadu_si512(sub2_ptr.add(i + 96).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i + 96).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v0);
                _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), v1);
                _mm512_storeu_si512(dst_ptr.add(i + 64).cast(), v2);
                _mm512_storeu_si512(dst_ptr.add(i + 96).cast(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v = _mm512_add_epi16(
                    _mm512_sub_epi16(
                        _mm512_sub_epi16(
                            _mm512_loadu_si512(src_ptr.add(i).cast()),
                            _mm512_loadu_si512(sub1_ptr.add(i).cast()),
                        ),
                        _mm512_loadu_si512(sub2_ptr.add(i).cast()),
                    ),
                    _mm512_loadu_si512(add_ptr.add(i).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v);
            }
            i += 32;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn copy_sub_sub_add_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add1: &[i16],
        add2: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add1_ptr = add1.as_ptr();
        let add2_ptr = add2.as_ptr();
        let mut i = 0;

        while i + 128 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 128 <= len.
            unsafe {
                let v0 = _mm512_add_epi16(
                    _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_sub_epi16(
                                _mm512_loadu_si512(src_ptr.add(i).cast()),
                                _mm512_loadu_si512(sub1_ptr.add(i).cast()),
                            ),
                            _mm512_loadu_si512(sub2_ptr.add(i).cast()),
                        ),
                        _mm512_loadu_si512(add1_ptr.add(i).cast()),
                    ),
                    _mm512_loadu_si512(add2_ptr.add(i).cast()),
                );
                let v1 = _mm512_add_epi16(
                    _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_sub_epi16(
                                _mm512_loadu_si512(src_ptr.add(i + 32).cast()),
                                _mm512_loadu_si512(sub1_ptr.add(i + 32).cast()),
                            ),
                            _mm512_loadu_si512(sub2_ptr.add(i + 32).cast()),
                        ),
                        _mm512_loadu_si512(add1_ptr.add(i + 32).cast()),
                    ),
                    _mm512_loadu_si512(add2_ptr.add(i + 32).cast()),
                );
                let v2 = _mm512_add_epi16(
                    _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_sub_epi16(
                                _mm512_loadu_si512(src_ptr.add(i + 64).cast()),
                                _mm512_loadu_si512(sub1_ptr.add(i + 64).cast()),
                            ),
                            _mm512_loadu_si512(sub2_ptr.add(i + 64).cast()),
                        ),
                        _mm512_loadu_si512(add1_ptr.add(i + 64).cast()),
                    ),
                    _mm512_loadu_si512(add2_ptr.add(i + 64).cast()),
                );
                let v3 = _mm512_add_epi16(
                    _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_sub_epi16(
                                _mm512_loadu_si512(src_ptr.add(i + 96).cast()),
                                _mm512_loadu_si512(sub1_ptr.add(i + 96).cast()),
                            ),
                            _mm512_loadu_si512(sub2_ptr.add(i + 96).cast()),
                        ),
                        _mm512_loadu_si512(add1_ptr.add(i + 96).cast()),
                    ),
                    _mm512_loadu_si512(add2_ptr.add(i + 96).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v0);
                _mm512_storeu_si512(dst_ptr.add(i + 32).cast(), v1);
                _mm512_storeu_si512(dst_ptr.add(i + 64).cast(), v2);
                _mm512_storeu_si512(dst_ptr.add(i + 96).cast(), v3);
            }
            i += 128;
        }
        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v = _mm512_add_epi16(
                    _mm512_add_epi16(
                        _mm512_sub_epi16(
                            _mm512_sub_epi16(
                                _mm512_loadu_si512(src_ptr.add(i).cast()),
                                _mm512_loadu_si512(sub1_ptr.add(i).cast()),
                            ),
                            _mm512_loadu_si512(sub2_ptr.add(i).cast()),
                        ),
                        _mm512_loadu_si512(add1_ptr.add(i).cast()),
                    ),
                    _mm512_loadu_si512(add2_ptr.add(i).cast()),
                );
                _mm512_storeu_si512(dst_ptr.add(i).cast(), v);
            }
            i += 32;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add1.get_unchecked(i))
                    .wrapping_add(*add2.get_unchecked(i));
            }
            i += 1;
        }
    }

    /// Overflow-free `SCReLU` dot product accumulating directly into `i64` lanes (32 neurons/iter).
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        const { assert!(QA >= 0 && (QA as u32) * (QA as u32) <= u16::MAX as u32) };

        let len = acc.len();
        let mut sum0 = _mm512_setzero_si512();
        let mut sum1 = _mm512_setzero_si512();
        let mut sum2 = _mm512_setzero_si512();
        let mut sum3 = _mm512_setzero_si512();
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA);

        let mut i = 0;
        while i + 32 <= len {
            // SAFETY: caller ensures acc.len() == weights.len() and i + 32 <= len.
            unsafe {
                let a = _mm512_loadu_si512(acc.as_ptr().add(i).cast());
                let w = _mm512_loadu_si512(weights.as_ptr().add(i).cast());
                let clamped = _mm512_min_epi16(_mm512_max_epi16(a, zero), qa);

                let sq = _mm512_mullo_epi16(clamped, clamped);
                let w_sign = _mm512_srai_epi16(w, 15);

                let sq_lo = _mm512_unpacklo_epi16(sq, zero);
                let w_lo = _mm512_unpacklo_epi16(w, w_sign);
                sum0 = _mm512_add_epi64(sum0, _mm512_mul_epi32(sq_lo, w_lo));
                sum1 = _mm512_add_epi64(
                    sum1,
                    _mm512_mul_epi32(_mm512_srli_epi64(sq_lo, 32), _mm512_srli_epi64(w_lo, 32)),
                );

                let sq_hi = _mm512_unpackhi_epi16(sq, zero);
                let w_hi = _mm512_unpackhi_epi16(w, w_sign);
                sum2 = _mm512_add_epi64(sum2, _mm512_mul_epi32(sq_hi, w_hi));
                sum3 = _mm512_add_epi64(
                    sum3,
                    _mm512_mul_epi32(_mm512_srli_epi64(sq_hi, 32), _mm512_srli_epi64(w_hi, 32)),
                );
            }
            i += 32;
        }

        let sum = _mm512_add_epi64(_mm512_add_epi64(sum0, sum1), _mm512_add_epi64(sum2, sum3));
        let mut result = hsum_epi64(sum);

        while i < len {
            // SAFETY: caller ensures acc.len() == weights.len() and i < len.
            let (a, w) = unsafe { (*acc.get_unchecked(i), *weights.get_unchecked(i)) };
            let c = i64::from(a.clamp(0, QA));
            result += c * c * i64::from(w);
            i += 1;
        }
        result
    }

    /// Fast `vpmaddwd` `SCReLU` dot product for `|w| <= MAX_FAST_WEIGHT` (64 neurons/iter unrolled).
    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn screlu_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 16 i32 lanes per combined ZMM: 2048 / 16 = 128 neurons/lane -> <= 1.065e9 < i32::MAX.
        const BLOCK: usize = 2048;

        let len = acc.len();
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 32 <= len {
            let block_end = (i + BLOCK).min(len);
            let mut sum0 = _mm512_setzero_si512();
            let mut sum1 = _mm512_setzero_si512();

            while i + 64 <= block_end {
                // SAFETY: caller ensures acc.len() == weights.len() and i + 64 <= len.
                unsafe {
                    let a0 = _mm512_loadu_si512(acc.as_ptr().add(i).cast());
                    let w0 = _mm512_loadu_si512(weights.as_ptr().add(i).cast());
                    let c0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qa);
                    let vw0 = _mm512_mullo_epi16(c0, w0);
                    sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(vw0, c0));

                    let a1 = _mm512_loadu_si512(acc.as_ptr().add(i + 32).cast());
                    let w1 = _mm512_loadu_si512(weights.as_ptr().add(i + 32).cast());
                    let c1 = _mm512_min_epi16(_mm512_max_epi16(a1, zero), qa);
                    let vw1 = _mm512_mullo_epi16(c1, w1);
                    sum1 = _mm512_add_epi32(sum1, _mm512_madd_epi16(vw1, c1));
                }
                i += 64;
            }
            while i + 32 <= block_end {
                // SAFETY: caller ensures acc.len() == weights.len() and i + 32 <= len.
                unsafe {
                    let a = _mm512_loadu_si512(acc.as_ptr().add(i).cast());
                    let w = _mm512_loadu_si512(weights.as_ptr().add(i).cast());
                    let c = _mm512_min_epi16(_mm512_max_epi16(a, zero), qa);
                    let vw = _mm512_mullo_epi16(c, w);
                    sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(vw, c));
                }
                i += 32;
            }

            total += hsum_epi32_as_i64(_mm512_add_epi32(sum0, sum1));
        }

        while i < len {
            // SAFETY: caller ensures acc.len() == weights.len() and i < len.
            let (a, w) = unsafe { (*acc.get_unchecked(i), *weights.get_unchecked(i)) };
            let c = i64::from(a.clamp(0, QA));
            total += c * c * i64::from(w);
            i += 1;
        }
        total
    }

    /// Fused dual-perspective `vpmaddwd` `SCReLU` dot product for `|w| <= MAX_FAST_WEIGHT`.
    ///
    /// Processes 64 neurons per perspective per unrolled iteration (32-neuron tail),
    /// maintaining separate `i32` accumulators per perspective before widening to `i64`.
    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn screlu_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 2048;

        let len = us_acc.len();
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 32 <= len {
            let block_end = (i + BLOCK).min(len);
            let mut us0 = _mm512_setzero_si512();
            let mut us1 = _mm512_setzero_si512();
            let mut them0 = _mm512_setzero_si512();
            let mut them1 = _mm512_setzero_si512();

            while i + 64 <= block_end {
                // SAFETY: caller ensures all four slice lengths == len and i + 64 <= len.
                unsafe {
                    let ua0 = _mm512_loadu_si512(us_acc.as_ptr().add(i).cast());
                    let uw0 = _mm512_loadu_si512(us_weights.as_ptr().add(i).cast());
                    let uc0 = _mm512_min_epi16(_mm512_max_epi16(ua0, zero), qa);
                    us0 =
                        _mm512_add_epi32(us0, _mm512_madd_epi16(_mm512_mullo_epi16(uc0, uw0), uc0));

                    let ta0 = _mm512_loadu_si512(them_acc.as_ptr().add(i).cast());
                    let tw0 = _mm512_loadu_si512(them_weights.as_ptr().add(i).cast());
                    let tc0 = _mm512_min_epi16(_mm512_max_epi16(ta0, zero), qa);
                    them0 = _mm512_add_epi32(
                        them0,
                        _mm512_madd_epi16(_mm512_mullo_epi16(tc0, tw0), tc0),
                    );

                    let ua1 = _mm512_loadu_si512(us_acc.as_ptr().add(i + 32).cast());
                    let uw1 = _mm512_loadu_si512(us_weights.as_ptr().add(i + 32).cast());
                    let uc1 = _mm512_min_epi16(_mm512_max_epi16(ua1, zero), qa);
                    us1 =
                        _mm512_add_epi32(us1, _mm512_madd_epi16(_mm512_mullo_epi16(uc1, uw1), uc1));

                    let ta1 = _mm512_loadu_si512(them_acc.as_ptr().add(i + 32).cast());
                    let tw1 = _mm512_loadu_si512(them_weights.as_ptr().add(i + 32).cast());
                    let tc1 = _mm512_min_epi16(_mm512_max_epi16(ta1, zero), qa);
                    them1 = _mm512_add_epi32(
                        them1,
                        _mm512_madd_epi16(_mm512_mullo_epi16(tc1, tw1), tc1),
                    );
                }
                i += 64;
            }
            while i + 32 <= block_end {
                // SAFETY: caller ensures all four slice lengths == len and i + 32 <= len.
                unsafe {
                    let ua = _mm512_loadu_si512(us_acc.as_ptr().add(i).cast());
                    let uw = _mm512_loadu_si512(us_weights.as_ptr().add(i).cast());
                    let uc = _mm512_min_epi16(_mm512_max_epi16(ua, zero), qa);
                    us0 = _mm512_add_epi32(us0, _mm512_madd_epi16(_mm512_mullo_epi16(uc, uw), uc));

                    let ta = _mm512_loadu_si512(them_acc.as_ptr().add(i).cast());
                    let tw = _mm512_loadu_si512(them_weights.as_ptr().add(i).cast());
                    let tc = _mm512_min_epi16(_mm512_max_epi16(ta, zero), qa);
                    them0 =
                        _mm512_add_epi32(them0, _mm512_madd_epi16(_mm512_mullo_epi16(tc, tw), tc));
                }
                i += 32;
            }

            total += hsum_epi32_as_i64(_mm512_add_epi32(us0, us1))
                + hsum_epi32_as_i64(_mm512_add_epi32(them0, them1));
        }

        while i < len {
            // SAFETY: caller ensures all four slice lengths == len and i < len.
            let (ua, uw, ta, tw) = unsafe {
                (
                    *us_acc.get_unchecked(i),
                    *us_weights.get_unchecked(i),
                    *them_acc.get_unchecked(i),
                    *them_weights.get_unchecked(i),
                )
            };
            let uc = i64::from(ua.clamp(0, QA));
            let tc = i64::from(ta.clamp(0, QA));
            total += uc * uc * i64::from(uw) + tc * tc * i64::from(tw);
            i += 1;
        }
        total
    }

    /// Overflow-free split-half `CReLU` `PairwiseMul` dot product accumulating into `i64` lanes (32 pairs/iter).
    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn pairwise_dot(acc: &[i16], weights: &[i16]) -> i64 {
        const { assert!(QA >= 0 && (QA as u32) * (QA as u32) <= u16::MAX as u32) };

        let half = weights.len();
        let lo_ptr = acc.as_ptr();
        // SAFETY: caller ensures acc.len() == 2 * half.
        let hi_ptr = unsafe { acc.as_ptr().add(half) };
        let w_ptr = weights.as_ptr();

        let mut sum0 = _mm512_setzero_si512();
        let mut sum1 = _mm512_setzero_si512();
        let mut sum2 = _mm512_setzero_si512();
        let mut sum3 = _mm512_setzero_si512();
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA);

        let mut i = 0;
        while i + 32 <= half {
            // SAFETY: caller ensures acc.len() == 2 * half, weights.len() == half, and i + 32 <= half.
            unsafe {
                let a = _mm512_loadu_si512(lo_ptr.add(i).cast());
                let b = _mm512_loadu_si512(hi_ptr.add(i).cast());
                let w = _mm512_loadu_si512(w_ptr.add(i).cast());
                let ca = _mm512_min_epi16(_mm512_max_epi16(a, zero), qa);
                let cb = _mm512_min_epi16(_mm512_max_epi16(b, zero), qa);

                let prod = _mm512_mullo_epi16(ca, cb);
                let w_sign = _mm512_srai_epi16(w, 15);

                let prod_lo = _mm512_unpacklo_epi16(prod, zero);
                let w_lo = _mm512_unpacklo_epi16(w, w_sign);
                sum0 = _mm512_add_epi64(sum0, _mm512_mul_epi32(prod_lo, w_lo));
                sum1 = _mm512_add_epi64(
                    sum1,
                    _mm512_mul_epi32(_mm512_srli_epi64(prod_lo, 32), _mm512_srli_epi64(w_lo, 32)),
                );

                let prod_hi = _mm512_unpackhi_epi16(prod, zero);
                let w_hi = _mm512_unpackhi_epi16(w, w_sign);
                sum2 = _mm512_add_epi64(sum2, _mm512_mul_epi32(prod_hi, w_hi));
                sum3 = _mm512_add_epi64(
                    sum3,
                    _mm512_mul_epi32(_mm512_srli_epi64(prod_hi, 32), _mm512_srli_epi64(w_hi, 32)),
                );
            }
            i += 32;
        }

        let sum = _mm512_add_epi64(_mm512_add_epi64(sum0, sum1), _mm512_add_epi64(sum2, sum3));
        let mut result = hsum_epi64(sum);

        while i < half {
            // SAFETY: caller ensures valid lengths and i < half.
            let (a, b, w) = unsafe {
                (
                    *acc.get_unchecked(i),
                    *acc.get_unchecked(half + i),
                    *weights.get_unchecked(i),
                )
            };
            result += i64::from(a.clamp(0, QA)) * i64::from(b.clamp(0, QA)) * i64::from(w);
            i += 1;
        }
        result
    }

    /// Fast `vpmaddwd` split-half `CReLU` `PairwiseMul` dot product for `|w| <= MAX_FAST_WEIGHT` (64 pairs/iter).
    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn pairwise_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 16 i32 lanes per combined ZMM: 2048 / 16 = 128 pairs/lane -> <= 1.065e9 < i32::MAX.
        const BLOCK: usize = 2048;

        let half = weights.len();
        let lo_ptr = acc.as_ptr();
        // SAFETY: caller ensures acc.len() == 2 * half.
        let hi_ptr = unsafe { acc.as_ptr().add(half) };
        let w_ptr = weights.as_ptr();
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 32 <= half {
            let block_end = (i + BLOCK).min(half);
            let mut sum0 = _mm512_setzero_si512();
            let mut sum1 = _mm512_setzero_si512();

            while i + 64 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 64 <= half.
                unsafe {
                    let a0 = _mm512_loadu_si512(lo_ptr.add(i).cast());
                    let b0 = _mm512_loadu_si512(hi_ptr.add(i).cast());
                    let w0 = _mm512_loadu_si512(w_ptr.add(i).cast());
                    let ca0 = _mm512_min_epi16(_mm512_max_epi16(a0, zero), qa);
                    let cb0 = _mm512_min_epi16(_mm512_max_epi16(b0, zero), qa);
                    let vw0 = _mm512_mullo_epi16(ca0, w0);
                    sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(vw0, cb0));

                    let a1 = _mm512_loadu_si512(lo_ptr.add(i + 32).cast());
                    let b1 = _mm512_loadu_si512(hi_ptr.add(i + 32).cast());
                    let w1 = _mm512_loadu_si512(w_ptr.add(i + 32).cast());
                    let ca1 = _mm512_min_epi16(_mm512_max_epi16(a1, zero), qa);
                    let cb1 = _mm512_min_epi16(_mm512_max_epi16(b1, zero), qa);
                    let vw1 = _mm512_mullo_epi16(ca1, w1);
                    sum1 = _mm512_add_epi32(sum1, _mm512_madd_epi16(vw1, cb1));
                }
                i += 64;
            }
            while i + 32 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 32 <= half.
                unsafe {
                    let a = _mm512_loadu_si512(lo_ptr.add(i).cast());
                    let b = _mm512_loadu_si512(hi_ptr.add(i).cast());
                    let w = _mm512_loadu_si512(w_ptr.add(i).cast());
                    let ca = _mm512_min_epi16(_mm512_max_epi16(a, zero), qa);
                    let cb = _mm512_min_epi16(_mm512_max_epi16(b, zero), qa);
                    let vw = _mm512_mullo_epi16(ca, w);
                    sum0 = _mm512_add_epi32(sum0, _mm512_madd_epi16(vw, cb));
                }
                i += 32;
            }

            total += hsum_epi32_as_i64(_mm512_add_epi32(sum0, sum1));
        }

        while i < half {
            // SAFETY: caller ensures valid lengths and i < half.
            let (a, b, w) = unsafe {
                (
                    *acc.get_unchecked(i),
                    *acc.get_unchecked(half + i),
                    *weights.get_unchecked(i),
                )
            };
            total += i64::from(a.clamp(0, QA)) * i64::from(b.clamp(0, QA)) * i64::from(w);
            i += 1;
        }
        total
    }

    /// Fused dual-perspective `vpmaddwd` split-half `CReLU` `PairwiseMul` dot product
    /// for `|w| <= MAX_FAST_WEIGHT` (64 pairs per perspective per iteration).
    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    pub unsafe fn pairwise_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 2048;

        let half = us_weights.len();
        let us_lo = us_acc.as_ptr();
        let them_lo = them_acc.as_ptr();
        // SAFETY: caller ensures us_acc.len() == them_acc.len() == 2 * half.
        let (us_hi, them_hi) = unsafe { (us_acc.as_ptr().add(half), them_acc.as_ptr().add(half)) };
        let uw_ptr = us_weights.as_ptr();
        let tw_ptr = them_weights.as_ptr();
        let zero = _mm512_setzero_si512();
        let qa = _mm512_set1_epi16(QA);
        let mut total = 0i64;
        let mut i = 0;

        while i + 32 <= half {
            let block_end = (i + BLOCK).min(half);
            let mut us0 = _mm512_setzero_si512();
            let mut us1 = _mm512_setzero_si512();
            let mut them0 = _mm512_setzero_si512();
            let mut them1 = _mm512_setzero_si512();

            while i + 64 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 64 <= half.
                unsafe {
                    let ua0 = _mm512_loadu_si512(us_lo.add(i).cast());
                    let ub0 = _mm512_loadu_si512(us_hi.add(i).cast());
                    let uw0 = _mm512_loadu_si512(uw_ptr.add(i).cast());
                    let uca0 = _mm512_min_epi16(_mm512_max_epi16(ua0, zero), qa);
                    let ucb0 = _mm512_min_epi16(_mm512_max_epi16(ub0, zero), qa);
                    us0 = _mm512_add_epi32(
                        us0,
                        _mm512_madd_epi16(_mm512_mullo_epi16(uca0, uw0), ucb0),
                    );

                    let ta0 = _mm512_loadu_si512(them_lo.add(i).cast());
                    let tb0 = _mm512_loadu_si512(them_hi.add(i).cast());
                    let tw0 = _mm512_loadu_si512(tw_ptr.add(i).cast());
                    let tca0 = _mm512_min_epi16(_mm512_max_epi16(ta0, zero), qa);
                    let tcb0 = _mm512_min_epi16(_mm512_max_epi16(tb0, zero), qa);
                    them0 = _mm512_add_epi32(
                        them0,
                        _mm512_madd_epi16(_mm512_mullo_epi16(tca0, tw0), tcb0),
                    );

                    let ua1 = _mm512_loadu_si512(us_lo.add(i + 32).cast());
                    let ub1 = _mm512_loadu_si512(us_hi.add(i + 32).cast());
                    let uw1 = _mm512_loadu_si512(uw_ptr.add(i + 32).cast());
                    let uca1 = _mm512_min_epi16(_mm512_max_epi16(ua1, zero), qa);
                    let ucb1 = _mm512_min_epi16(_mm512_max_epi16(ub1, zero), qa);
                    us1 = _mm512_add_epi32(
                        us1,
                        _mm512_madd_epi16(_mm512_mullo_epi16(uca1, uw1), ucb1),
                    );

                    let ta1 = _mm512_loadu_si512(them_lo.add(i + 32).cast());
                    let tb1 = _mm512_loadu_si512(them_hi.add(i + 32).cast());
                    let tw1 = _mm512_loadu_si512(tw_ptr.add(i + 32).cast());
                    let tca1 = _mm512_min_epi16(_mm512_max_epi16(ta1, zero), qa);
                    let tcb1 = _mm512_min_epi16(_mm512_max_epi16(tb1, zero), qa);
                    them1 = _mm512_add_epi32(
                        them1,
                        _mm512_madd_epi16(_mm512_mullo_epi16(tca1, tw1), tcb1),
                    );
                }
                i += 64;
            }
            while i + 32 <= block_end {
                // SAFETY: caller ensures valid lengths and i + 32 <= half.
                unsafe {
                    let ua = _mm512_loadu_si512(us_lo.add(i).cast());
                    let ub = _mm512_loadu_si512(us_hi.add(i).cast());
                    let uw = _mm512_loadu_si512(uw_ptr.add(i).cast());
                    let uca = _mm512_min_epi16(_mm512_max_epi16(ua, zero), qa);
                    let ucb = _mm512_min_epi16(_mm512_max_epi16(ub, zero), qa);
                    us0 =
                        _mm512_add_epi32(us0, _mm512_madd_epi16(_mm512_mullo_epi16(uca, uw), ucb));

                    let ta = _mm512_loadu_si512(them_lo.add(i).cast());
                    let tb = _mm512_loadu_si512(them_hi.add(i).cast());
                    let tw = _mm512_loadu_si512(tw_ptr.add(i).cast());
                    let tca = _mm512_min_epi16(_mm512_max_epi16(ta, zero), qa);
                    let tcb = _mm512_min_epi16(_mm512_max_epi16(tb, zero), qa);
                    them0 = _mm512_add_epi32(
                        them0,
                        _mm512_madd_epi16(_mm512_mullo_epi16(tca, tw), tcb),
                    );
                }
                i += 32;
            }

            total += hsum_epi32_as_i64(_mm512_add_epi32(us0, us1))
                + hsum_epi32_as_i64(_mm512_add_epi32(them0, them1));
        }

        while i < half {
            // SAFETY: caller ensures valid lengths and i < half.
            let (ua, ub, uw, ta, tb, tw) = unsafe {
                (
                    *us_acc.get_unchecked(i),
                    *us_acc.get_unchecked(half + i),
                    *us_weights.get_unchecked(i),
                    *them_acc.get_unchecked(i),
                    *them_acc.get_unchecked(half + i),
                    *them_weights.get_unchecked(i),
                )
            };
            total += i64::from(ua.clamp(0, QA)) * i64::from(ub.clamp(0, QA)) * i64::from(uw)
                + i64::from(ta.clamp(0, QA)) * i64::from(tb.clamp(0, QA)) * i64::from(tw);
            i += 1;
        }
        total
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    fn hsum_epi64(v: __m512i) -> i64 {
        let lo256 = _mm512_castsi512_si256(v);
        let hi256 = _mm512_extracti64x4_epi64(v, 1);
        let sum256 = _mm256_add_epi64(lo256, hi256);
        let lo128 = _mm256_castsi256_si128(sum256);
        let hi128 = _mm256_extracti128_si256(sum256, 1);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        _mm_cvtsi128_si64(_mm_add_epi64(sum128, hi64))
    }

    #[allow(dead_code)]
    #[target_feature(enable = "avx512bw,avx512vl")]
    #[inline]
    fn hsum_epi32_as_i64(v: __m512i) -> i64 {
        let lo256 = _mm512_castsi512_si256(v);
        let hi256 = _mm512_extracti64x4_epi64(v, 1);
        let lo64 = _mm512_cvtepi32_epi64(lo256);
        let hi64 = _mm512_cvtepi32_epi64(hi256);
        hsum_epi64(_mm512_add_epi64(lo64, hi64))
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{
        vaddq_s16, vaddq_s64, vaddvq_s64, vdupq_n_s16, vdupq_n_s32, vdupq_n_s64, vget_high_s16,
        vget_high_s32, vget_low_s16, vget_low_s32, vld1q_s16, vmaxq_s16, vminq_s16, vmlal_s16,
        vmlal_s32, vmovl_s16, vmulq_s16, vmulq_s32, vpaddlq_s32, vst1q_s16, vsubq_s16,
    };

    use super::{MAX_FAST_WEIGHT, QA};

    #[inline]
    pub unsafe fn accumulate_features<const H: usize>(
        dst: &mut [i16; H],
        biases: &[i16; H],
        ft_weights: &[[i16; H]],
        features: &[usize],
    ) {
        const CHUNK: usize = 64; // 8 x 8 i16 lanes in 8 NEON registers
        let mut offset = 0;

        while offset + CHUNK <= H {
            // SAFETY: offset + 64 <= H for every iteration; ft_weights[f] bounds-checked.
            unsafe {
                let b_ptr = biases.as_ptr().add(offset);
                let mut r0 = vld1q_s16(b_ptr);
                let mut r1 = vld1q_s16(b_ptr.add(8));
                let mut r2 = vld1q_s16(b_ptr.add(16));
                let mut r3 = vld1q_s16(b_ptr.add(24));
                let mut r4 = vld1q_s16(b_ptr.add(32));
                let mut r5 = vld1q_s16(b_ptr.add(40));
                let mut r6 = vld1q_s16(b_ptr.add(48));
                let mut r7 = vld1q_s16(b_ptr.add(56));

                for &f in features {
                    let w_ptr = ft_weights[f].as_ptr().add(offset);
                    r0 = vaddq_s16(r0, vld1q_s16(w_ptr));
                    r1 = vaddq_s16(r1, vld1q_s16(w_ptr.add(8)));
                    r2 = vaddq_s16(r2, vld1q_s16(w_ptr.add(16)));
                    r3 = vaddq_s16(r3, vld1q_s16(w_ptr.add(24)));
                    r4 = vaddq_s16(r4, vld1q_s16(w_ptr.add(32)));
                    r5 = vaddq_s16(r5, vld1q_s16(w_ptr.add(40)));
                    r6 = vaddq_s16(r6, vld1q_s16(w_ptr.add(48)));
                    r7 = vaddq_s16(r7, vld1q_s16(w_ptr.add(56)));
                }

                let d_ptr = dst.as_mut_ptr().add(offset);
                vst1q_s16(d_ptr, r0);
                vst1q_s16(d_ptr.add(8), r1);
                vst1q_s16(d_ptr.add(16), r2);
                vst1q_s16(d_ptr.add(24), r3);
                vst1q_s16(d_ptr.add(32), r4);
                vst1q_s16(d_ptr.add(40), r5);
                vst1q_s16(d_ptr.add(48), r6);
                vst1q_s16(d_ptr.add(56), r7);
            }
            offset += CHUNK;
        }
        while offset + 8 <= H {
            // SAFETY: offset + 8 <= H; ft_weights[f] bounds-checked.
            unsafe {
                let mut r0 = vld1q_s16(biases.as_ptr().add(offset));
                for &f in features {
                    r0 = vaddq_s16(r0, vld1q_s16(ft_weights[f].as_ptr().add(offset)));
                }
                vst1q_s16(dst.as_mut_ptr().add(offset), r0);
            }
            offset += 8;
        }
        while offset < H {
            let mut v = biases[offset];
            for &f in features {
                v = v.wrapping_add(ft_weights[f][offset]);
            }
            dst[offset] = v;
            offset += 1;
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub unsafe fn add_sub_many(acc: &mut [i16], added: &[&[i16]], removed: &[&[i16]]) {
        let len = acc.len();
        let acc_ptr = acc.as_mut_ptr();
        let mut offset = 0;

        while offset + 64 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 64 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = vld1q_s16(p);
                let mut r1 = vld1q_s16(p.add(8));
                let mut r2 = vld1q_s16(p.add(16));
                let mut r3 = vld1q_s16(p.add(24));
                let mut r4 = vld1q_s16(p.add(32));
                let mut r5 = vld1q_s16(p.add(40));
                let mut r6 = vld1q_s16(p.add(48));
                let mut r7 = vld1q_s16(p.add(56));

                for a in added {
                    let ap = a.as_ptr().add(offset);
                    r0 = vaddq_s16(r0, vld1q_s16(ap));
                    r1 = vaddq_s16(r1, vld1q_s16(ap.add(8)));
                    r2 = vaddq_s16(r2, vld1q_s16(ap.add(16)));
                    r3 = vaddq_s16(r3, vld1q_s16(ap.add(24)));
                    r4 = vaddq_s16(r4, vld1q_s16(ap.add(32)));
                    r5 = vaddq_s16(r5, vld1q_s16(ap.add(40)));
                    r6 = vaddq_s16(r6, vld1q_s16(ap.add(48)));
                    r7 = vaddq_s16(r7, vld1q_s16(ap.add(56)));
                }
                for r in removed {
                    let rp = r.as_ptr().add(offset);
                    r0 = vsubq_s16(r0, vld1q_s16(rp));
                    r1 = vsubq_s16(r1, vld1q_s16(rp.add(8)));
                    r2 = vsubq_s16(r2, vld1q_s16(rp.add(16)));
                    r3 = vsubq_s16(r3, vld1q_s16(rp.add(24)));
                    r4 = vsubq_s16(r4, vld1q_s16(rp.add(32)));
                    r5 = vsubq_s16(r5, vld1q_s16(rp.add(40)));
                    r6 = vsubq_s16(r6, vld1q_s16(rp.add(48)));
                    r7 = vsubq_s16(r7, vld1q_s16(rp.add(56)));
                }

                vst1q_s16(p, r0);
                vst1q_s16(p.add(8), r1);
                vst1q_s16(p.add(16), r2);
                vst1q_s16(p.add(24), r3);
                vst1q_s16(p.add(32), r4);
                vst1q_s16(p.add(40), r5);
                vst1q_s16(p.add(48), r6);
                vst1q_s16(p.add(56), r7);
            }
            offset += 64;
        }
        while offset + 8 <= len {
            // SAFETY: caller ensures all slices have length == len and offset + 8 <= len.
            unsafe {
                let p = acc_ptr.add(offset);
                let mut r0 = vld1q_s16(p);
                for a in added {
                    r0 = vaddq_s16(r0, vld1q_s16(a.as_ptr().add(offset)));
                }
                for r in removed {
                    r0 = vsubq_s16(r0, vld1q_s16(r.as_ptr().add(offset)));
                }
                vst1q_s16(p, r0);
            }
            offset += 8;
        }
        while offset < len {
            // SAFETY: caller ensures all slices have length == len and offset < len.
            unsafe {
                let mut v = *acc.get_unchecked(offset);
                for a in added {
                    v = v.wrapping_add(*a.get_unchecked(offset));
                }
                for r in removed {
                    v = v.wrapping_sub(*r.get_unchecked(offset));
                }
                *acc.get_unchecked_mut(offset) = v;
            }
            offset += 1;
        }
    }

    #[inline]
    pub unsafe fn vec_add(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 32 <= len.
            unsafe {
                let v0 = vaddq_s16(vld1q_s16(dst_ptr.add(i)), vld1q_s16(src_ptr.add(i)));
                let v1 = vaddq_s16(vld1q_s16(dst_ptr.add(i + 8)), vld1q_s16(src_ptr.add(i + 8)));
                let v2 = vaddq_s16(
                    vld1q_s16(dst_ptr.add(i + 16)),
                    vld1q_s16(src_ptr.add(i + 16)),
                );
                let v3 = vaddq_s16(
                    vld1q_s16(dst_ptr.add(i + 24)),
                    vld1q_s16(src_ptr.add(i + 24)),
                );
                vst1q_s16(dst_ptr.add(i), v0);
                vst1q_s16(dst_ptr.add(i + 8), v1);
                vst1q_s16(dst_ptr.add(i + 16), v2);
                vst1q_s16(dst_ptr.add(i + 24), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 8 <= len.
            unsafe {
                let a = vld1q_s16(dst_ptr.add(i));
                let b = vld1q_s16(src_ptr.add(i));
                vst1q_s16(dst_ptr.add(i), vaddq_s16(a, b));
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_add(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[inline]
    pub unsafe fn vec_sub(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 32 <= len.
            unsafe {
                let v0 = vsubq_s16(vld1q_s16(dst_ptr.add(i)), vld1q_s16(src_ptr.add(i)));
                let v1 = vsubq_s16(vld1q_s16(dst_ptr.add(i + 8)), vld1q_s16(src_ptr.add(i + 8)));
                let v2 = vsubq_s16(
                    vld1q_s16(dst_ptr.add(i + 16)),
                    vld1q_s16(src_ptr.add(i + 16)),
                );
                let v3 = vsubq_s16(
                    vld1q_s16(dst_ptr.add(i + 24)),
                    vld1q_s16(src_ptr.add(i + 24)),
                );
                vst1q_s16(dst_ptr.add(i), v0);
                vst1q_s16(dst_ptr.add(i + 8), v1);
                vst1q_s16(dst_ptr.add(i + 16), v2);
                vst1q_s16(dst_ptr.add(i + 24), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures dst.len() == src.len() and i + 8 <= len.
            unsafe {
                let a = vld1q_s16(dst_ptr.add(i));
                let b = vld1q_s16(src_ptr.add(i));
                vst1q_s16(dst_ptr.add(i), vsubq_s16(a, b));
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures dst.len() == src.len() and i < len.
            unsafe {
                let d = dst.get_unchecked_mut(i);
                *d = d.wrapping_sub(*src.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[inline]
    pub unsafe fn copy_sub_add(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub_ptr = sub.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v0 = vaddq_s16(
                    vsubq_s16(vld1q_s16(src_ptr.add(i)), vld1q_s16(sub_ptr.add(i))),
                    vld1q_s16(add_ptr.add(i)),
                );
                let v1 = vaddq_s16(
                    vsubq_s16(vld1q_s16(src_ptr.add(i + 8)), vld1q_s16(sub_ptr.add(i + 8))),
                    vld1q_s16(add_ptr.add(i + 8)),
                );
                let v2 = vaddq_s16(
                    vsubq_s16(
                        vld1q_s16(src_ptr.add(i + 16)),
                        vld1q_s16(sub_ptr.add(i + 16)),
                    ),
                    vld1q_s16(add_ptr.add(i + 16)),
                );
                let v3 = vaddq_s16(
                    vsubq_s16(
                        vld1q_s16(src_ptr.add(i + 24)),
                        vld1q_s16(sub_ptr.add(i + 24)),
                    ),
                    vld1q_s16(add_ptr.add(i + 24)),
                );
                vst1q_s16(dst_ptr.add(i), v0);
                vst1q_s16(dst_ptr.add(i + 8), v1);
                vst1q_s16(dst_ptr.add(i + 16), v2);
                vst1q_s16(dst_ptr.add(i + 24), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 8 <= len.
            unsafe {
                let v = vaddq_s16(
                    vsubq_s16(vld1q_s16(src_ptr.add(i)), vld1q_s16(sub_ptr.add(i))),
                    vld1q_s16(add_ptr.add(i)),
                );
                vst1q_s16(dst_ptr.add(i), v);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[inline]
    pub unsafe fn copy_sub_sub_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add_ptr = add.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v0 = vaddq_s16(
                    vsubq_s16(
                        vsubq_s16(vld1q_s16(src_ptr.add(i)), vld1q_s16(sub1_ptr.add(i))),
                        vld1q_s16(sub2_ptr.add(i)),
                    ),
                    vld1q_s16(add_ptr.add(i)),
                );
                let v1 = vaddq_s16(
                    vsubq_s16(
                        vsubq_s16(
                            vld1q_s16(src_ptr.add(i + 8)),
                            vld1q_s16(sub1_ptr.add(i + 8)),
                        ),
                        vld1q_s16(sub2_ptr.add(i + 8)),
                    ),
                    vld1q_s16(add_ptr.add(i + 8)),
                );
                let v2 = vaddq_s16(
                    vsubq_s16(
                        vsubq_s16(
                            vld1q_s16(src_ptr.add(i + 16)),
                            vld1q_s16(sub1_ptr.add(i + 16)),
                        ),
                        vld1q_s16(sub2_ptr.add(i + 16)),
                    ),
                    vld1q_s16(add_ptr.add(i + 16)),
                );
                let v3 = vaddq_s16(
                    vsubq_s16(
                        vsubq_s16(
                            vld1q_s16(src_ptr.add(i + 24)),
                            vld1q_s16(sub1_ptr.add(i + 24)),
                        ),
                        vld1q_s16(sub2_ptr.add(i + 24)),
                    ),
                    vld1q_s16(add_ptr.add(i + 24)),
                );
                vst1q_s16(dst_ptr.add(i), v0);
                vst1q_s16(dst_ptr.add(i + 8), v1);
                vst1q_s16(dst_ptr.add(i + 16), v2);
                vst1q_s16(dst_ptr.add(i + 24), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 8 <= len.
            unsafe {
                let v = vaddq_s16(
                    vsubq_s16(
                        vsubq_s16(vld1q_s16(src_ptr.add(i)), vld1q_s16(sub1_ptr.add(i))),
                        vld1q_s16(sub2_ptr.add(i)),
                    ),
                    vld1q_s16(add_ptr.add(i)),
                );
                vst1q_s16(dst_ptr.add(i), v);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add.get_unchecked(i));
            }
            i += 1;
        }
    }

    #[inline]
    pub unsafe fn copy_sub_sub_add_add(
        dst: &mut [i16],
        src: &[i16],
        sub1: &[i16],
        sub2: &[i16],
        add1: &[i16],
        add2: &[i16],
    ) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let sub1_ptr = sub1.as_ptr();
        let sub2_ptr = sub2.as_ptr();
        let add1_ptr = add1.as_ptr();
        let add2_ptr = add2.as_ptr();
        let mut i = 0;

        while i + 32 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 32 <= len.
            unsafe {
                let v0 = vaddq_s16(
                    vaddq_s16(
                        vsubq_s16(
                            vsubq_s16(vld1q_s16(src_ptr.add(i)), vld1q_s16(sub1_ptr.add(i))),
                            vld1q_s16(sub2_ptr.add(i)),
                        ),
                        vld1q_s16(add1_ptr.add(i)),
                    ),
                    vld1q_s16(add2_ptr.add(i)),
                );
                let v1 = vaddq_s16(
                    vaddq_s16(
                        vsubq_s16(
                            vsubq_s16(
                                vld1q_s16(src_ptr.add(i + 8)),
                                vld1q_s16(sub1_ptr.add(i + 8)),
                            ),
                            vld1q_s16(sub2_ptr.add(i + 8)),
                        ),
                        vld1q_s16(add1_ptr.add(i + 8)),
                    ),
                    vld1q_s16(add2_ptr.add(i + 8)),
                );
                let v2 = vaddq_s16(
                    vaddq_s16(
                        vsubq_s16(
                            vsubq_s16(
                                vld1q_s16(src_ptr.add(i + 16)),
                                vld1q_s16(sub1_ptr.add(i + 16)),
                            ),
                            vld1q_s16(sub2_ptr.add(i + 16)),
                        ),
                        vld1q_s16(add1_ptr.add(i + 16)),
                    ),
                    vld1q_s16(add2_ptr.add(i + 16)),
                );
                let v3 = vaddq_s16(
                    vaddq_s16(
                        vsubq_s16(
                            vsubq_s16(
                                vld1q_s16(src_ptr.add(i + 24)),
                                vld1q_s16(sub1_ptr.add(i + 24)),
                            ),
                            vld1q_s16(sub2_ptr.add(i + 24)),
                        ),
                        vld1q_s16(add1_ptr.add(i + 24)),
                    ),
                    vld1q_s16(add2_ptr.add(i + 24)),
                );
                vst1q_s16(dst_ptr.add(i), v0);
                vst1q_s16(dst_ptr.add(i + 8), v1);
                vst1q_s16(dst_ptr.add(i + 16), v2);
                vst1q_s16(dst_ptr.add(i + 24), v3);
            }
            i += 32;
        }
        while i + 8 <= len {
            // SAFETY: caller ensures all slice lengths == len and i + 8 <= len.
            unsafe {
                let v = vaddq_s16(
                    vaddq_s16(
                        vsubq_s16(
                            vsubq_s16(vld1q_s16(src_ptr.add(i)), vld1q_s16(sub1_ptr.add(i))),
                            vld1q_s16(sub2_ptr.add(i)),
                        ),
                        vld1q_s16(add1_ptr.add(i)),
                    ),
                    vld1q_s16(add2_ptr.add(i)),
                );
                vst1q_s16(dst_ptr.add(i), v);
            }
            i += 8;
        }
        while i < len {
            // SAFETY: caller ensures all slice lengths == len and i < len.
            unsafe {
                *dst.get_unchecked_mut(i) = (*src.get_unchecked(i))
                    .wrapping_sub(*sub1.get_unchecked(i))
                    .wrapping_sub(*sub2.get_unchecked(i))
                    .wrapping_add(*add1.get_unchecked(i))
                    .wrapping_add(*add2.get_unchecked(i));
            }
            i += 1;
        }
    }

    /// Overflow-free `SCReLU` dot product accumulating directly into `i64` lanes via `vmlal_s32`.
    #[inline]
    pub unsafe fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        // SAFETY: caller ensures acc.len() == weights.len() and NEON is mandatory on AArch64.
        unsafe {
            let len = acc.len();
            let mut sum0 = vdupq_n_s64(0);
            let mut sum1 = vdupq_n_s64(0);
            let zero = vdupq_n_s16(0);
            let qa = vdupq_n_s16(QA);

            let mut i = 0;
            while i + 8 <= len {
                let a = vld1q_s16(acc.as_ptr().add(i));
                let w = vld1q_s16(weights.as_ptr().add(i));
                let clamped = vminq_s16(vmaxq_s16(a, zero), qa);

                let clamp_lo = vmovl_s16(vget_low_s16(clamped));
                let w_lo = vmovl_s16(vget_low_s16(w));
                let sq_lo = vmulq_s32(clamp_lo, clamp_lo);
                sum0 = vmlal_s32(sum0, vget_low_s32(sq_lo), vget_low_s32(w_lo));
                sum1 = vmlal_s32(sum1, vget_high_s32(sq_lo), vget_high_s32(w_lo));

                let clamp_hi = vmovl_s16(vget_high_s16(clamped));
                let w_hi = vmovl_s16(vget_high_s16(w));
                let sq_hi = vmulq_s32(clamp_hi, clamp_hi);
                sum0 = vmlal_s32(sum0, vget_low_s32(sq_hi), vget_low_s32(w_hi));
                sum1 = vmlal_s32(sum1, vget_high_s32(sq_hi), vget_high_s32(w_hi));

                i += 8;
            }

            let mut result = vaddvq_s64(vaddq_s64(sum0, sum1));

            while i < len {
                let c = i64::from((*acc.get_unchecked(i)).clamp(0, QA));
                result += c * c * i64::from(*weights.get_unchecked(i));
                i += 1;
            }
            result
        }
    }

    /// Fast `vmulq_s16` + `vmlal_s16` `SCReLU` dot product with 4 independent `int32x4_t`
    /// accumulators for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn screlu_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 2048;

        // SAFETY: caller ensures acc.len() == weights.len() and NEON is mandatory on AArch64.
        unsafe {
            let len = acc.len();
            let zero = vdupq_n_s16(0);
            let qa = vdupq_n_s16(QA);
            let mut total = 0i64;
            let mut i = 0;

            while i + 8 <= len {
                let block_end = (i + BLOCK).min(len);
                let mut sum0 = vdupq_n_s32(0);
                let mut sum1 = vdupq_n_s32(0);
                let mut sum2 = vdupq_n_s32(0);
                let mut sum3 = vdupq_n_s32(0);

                while i + 16 <= block_end {
                    let a0 = vld1q_s16(acc.as_ptr().add(i));
                    let w0 = vld1q_s16(weights.as_ptr().add(i));
                    let c0 = vminq_s16(vmaxq_s16(a0, zero), qa);
                    let vw0 = vmulq_s16(c0, w0);
                    sum0 = vmlal_s16(sum0, vget_low_s16(vw0), vget_low_s16(c0));
                    sum1 = vmlal_s16(sum1, vget_high_s16(vw0), vget_high_s16(c0));

                    let a1 = vld1q_s16(acc.as_ptr().add(i + 8));
                    let w1 = vld1q_s16(weights.as_ptr().add(i + 8));
                    let c1 = vminq_s16(vmaxq_s16(a1, zero), qa);
                    let vw1 = vmulq_s16(c1, w1);
                    sum2 = vmlal_s16(sum2, vget_low_s16(vw1), vget_low_s16(c1));
                    sum3 = vmlal_s16(sum3, vget_high_s16(vw1), vget_high_s16(c1));

                    i += 16;
                }
                while i + 8 <= block_end {
                    let a = vld1q_s16(acc.as_ptr().add(i));
                    let w = vld1q_s16(weights.as_ptr().add(i));
                    let c = vminq_s16(vmaxq_s16(a, zero), qa);
                    let vw = vmulq_s16(c, w);
                    sum0 = vmlal_s16(sum0, vget_low_s16(vw), vget_low_s16(c));
                    sum1 = vmlal_s16(sum1, vget_high_s16(vw), vget_high_s16(c));

                    i += 8;
                }

                let s01 = vaddq_s64(vpaddlq_s32(sum0), vpaddlq_s32(sum1));
                let s23 = vaddq_s64(vpaddlq_s32(sum2), vpaddlq_s32(sum3));
                total += vaddvq_s64(vaddq_s64(s01, s23));
            }

            while i < len {
                let c = i64::from((*acc.get_unchecked(i)).clamp(0, QA));
                total += c * c * i64::from(*weights.get_unchecked(i));
                i += 1;
            }
            total
        }
    }

    /// Fused dual-perspective `vmulq_s16` + `vmlal_s16` `SCReLU` dot product using
    /// 4 independent `int32x4_t` accumulators (2 per perspective) widened to `i64`
    /// via `vpaddlq_s32` before horizontal reduction.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn screlu_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        // 8 i32 lanes per perspective (us_lo + us_hi): 2048 / 8 = 256 neurons/lane -> <= 2.131e9 < i32::MAX.
        const BLOCK: usize = 2048;

        // SAFETY: caller ensures all four slice lengths == len and NEON is mandatory on AArch64.
        unsafe {
            let len = us_acc.len();
            let zero = vdupq_n_s16(0);
            let qa = vdupq_n_s16(QA);
            let mut total = 0i64;
            let mut i = 0;

            while i + 8 <= len {
                let block_end = (i + BLOCK).min(len);
                let mut us_lo = vdupq_n_s32(0);
                let mut us_hi = vdupq_n_s32(0);
                let mut them_lo = vdupq_n_s32(0);
                let mut them_hi = vdupq_n_s32(0);

                while i + 8 <= block_end {
                    let ua = vld1q_s16(us_acc.as_ptr().add(i));
                    let uw = vld1q_s16(us_weights.as_ptr().add(i));
                    let uc = vminq_s16(vmaxq_s16(ua, zero), qa);
                    let uvw = vmulq_s16(uc, uw);
                    us_lo = vmlal_s16(us_lo, vget_low_s16(uvw), vget_low_s16(uc));
                    us_hi = vmlal_s16(us_hi, vget_high_s16(uvw), vget_high_s16(uc));

                    let ta = vld1q_s16(them_acc.as_ptr().add(i));
                    let tw = vld1q_s16(them_weights.as_ptr().add(i));
                    let tc = vminq_s16(vmaxq_s16(ta, zero), qa);
                    let tvw = vmulq_s16(tc, tw);
                    them_lo = vmlal_s16(them_lo, vget_low_s16(tvw), vget_low_s16(tc));
                    them_hi = vmlal_s16(them_hi, vget_high_s16(tvw), vget_high_s16(tc));

                    i += 8;
                }

                let us_sum = vaddq_s64(vpaddlq_s32(us_lo), vpaddlq_s32(us_hi));
                let them_sum = vaddq_s64(vpaddlq_s32(them_lo), vpaddlq_s32(them_hi));
                total += vaddvq_s64(vaddq_s64(us_sum, them_sum));
            }

            while i < len {
                let uc = i64::from((*us_acc.get_unchecked(i)).clamp(0, QA));
                let tc = i64::from((*them_acc.get_unchecked(i)).clamp(0, QA));
                total += uc * uc * i64::from(*us_weights.get_unchecked(i))
                    + tc * tc * i64::from(*them_weights.get_unchecked(i));
                i += 1;
            }
            total
        }
    }

    /// Overflow-free split-half `CReLU` `PairwiseMul` dot product accumulating into `i64` via `vmlal_s32`.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn pairwise_dot(acc: &[i16], weights: &[i16]) -> i64 {
        // SAFETY: caller ensures acc.len() == 2 * weights.len() and NEON is mandatory on AArch64.
        unsafe {
            let half = weights.len();
            let lo_ptr = acc.as_ptr();
            let hi_ptr = acc.as_ptr().add(half);
            let w_ptr = weights.as_ptr();
            let mut sum0 = vdupq_n_s64(0);
            let mut sum1 = vdupq_n_s64(0);
            let zero = vdupq_n_s16(0);
            let qa = vdupq_n_s16(QA);

            let mut i = 0;
            while i + 8 <= half {
                let a = vld1q_s16(lo_ptr.add(i));
                let b = vld1q_s16(hi_ptr.add(i));
                let w = vld1q_s16(w_ptr.add(i));
                let ca = vminq_s16(vmaxq_s16(a, zero), qa);
                let cb = vminq_s16(vmaxq_s16(b, zero), qa);

                let ca_lo = vmovl_s16(vget_low_s16(ca));
                let cb_lo = vmovl_s16(vget_low_s16(cb));
                let w_lo = vmovl_s16(vget_low_s16(w));
                let prod_lo = vmulq_s32(ca_lo, cb_lo);
                sum0 = vmlal_s32(sum0, vget_low_s32(prod_lo), vget_low_s32(w_lo));
                sum1 = vmlal_s32(sum1, vget_high_s32(prod_lo), vget_high_s32(w_lo));

                let ca_hi = vmovl_s16(vget_high_s16(ca));
                let cb_hi = vmovl_s16(vget_high_s16(cb));
                let w_hi = vmovl_s16(vget_high_s16(w));
                let prod_hi = vmulq_s32(ca_hi, cb_hi);
                sum0 = vmlal_s32(sum0, vget_low_s32(prod_hi), vget_low_s32(w_hi));
                sum1 = vmlal_s32(sum1, vget_high_s32(prod_hi), vget_high_s32(w_hi));

                i += 8;
            }

            let mut result = vaddvq_s64(vaddq_s64(sum0, sum1));

            while i < half {
                let ca = i64::from((*acc.get_unchecked(i)).clamp(0, QA));
                let cb = i64::from((*acc.get_unchecked(half + i)).clamp(0, QA));
                result += ca * cb * i64::from(*weights.get_unchecked(i));
                i += 1;
            }
            result
        }
    }

    /// Fast `vmulq_s16` + `vmlal_s16` split-half `CReLU` `PairwiseMul` dot product
    /// for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn pairwise_dot_fast(acc: &[i16], weights: &[i16]) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 2048;

        // SAFETY: caller ensures acc.len() == 2 * weights.len() and NEON is mandatory on AArch64.
        unsafe {
            let half = weights.len();
            let lo_ptr = acc.as_ptr();
            let hi_ptr = acc.as_ptr().add(half);
            let w_ptr = weights.as_ptr();
            let zero = vdupq_n_s16(0);
            let qa = vdupq_n_s16(QA);
            let mut total = 0i64;
            let mut i = 0;

            while i + 8 <= half {
                let block_end = (i + BLOCK).min(half);
                let mut sum0 = vdupq_n_s32(0);
                let mut sum1 = vdupq_n_s32(0);
                let mut sum2 = vdupq_n_s32(0);
                let mut sum3 = vdupq_n_s32(0);

                while i + 16 <= block_end {
                    let a0 = vld1q_s16(lo_ptr.add(i));
                    let b0 = vld1q_s16(hi_ptr.add(i));
                    let w0 = vld1q_s16(w_ptr.add(i));
                    let ca0 = vminq_s16(vmaxq_s16(a0, zero), qa);
                    let cb0 = vminq_s16(vmaxq_s16(b0, zero), qa);
                    let vw0 = vmulq_s16(ca0, w0);
                    sum0 = vmlal_s16(sum0, vget_low_s16(vw0), vget_low_s16(cb0));
                    sum1 = vmlal_s16(sum1, vget_high_s16(vw0), vget_high_s16(cb0));

                    let a1 = vld1q_s16(lo_ptr.add(i + 8));
                    let b1 = vld1q_s16(hi_ptr.add(i + 8));
                    let w1 = vld1q_s16(w_ptr.add(i + 8));
                    let ca1 = vminq_s16(vmaxq_s16(a1, zero), qa);
                    let cb1 = vminq_s16(vmaxq_s16(b1, zero), qa);
                    let vw1 = vmulq_s16(ca1, w1);
                    sum2 = vmlal_s16(sum2, vget_low_s16(vw1), vget_low_s16(cb1));
                    sum3 = vmlal_s16(sum3, vget_high_s16(vw1), vget_high_s16(cb1));

                    i += 16;
                }
                while i + 8 <= block_end {
                    let a = vld1q_s16(lo_ptr.add(i));
                    let b = vld1q_s16(hi_ptr.add(i));
                    let w = vld1q_s16(w_ptr.add(i));
                    let ca = vminq_s16(vmaxq_s16(a, zero), qa);
                    let cb = vminq_s16(vmaxq_s16(b, zero), qa);
                    let vw = vmulq_s16(ca, w);
                    sum0 = vmlal_s16(sum0, vget_low_s16(vw), vget_low_s16(cb));
                    sum1 = vmlal_s16(sum1, vget_high_s16(vw), vget_high_s16(cb));

                    i += 8;
                }

                let s01 = vaddq_s64(vpaddlq_s32(sum0), vpaddlq_s32(sum1));
                let s23 = vaddq_s64(vpaddlq_s32(sum2), vpaddlq_s32(sum3));
                total += vaddvq_s64(vaddq_s64(s01, s23));
            }

            while i < half {
                let ca = i64::from((*acc.get_unchecked(i)).clamp(0, QA));
                let cb = i64::from((*acc.get_unchecked(half + i)).clamp(0, QA));
                total += ca * cb * i64::from(*weights.get_unchecked(i));
                i += 1;
            }
            total
        }
    }

    /// Fused dual-perspective `vmulq_s16` + `vmlal_s16` split-half `CReLU` `PairwiseMul`
    /// dot product for `|w| <= MAX_FAST_WEIGHT`.
    #[allow(dead_code)]
    #[inline]
    pub unsafe fn pairwise_dot_pair_fast(
        us_acc: &[i16],
        them_acc: &[i16],
        us_weights: &[i16],
        them_weights: &[i16],
    ) -> i64 {
        const {
            assert!(QA >= 0 && (QA as i32) * (MAX_FAST_WEIGHT as i32) <= i16::MAX as i32);
        };
        const BLOCK: usize = 2048;

        // SAFETY: caller ensures valid lengths and NEON is mandatory on AArch64.
        unsafe {
            let half = us_weights.len();
            let us_lo_ptr = us_acc.as_ptr();
            let us_hi_ptr = us_acc.as_ptr().add(half);
            let them_lo_ptr = them_acc.as_ptr();
            let them_hi_ptr = them_acc.as_ptr().add(half);
            let uw_ptr = us_weights.as_ptr();
            let tw_ptr = them_weights.as_ptr();
            let zero = vdupq_n_s16(0);
            let qa = vdupq_n_s16(QA);
            let mut total = 0i64;
            let mut i = 0;

            while i + 8 <= half {
                let block_end = (i + BLOCK).min(half);
                let mut us_lo = vdupq_n_s32(0);
                let mut us_hi = vdupq_n_s32(0);
                let mut them_lo = vdupq_n_s32(0);
                let mut them_hi = vdupq_n_s32(0);

                while i + 8 <= block_end {
                    let ua = vld1q_s16(us_lo_ptr.add(i));
                    let ub = vld1q_s16(us_hi_ptr.add(i));
                    let uw = vld1q_s16(uw_ptr.add(i));
                    let uca = vminq_s16(vmaxq_s16(ua, zero), qa);
                    let ucb = vminq_s16(vmaxq_s16(ub, zero), qa);
                    let uvw = vmulq_s16(uca, uw);
                    us_lo = vmlal_s16(us_lo, vget_low_s16(uvw), vget_low_s16(ucb));
                    us_hi = vmlal_s16(us_hi, vget_high_s16(uvw), vget_high_s16(ucb));

                    let ta = vld1q_s16(them_lo_ptr.add(i));
                    let tb = vld1q_s16(them_hi_ptr.add(i));
                    let tw = vld1q_s16(tw_ptr.add(i));
                    let tca = vminq_s16(vmaxq_s16(ta, zero), qa);
                    let tcb = vminq_s16(vmaxq_s16(tb, zero), qa);
                    let tvw = vmulq_s16(tca, tw);
                    them_lo = vmlal_s16(them_lo, vget_low_s16(tvw), vget_low_s16(tcb));
                    them_hi = vmlal_s16(them_hi, vget_high_s16(tvw), vget_high_s16(tcb));

                    i += 8;
                }

                let us_sum = vaddq_s64(vpaddlq_s32(us_lo), vpaddlq_s32(us_hi));
                let them_sum = vaddq_s64(vpaddlq_s32(them_lo), vpaddlq_s32(them_hi));
                total += vaddvq_s64(vaddq_s64(us_sum, them_sum));
            }

            while i < half {
                let uca = i64::from((*us_acc.get_unchecked(i)).clamp(0, QA));
                let ucb = i64::from((*us_acc.get_unchecked(half + i)).clamp(0, QA));
                let tca = i64::from((*them_acc.get_unchecked(i)).clamp(0, QA));
                let tcb = i64::from((*them_acc.get_unchecked(half + i)).clamp(0, QA));
                total += uca * ucb * i64::from(*us_weights.get_unchecked(i))
                    + tca * tcb * i64::from(*them_weights.get_unchecked(i));
                i += 1;
            }
            total
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_LENGTHS: &[usize] = &[
        0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257, 512, 768,
        1024,
    ];

    fn make_acc(len: usize, mul: i32, bias: i32) -> Vec<i16> {
        (0..len)
            .map(|i| {
                if i.is_multiple_of(19) {
                    i16::MIN
                } else if i.is_multiple_of(23) {
                    i16::MAX
                } else if i.is_multiple_of(29) {
                    QA
                } else if i.is_multiple_of(31) {
                    0
                } else {
                    ((i as i32 * mul) - bias) as i16
                }
            })
            .collect()
    }

    fn make_fast_weights(len: usize, seed: i32) -> Vec<i16> {
        // Covers the full [-128, 128] inclusive range (257 values).
        (0..len)
            .map(|i| (((i as i32 * 37 + seed).rem_euclid(257)) - 128) as i16)
            .collect()
    }

    fn make_extreme_weights(len: usize, seed: i32) -> Vec<i16> {
        (0..len)
            .map(|i| match (i + seed as usize) % 5 {
                0 => i16::MAX,
                1 => i16::MIN,
                2 => i16::MAX - 17,
                3 => i16::MIN + 17,
                _ => (i as i32 * 521 + seed) as i16,
            })
            .collect()
    }

    fn make_wrapping_vec(len: usize, mul: i32, bias: i32) -> Vec<i16> {
        (0..len)
            .map(|i| {
                if i.is_multiple_of(13) {
                    i16::MAX - (i as i16 % 7)
                } else if i.is_multiple_of(17) {
                    i16::MIN + (i as i16 % 7)
                } else {
                    ((i as i32 * mul) - bias) as i16
                }
            })
            .collect()
    }

    #[test]
    fn weights_fit_fast_checks_exact_bounds() {
        assert!(weights_fit_fast(&[]));
        assert!(weights_fit_fast(&[-128, -127, 0, 127, 128]));
        assert!(!weights_fit_fast(&[-129]));
        assert!(!weights_fit_fast(&[129]));
        assert!(!weights_fit_fast(&[0, 128, -129, 0]));
        assert!(!weights_fit_fast(&[i16::MIN]));
        assert!(!weights_fit_fast(&[i16::MAX]));
    }

    #[test]
    fn vec_add_and_sub_match_scalar_across_lengths_and_wrapping() {
        for &len in TEST_LENGTHS {
            let initial = make_wrapping_vec(len, 37, 500);
            let delta = make_wrapping_vec(len, 19, 200);

            let mut simd_buf = initial.clone();
            let mut scalar_buf = initial.clone();

            vec_add_i16(&mut simd_buf, &delta);
            scalar::vec_add(&mut scalar_buf, &delta);
            assert_eq!(simd_buf, scalar_buf, "vec_add mismatch for len={len}");

            vec_sub_i16(&mut simd_buf, &delta);
            scalar::vec_sub(&mut scalar_buf, &delta);
            assert_eq!(simd_buf, scalar_buf, "vec_sub mismatch for len={len}");
            assert_eq!(simd_buf, initial, "roundtrip mismatch for len={len}");

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    let mut buf = initial.clone();
                    unsafe { sse41::vec_add(&mut buf, &delta) };
                    let mut exp = initial.clone();
                    scalar::vec_add(&mut exp, &delta);
                    assert_eq!(buf, exp, "sse41::vec_add mismatch len={len}");
                    unsafe { sse41::vec_sub(&mut buf, &delta) };
                    assert_eq!(buf, initial, "sse41::vec_sub mismatch len={len}");
                }
                if is_x86_feature_detected!("avx2") {
                    let mut buf = initial.clone();
                    unsafe { avx2::vec_add(&mut buf, &delta) };
                    let mut exp = initial.clone();
                    scalar::vec_add(&mut exp, &delta);
                    assert_eq!(buf, exp, "avx2::vec_add mismatch len={len}");
                    unsafe { avx2::vec_sub(&mut buf, &delta) };
                    assert_eq!(buf, initial, "avx2::vec_sub mismatch len={len}");
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    let mut buf = initial.clone();
                    unsafe { avx512::vec_add(&mut buf, &delta) };
                    let mut exp = initial.clone();
                    scalar::vec_add(&mut exp, &delta);
                    assert_eq!(buf, exp, "avx512::vec_add mismatch len={len}");
                    unsafe { avx512::vec_sub(&mut buf, &delta) };
                    assert_eq!(buf, initial, "avx512::vec_sub mismatch len={len}");
                }
            }
        }
    }

    #[test]
    fn screlu_dot_and_fast_match_scalar_across_lengths_and_backends() {
        for &len in TEST_LENGTHS {
            let acc = make_acc(len, 17, 400);
            let fast_w = make_fast_weights(len, 11);
            let ext_w = make_extreme_weights(len, 7);

            let exp_fast = scalar::screlu_dot(&acc, &fast_w);
            let exp_ext = scalar::screlu_dot(&acc, &ext_w);

            assert_eq!(
                screlu_dot(&acc, &fast_w),
                exp_fast,
                "screlu_dot(fast_w) len={len}"
            );
            assert_eq!(
                screlu_dot_fast(&acc, &fast_w),
                exp_fast,
                "screlu_dot_fast len={len}"
            );
            assert_eq!(
                screlu_dot(&acc, &ext_w),
                exp_ext,
                "screlu_dot(ext_w) len={len}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe { sse41::screlu_dot(&acc, &ext_w) },
                        exp_ext,
                        "sse41::screlu_dot(ext_w) len={len}",
                    );
                    assert_eq!(
                        unsafe { sse41::screlu_dot_fast(&acc, &fast_w) },
                        exp_fast,
                        "sse41::screlu_dot_fast len={len}",
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { avx2::screlu_dot(&acc, &ext_w) },
                        exp_ext,
                        "avx2::screlu_dot(ext_w) len={len}",
                    );
                    assert_eq!(
                        unsafe { avx2::screlu_dot_fast(&acc, &fast_w) },
                        exp_fast,
                        "avx2::screlu_dot_fast len={len}",
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(
                        unsafe { avx512::screlu_dot(&acc, &ext_w) },
                        exp_ext,
                        "avx512::screlu_dot(ext_w) len={len}",
                    );
                    assert_eq!(
                        unsafe { avx512::screlu_dot_fast(&acc, &fast_w) },
                        exp_fast,
                        "avx512::screlu_dot_fast len={len}",
                    );
                }
            }
        }
    }

    #[test]
    fn screlu_dot_pair_and_pair_fast_match_scalar_across_lengths_and_backends() {
        for &len in TEST_LENGTHS {
            let us_acc = make_acc(len, 13, 300);
            let them_acc = make_acc(len, 29, 700);
            let us_fast_w = make_fast_weights(len, 3);
            let them_fast_w = make_fast_weights(len, 97);
            let us_ext_w = make_extreme_weights(len, 1);
            let them_ext_w = make_extreme_weights(len, 4);

            let exp_fast =
                scalar::screlu_dot_pair_fast(&us_acc, &them_acc, &us_fast_w, &them_fast_w);
            let exp_ext =
                scalar::screlu_dot(&us_acc, &us_ext_w) + scalar::screlu_dot(&them_acc, &them_ext_w);

            assert_eq!(
                screlu_dot_pair(&us_acc, &them_acc, &us_fast_w, &them_fast_w),
                exp_fast,
                "screlu_dot_pair(fast_w) len={len}",
            );
            assert_eq!(
                screlu_dot_pair(&us_acc, &them_acc, &us_ext_w, &them_ext_w),
                exp_ext,
                "screlu_dot_pair(ext_w) len={len}",
            );
            assert_eq!(
                screlu_dot_pair_fast(&us_acc, &them_acc, &us_fast_w, &them_fast_w),
                exp_fast,
                "screlu_dot_pair_fast len={len}",
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe {
                            sse41::screlu_dot_pair_fast(
                                &us_acc,
                                &them_acc,
                                &us_fast_w,
                                &them_fast_w,
                            )
                        },
                        exp_fast,
                        "sse41::screlu_dot_pair_fast len={len}",
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe {
                            avx2::screlu_dot_pair_fast(&us_acc, &them_acc, &us_fast_w, &them_fast_w)
                        },
                        exp_fast,
                        "avx2::screlu_dot_pair_fast len={len}",
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(
                        unsafe {
                            avx512::screlu_dot_pair_fast(
                                &us_acc,
                                &them_acc,
                                &us_fast_w,
                                &them_fast_w,
                            )
                        },
                        exp_fast,
                        "avx512::screlu_dot_pair_fast len={len}",
                    );
                }
            }
        }
    }

    #[test]
    fn screlu_dot_fast_is_overflow_free_at_2048_and_beyond() {
        for len in [256, 512, 768, 2048, 2501] {
            let acc = vec![QA; len];
            let pos_w = vec![MAX_FAST_WEIGHT; len];
            let neg_w = vec![-MAX_FAST_WEIGHT; len];

            let exp_pos = len as i64 * i64::from(QA) * i64::from(QA) * i64::from(MAX_FAST_WEIGHT);
            let exp_neg = -exp_pos;

            assert_eq!(screlu_dot_fast(&acc, &pos_w), exp_pos, "pos len={len}");
            assert_eq!(screlu_dot_fast(&acc, &neg_w), exp_neg, "neg len={len}");
            assert_eq!(
                screlu_dot_pair_fast(&acc, &acc, &pos_w, &pos_w),
                2 * exp_pos,
                "pair pos len={len}",
            );
            assert_eq!(
                screlu_dot_pair_fast(&acc, &acc, &neg_w, &neg_w),
                2 * exp_neg,
                "pair neg len={len}",
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(unsafe { sse41::screlu_dot_fast(&acc, &pos_w) }, exp_pos);
                    assert_eq!(unsafe { sse41::screlu_dot_fast(&acc, &neg_w) }, exp_neg);
                    assert_eq!(
                        unsafe { sse41::screlu_dot_pair_fast(&acc, &acc, &pos_w, &pos_w) },
                        2 * exp_pos,
                    );
                    assert_eq!(
                        unsafe { sse41::screlu_dot_pair_fast(&acc, &acc, &neg_w, &neg_w) },
                        2 * exp_neg,
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { avx2::screlu_dot_fast(&acc, &pos_w) }, exp_pos);
                    assert_eq!(unsafe { avx2::screlu_dot_fast(&acc, &neg_w) }, exp_neg);
                    assert_eq!(
                        unsafe { avx2::screlu_dot_pair_fast(&acc, &acc, &pos_w, &pos_w) },
                        2 * exp_pos,
                    );
                    assert_eq!(
                        unsafe { avx2::screlu_dot_pair_fast(&acc, &acc, &neg_w, &neg_w) },
                        2 * exp_neg,
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(unsafe { avx512::screlu_dot_fast(&acc, &pos_w) }, exp_pos);
                    assert_eq!(unsafe { avx512::screlu_dot_fast(&acc, &neg_w) }, exp_neg);
                    assert_eq!(
                        unsafe { avx512::screlu_dot_pair_fast(&acc, &acc, &pos_w, &pos_w) },
                        2 * exp_pos,
                    );
                    assert_eq!(
                        unsafe { avx512::screlu_dot_pair_fast(&acc, &acc, &neg_w, &neg_w) },
                        2 * exp_neg,
                    );
                }
            }
        }
    }

    #[test]
    fn screlu_dot_handles_extreme_weights_without_i32_overflow() {
        for len in [256, 512, 768] {
            let acc = vec![QA; len];
            let max_weights = vec![i16::MAX; len];
            let min_weights = vec![i16::MIN; len];

            let expected_max = len as i64 * i64::from(QA) * i64::from(QA) * i64::from(i16::MAX);
            let expected_min = len as i64 * i64::from(QA) * i64::from(QA) * i64::from(i16::MIN);

            assert_eq!(screlu_dot(&acc, &max_weights), expected_max);
            assert_eq!(screlu_dot(&acc, &min_weights), expected_min);
            assert_eq!(
                screlu_dot_pair(&acc, &acc, &max_weights, &max_weights),
                2 * expected_max,
            );
            assert_eq!(
                screlu_dot_pair(&acc, &acc, &min_weights, &min_weights),
                2 * expected_min,
            );
            assert_eq!(
                screlu_dot(&acc, &max_weights),
                scalar::screlu_dot(&acc, &max_weights),
            );
            assert_eq!(
                screlu_dot(&acc, &min_weights),
                scalar::screlu_dot(&acc, &min_weights),
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe { sse41::screlu_dot(&acc, &max_weights) },
                        expected_max
                    );
                    assert_eq!(
                        unsafe { sse41::screlu_dot(&acc, &min_weights) },
                        expected_min
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { avx2::screlu_dot(&acc, &max_weights) },
                        expected_max
                    );
                    assert_eq!(
                        unsafe { avx2::screlu_dot(&acc, &min_weights) },
                        expected_min
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(
                        unsafe { avx512::screlu_dot(&acc, &max_weights) },
                        expected_max
                    );
                    assert_eq!(
                        unsafe { avx512::screlu_dot(&acc, &min_weights) },
                        expected_min
                    );
                }
            }
        }
    }

    fn assert_accumulate_features_for<const H: usize>() {
        let biases: [i16; H] = std::array::from_fn(|i| (i as i16).wrapping_mul(13) - 200);
        let ft_weights: Vec<[i16; H]> = (0..40)
            .map(|f| std::array::from_fn(|h| ((f * 31 + h * 7) as i32 % 401 - 200) as i16))
            .collect();

        for features in [
            &[][..],
            &[0][..],
            &[3, 17, 39][..],
            &(0..32).collect::<Vec<_>>()[..],
        ] {
            let mut simd_dst = [0i16; H];
            let mut scalar_dst = [0i16; H];

            accumulate_features(&mut simd_dst, &biases, &ft_weights, features);
            scalar::accumulate_features(&mut scalar_dst, &biases, &ft_weights, features);
            assert_eq!(simd_dst, scalar_dst, "H={H}");

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    let mut dst = [0i16; H];
                    unsafe { sse41::accumulate_features(&mut dst, &biases, &ft_weights, features) };
                    assert_eq!(dst, scalar_dst, "sse41::accumulate_features mismatch H={H}");
                }
                if is_x86_feature_detected!("avx2") {
                    let mut dst = [0i16; H];
                    unsafe { avx2::accumulate_features(&mut dst, &biases, &ft_weights, features) };
                    assert_eq!(dst, scalar_dst, "avx2::accumulate_features mismatch H={H}");
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    let mut dst = [0i16; H];
                    unsafe {
                        avx512::accumulate_features(&mut dst, &biases, &ft_weights, features)
                    };
                    assert_eq!(
                        dst, scalar_dst,
                        "avx512::accumulate_features mismatch H={H}"
                    );
                }
            }
        }
    }

    #[test]
    fn accumulate_features_matches_scalar_across_backends() {
        assert_accumulate_features_for::<512>();
        assert_accumulate_features_for::<1024>();
    }

    #[test]
    fn pairwise_dot_and_fast_match_scalar_across_lengths_and_backends() {
        for &half in TEST_LENGTHS {
            let mut acc = make_acc(half, 17, 400);
            acc.extend(make_acc(half, 31, 610)); // asymmetric second half
            let fast_w = make_fast_weights(half, 13);
            let ext_w = make_extreme_weights(half, 5);

            let exp_fast = scalar::pairwise_dot(&acc, &fast_w);
            let exp_ext = scalar::pairwise_dot(&acc, &ext_w);

            assert_eq!(
                pairwise_dot(&acc, &fast_w),
                exp_fast,
                "pairwise_dot(fast_w) half={half}"
            );
            assert_eq!(
                pairwise_dot_fast(&acc, &fast_w),
                exp_fast,
                "pairwise_dot_fast half={half}"
            );
            assert_eq!(
                pairwise_dot(&acc, &ext_w),
                exp_ext,
                "pairwise_dot(ext_w) half={half}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe { sse41::pairwise_dot(&acc, &ext_w) },
                        exp_ext,
                        "sse41::pairwise_dot(ext_w) half={half}",
                    );
                    assert_eq!(
                        unsafe { sse41::pairwise_dot_fast(&acc, &fast_w) },
                        exp_fast,
                        "sse41::pairwise_dot_fast half={half}",
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { avx2::pairwise_dot(&acc, &ext_w) },
                        exp_ext,
                        "avx2::pairwise_dot(ext_w) half={half}",
                    );
                    assert_eq!(
                        unsafe { avx2::pairwise_dot_fast(&acc, &fast_w) },
                        exp_fast,
                        "avx2::pairwise_dot_fast half={half}",
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(
                        unsafe { avx512::pairwise_dot(&acc, &ext_w) },
                        exp_ext,
                        "avx512::pairwise_dot(ext_w) half={half}",
                    );
                    assert_eq!(
                        unsafe { avx512::pairwise_dot_fast(&acc, &fast_w) },
                        exp_fast,
                        "avx512::pairwise_dot_fast half={half}",
                    );
                }
            }
        }
    }

    #[test]
    fn pairwise_dot_pair_and_pair_fast_match_scalar_across_lengths_and_backends() {
        for &half in TEST_LENGTHS {
            let mut us_acc = make_acc(half, 13, 300);
            us_acc.extend(make_acc(half, 23, 550));
            let mut them_acc = make_acc(half, 29, 700);
            them_acc.extend(make_acc(half, 11, 210));
            let us_fast_w = make_fast_weights(half, 3);
            let them_fast_w = make_fast_weights(half, 97);
            let us_ext_w = make_extreme_weights(half, 1);
            let them_ext_w = make_extreme_weights(half, 4);

            let exp_fast =
                scalar::pairwise_dot_pair_fast(&us_acc, &them_acc, &us_fast_w, &them_fast_w);
            let exp_ext = scalar::pairwise_dot(&us_acc, &us_ext_w)
                + scalar::pairwise_dot(&them_acc, &them_ext_w);

            assert_eq!(
                pairwise_dot_pair(&us_acc, &them_acc, &us_fast_w, &them_fast_w),
                exp_fast,
                "pairwise_dot_pair(fast_w) half={half}",
            );
            assert_eq!(
                pairwise_dot_pair(&us_acc, &them_acc, &us_ext_w, &them_ext_w),
                exp_ext,
                "pairwise_dot_pair(ext_w) half={half}",
            );
            assert_eq!(
                pairwise_dot_pair_fast(&us_acc, &them_acc, &us_fast_w, &them_fast_w),
                exp_fast,
                "pairwise_dot_pair_fast half={half}",
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe {
                            sse41::pairwise_dot_pair_fast(
                                &us_acc,
                                &them_acc,
                                &us_fast_w,
                                &them_fast_w,
                            )
                        },
                        exp_fast,
                        "sse41::pairwise_dot_pair_fast half={half}",
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe {
                            avx2::pairwise_dot_pair_fast(
                                &us_acc,
                                &them_acc,
                                &us_fast_w,
                                &them_fast_w,
                            )
                        },
                        exp_fast,
                        "avx2::pairwise_dot_pair_fast half={half}",
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(
                        unsafe {
                            avx512::pairwise_dot_pair_fast(
                                &us_acc,
                                &them_acc,
                                &us_fast_w,
                                &them_fast_w,
                            )
                        },
                        exp_fast,
                        "avx512::pairwise_dot_pair_fast half={half}",
                    );
                }
            }
        }
    }

    #[test]
    fn pairwise_dot_fast_is_overflow_free_at_2048_and_beyond() {
        for half in [256, 512, 768, 2048, 2501] {
            let acc = vec![QA; half * 2];
            let pos_w = vec![MAX_FAST_WEIGHT; half];
            let neg_w = vec![-MAX_FAST_WEIGHT; half];

            let exp_pos = half as i64 * i64::from(QA) * i64::from(QA) * i64::from(MAX_FAST_WEIGHT);
            let exp_neg = -exp_pos;

            assert_eq!(pairwise_dot_fast(&acc, &pos_w), exp_pos, "pos half={half}");
            assert_eq!(pairwise_dot_fast(&acc, &neg_w), exp_neg, "neg half={half}");
            assert_eq!(
                pairwise_dot_pair_fast(&acc, &acc, &pos_w, &pos_w),
                2 * exp_pos,
                "pair pos half={half}",
            );
            assert_eq!(
                pairwise_dot_pair_fast(&acc, &acc, &neg_w, &neg_w),
                2 * exp_neg,
                "pair neg half={half}",
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(unsafe { sse41::pairwise_dot_fast(&acc, &pos_w) }, exp_pos);
                    assert_eq!(unsafe { sse41::pairwise_dot_fast(&acc, &neg_w) }, exp_neg);
                    assert_eq!(
                        unsafe { sse41::pairwise_dot_pair_fast(&acc, &acc, &pos_w, &pos_w) },
                        2 * exp_pos,
                    );
                    assert_eq!(
                        unsafe { sse41::pairwise_dot_pair_fast(&acc, &acc, &neg_w, &neg_w) },
                        2 * exp_neg,
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(unsafe { avx2::pairwise_dot_fast(&acc, &pos_w) }, exp_pos);
                    assert_eq!(unsafe { avx2::pairwise_dot_fast(&acc, &neg_w) }, exp_neg);
                    assert_eq!(
                        unsafe { avx2::pairwise_dot_pair_fast(&acc, &acc, &pos_w, &pos_w) },
                        2 * exp_pos,
                    );
                    assert_eq!(
                        unsafe { avx2::pairwise_dot_pair_fast(&acc, &acc, &neg_w, &neg_w) },
                        2 * exp_neg,
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(unsafe { avx512::pairwise_dot_fast(&acc, &pos_w) }, exp_pos);
                    assert_eq!(unsafe { avx512::pairwise_dot_fast(&acc, &neg_w) }, exp_neg);
                    assert_eq!(
                        unsafe { avx512::pairwise_dot_pair_fast(&acc, &acc, &pos_w, &pos_w) },
                        2 * exp_pos,
                    );
                    assert_eq!(
                        unsafe { avx512::pairwise_dot_pair_fast(&acc, &acc, &neg_w, &neg_w) },
                        2 * exp_neg,
                    );
                }
            }
        }
    }

    #[test]
    fn pairwise_dot_handles_extreme_weights_without_i32_overflow() {
        for half in [256, 512, 768] {
            let acc = vec![QA; half * 2];
            let max_weights = vec![i16::MAX; half];
            let min_weights = vec![i16::MIN; half];

            let expected_max = half as i64 * i64::from(QA) * i64::from(QA) * i64::from(i16::MAX);
            let expected_min = half as i64 * i64::from(QA) * i64::from(QA) * i64::from(i16::MIN);

            assert_eq!(pairwise_dot(&acc, &max_weights), expected_max);
            assert_eq!(pairwise_dot(&acc, &min_weights), expected_min);
            assert_eq!(
                pairwise_dot_pair(&acc, &acc, &max_weights, &max_weights),
                2 * expected_max,
            );
            assert_eq!(
                pairwise_dot_pair(&acc, &acc, &min_weights, &min_weights),
                2 * expected_min,
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    assert_eq!(
                        unsafe { sse41::pairwise_dot(&acc, &max_weights) },
                        expected_max
                    );
                    assert_eq!(
                        unsafe { sse41::pairwise_dot(&acc, &min_weights) },
                        expected_min
                    );
                }
                if is_x86_feature_detected!("avx2") {
                    assert_eq!(
                        unsafe { avx2::pairwise_dot(&acc, &max_weights) },
                        expected_max
                    );
                    assert_eq!(
                        unsafe { avx2::pairwise_dot(&acc, &min_weights) },
                        expected_min
                    );
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    assert_eq!(
                        unsafe { avx512::pairwise_dot(&acc, &max_weights) },
                        expected_max
                    );
                    assert_eq!(
                        unsafe { avx512::pairwise_dot(&acc, &min_weights) },
                        expected_min
                    );
                }
            }
        }
    }

    #[test]
    fn add_sub_many_matches_scalar_across_lengths_and_backends() {
        for &len in TEST_LENGTHS {
            let initial = make_wrapping_vec(len, 41, 600);
            let pool: Vec<Vec<i16>> = (0..12)
                .map(|k| make_wrapping_vec(len, 17 + k * 6, 150 + k * 43))
                .collect();

            let configs: &[(&[usize], &[usize])] = &[
                (&[], &[]),
                (&[0], &[]),
                (&[], &[1]),
                (&[0, 2, 5], &[1, 3]),
                (&[0, 1, 2, 3, 4, 5], &[6, 7, 8, 9, 10, 11]),
            ];

            for &(add_idx, rem_idx) in configs {
                let added: Vec<&[i16]> = add_idx.iter().map(|&k| pool[k].as_slice()).collect();
                let removed: Vec<&[i16]> = rem_idx.iter().map(|&k| pool[k].as_slice()).collect();

                let mut expected = initial.clone();
                scalar::add_sub_many(&mut expected, &added, &removed);

                let mut got = initial.clone();
                add_sub_many(&mut got, &added, &removed);
                assert_eq!(got, expected, "add_sub_many mismatch len={len}");

                #[cfg(target_arch = "x86_64")]
                {
                    if is_x86_feature_detected!("sse4.1") {
                        let mut buf = initial.clone();
                        unsafe { sse41::add_sub_many(&mut buf, &added, &removed) };
                        assert_eq!(buf, expected, "sse41::add_sub_many len={len}");
                    }
                    if is_x86_feature_detected!("avx2") {
                        let mut buf = initial.clone();
                        unsafe { avx2::add_sub_many(&mut buf, &added, &removed) };
                        assert_eq!(buf, expected, "avx2::add_sub_many len={len}");
                    }
                    if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl")
                    {
                        let mut buf = initial.clone();
                        unsafe { avx512::add_sub_many(&mut buf, &added, &removed) };
                        assert_eq!(buf, expected, "avx512::add_sub_many len={len}");
                    }
                }
            }
        }
    }

    #[test]
    fn fused_copy_kernels_match_scalar_across_lengths_and_backends() {
        for &len in TEST_LENGTHS {
            let src = make_wrapping_vec(len, 37, 500);
            let sub1 = make_wrapping_vec(len, 19, 200);
            let sub2 = make_wrapping_vec(len, 53, 900);
            let add1 = make_wrapping_vec(len, 29, 300);
            let add2 = make_wrapping_vec(len, 61, 1100);

            let mut simd_dst = vec![0i16; len];
            let mut exp_sa = vec![0i16; len];
            let mut exp_ssa = vec![0i16; len];
            let mut exp_ssaa = vec![0i16; len];

            scalar::copy_sub_add(&mut exp_sa, &src, &sub1, &add1);
            scalar::copy_sub_sub_add(&mut exp_ssa, &src, &sub1, &sub2, &add1);
            scalar::copy_sub_sub_add_add(&mut exp_ssaa, &src, &sub1, &sub2, &add1, &add2);

            copy_sub_add_i16(&mut simd_dst, &src, &sub1, &add1);
            assert_eq!(simd_dst, exp_sa, "copy_sub_add mismatch len={len}");

            copy_sub_sub_add_i16(&mut simd_dst, &src, &sub1, &sub2, &add1);
            assert_eq!(simd_dst, exp_ssa, "copy_sub_sub_add mismatch len={len}");

            copy_sub_sub_add_add_i16(&mut simd_dst, &src, &sub1, &sub2, &add1, &add2);
            assert_eq!(
                simd_dst, exp_ssaa,
                "copy_sub_sub_add_add mismatch len={len}"
            );

            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("sse4.1") {
                    let mut buf = vec![0i16; len];
                    unsafe { sse41::copy_sub_add(&mut buf, &src, &sub1, &add1) };
                    assert_eq!(buf, exp_sa, "sse41::copy_sub_add len={len}");
                    unsafe { sse41::copy_sub_sub_add(&mut buf, &src, &sub1, &sub2, &add1) };
                    assert_eq!(buf, exp_ssa, "sse41::copy_sub_sub_add len={len}");
                    unsafe {
                        sse41::copy_sub_sub_add_add(&mut buf, &src, &sub1, &sub2, &add1, &add2)
                    };
                    assert_eq!(buf, exp_ssaa, "sse41::copy_sub_sub_add_add len={len}");
                }
                if is_x86_feature_detected!("avx2") {
                    let mut buf = vec![0i16; len];
                    unsafe { avx2::copy_sub_add(&mut buf, &src, &sub1, &add1) };
                    assert_eq!(buf, exp_sa, "avx2::copy_sub_add len={len}");
                    unsafe { avx2::copy_sub_sub_add(&mut buf, &src, &sub1, &sub2, &add1) };
                    assert_eq!(buf, exp_ssa, "avx2::copy_sub_sub_add len={len}");
                    unsafe {
                        avx2::copy_sub_sub_add_add(&mut buf, &src, &sub1, &sub2, &add1, &add2)
                    };
                    assert_eq!(buf, exp_ssaa, "avx2::copy_sub_sub_add_add len={len}");
                }
                if is_x86_feature_detected!("avx512bw") && is_x86_feature_detected!("avx512vl") {
                    let mut buf = vec![0i16; len];
                    unsafe { avx512::copy_sub_add(&mut buf, &src, &sub1, &add1) };
                    assert_eq!(buf, exp_sa, "avx512::copy_sub_add len={len}");
                    unsafe { avx512::copy_sub_sub_add(&mut buf, &src, &sub1, &sub2, &add1) };
                    assert_eq!(buf, exp_ssa, "avx512::copy_sub_sub_add len={len}");
                    unsafe {
                        avx512::copy_sub_sub_add_add(&mut buf, &src, &sub1, &sub2, &add1, &add2)
                    };
                    assert_eq!(buf, exp_ssaa, "avx512::copy_sub_sub_add_add len={len}");
                }
            }
        }
    }

    #[test]
    #[should_panic]
    fn vec_add_panics_on_mismatched_lengths() {
        let mut dst = [0i16; 16];
        let src = [0i16; 8];
        vec_add_i16(&mut dst, &src);
    }

    #[test]
    #[should_panic]
    fn vec_sub_panics_on_mismatched_lengths() {
        let mut dst = [0i16; 16];
        let src = [0i16; 8];
        vec_sub_i16(&mut dst, &src);
    }

    #[test]
    #[should_panic]
    fn screlu_dot_panics_on_mismatched_lengths() {
        let acc = [0i16; 16];
        let weights = [0i16; 8];
        let _ = screlu_dot(&acc, &weights);
    }

    #[test]
    #[should_panic]
    fn screlu_dot_fast_panics_on_mismatched_lengths() {
        let acc = [0i16; 16];
        let weights = [0i16; 8];
        let _ = screlu_dot_fast(&acc, &weights);
    }

    #[test]
    #[should_panic]
    fn screlu_dot_pair_panics_on_mismatched_lengths() {
        let ok = [0i16; 16];
        let bad = [0i16; 8];
        let _ = screlu_dot_pair(&ok, &ok, &bad, &ok);
    }

    #[test]
    #[should_panic]
    fn screlu_dot_pair_fast_panics_on_mismatched_lengths() {
        let ok = [0i16; 16];
        let bad = [0i16; 8];
        let _ = screlu_dot_pair_fast(&ok, &bad, &ok, &ok);
    }

    #[test]
    #[should_panic]
    fn add_sub_many_panics_on_mismatched_added_length() {
        let mut acc = [0i16; 16];
        let bad = [0i16; 8];
        add_sub_many(&mut acc, &[&bad], &[]);
    }

    #[test]
    #[should_panic]
    fn add_sub_many_panics_on_mismatched_removed_length() {
        let mut acc = [0i16; 16];
        let bad = [0i16; 8];
        add_sub_many(&mut acc, &[], &[&bad]);
    }

    #[test]
    #[should_panic]
    fn copy_sub_add_panics_on_mismatched_lengths() {
        let mut dst = [0i16; 16];
        let ok = [0i16; 16];
        let bad = [0i16; 8];
        copy_sub_add_i16(&mut dst, &ok, &bad, &ok);
    }

    #[test]
    #[should_panic]
    fn copy_sub_sub_add_panics_on_mismatched_lengths() {
        let mut dst = [0i16; 16];
        let ok = [0i16; 16];
        let bad = [0i16; 8];
        copy_sub_sub_add_i16(&mut dst, &ok, &ok, &bad, &ok);
    }

    #[test]
    #[should_panic]
    fn copy_sub_sub_add_add_panics_on_mismatched_lengths() {
        let mut dst = [0i16; 16];
        let ok = [0i16; 16];
        let bad = [0i16; 8];
        copy_sub_sub_add_add_i16(&mut dst, &ok, &ok, &ok, &ok, &bad);
    }

    #[test]
    #[should_panic]
    fn pairwise_dot_panics_on_mismatched_lengths() {
        let acc = [0i16; 16];
        let weights = [0i16; 16];
        let _ = pairwise_dot(&acc, &weights);
    }

    #[test]
    #[should_panic]
    fn pairwise_dot_fast_panics_on_mismatched_lengths() {
        let acc = [0i16; 16];
        let weights = [0i16; 4];
        let _ = pairwise_dot_fast(&acc, &weights);
    }

    #[test]
    #[should_panic]
    fn pairwise_dot_pair_panics_on_mismatched_lengths() {
        let ok_acc = [0i16; 16];
        let ok_w = [0i16; 8];
        let bad_w = [0i16; 4];
        let _ = pairwise_dot_pair(&ok_acc, &ok_acc, &bad_w, &ok_w);
    }

    #[test]
    #[should_panic]
    fn pairwise_dot_pair_fast_panics_on_mismatched_lengths() {
        let ok_acc = [0i16; 16];
        let bad_acc = [0i16; 8];
        let ok_w = [0i16; 8];
        let _ = pairwise_dot_pair_fast(&ok_acc, &bad_acc, &ok_w, &ok_w);
    }
}
