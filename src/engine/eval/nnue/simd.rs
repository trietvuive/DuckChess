//! SIMD-accelerated operations for quantized NNUE inference.
//!
//! Provides vectorized implementations for:
//! - Fused feature accumulation into a hidden-layer accumulator
//! - Elementwise `i16` vector add/sub and fused copy-update kernels (incremental accumulator updates)
//! - Overflow-free `SCReLU` dot product (`i64` accumulation)
//!
//! Automatically selects the best available instruction set:
//! - `x86_64`: AVX2 (runtime detected), scalar fallback
//! - `aarch64`: NEON (always available on `AArch64`)
//! - Other: scalar fallback

use super::{HIDDEN_SIZE, QA};

/// Compute `dst = biases + sum_{f in features} ft_weights[f]` (wrapping `i16`).
#[inline]
pub fn accumulate_features(
    dst: &mut [i16; HIDDEN_SIZE],
    biases: &[i16; HIDDEN_SIZE],
    ft_weights: &[[i16; HIDDEN_SIZE]],
    features: &[usize],
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 availability verified above.
            unsafe { avx2::accumulate_features(dst, biases, ft_weights, features) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64.
        unsafe { neon::accumulate_features(dst, biases, ft_weights, features) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    scalar::accumulate_features(dst, biases, ft_weights, features);
}

/// Elementwise wrapping `dst[i] += src[i]` for `i16` slices.
///
/// # Panics
/// Panics if `dst.len() != src.len()`.
#[inline]
pub fn vec_add_i16(dst: &mut [i16], src: &[i16]) {
    assert_eq!(dst.len(), src.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above and slice lengths asserted equal.
            unsafe { avx2::vec_add(dst, src) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        unsafe { neon::vec_add(dst, src) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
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
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above and slice lengths asserted equal.
            unsafe { avx2::vec_sub(dst, src) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        unsafe { neon::vec_sub(dst, src) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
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
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above and all slice lengths asserted equal.
            unsafe { avx2::copy_sub_add(dst, src, sub, add) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::copy_sub_add(dst, src, sub, add) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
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
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above and all slice lengths asserted equal.
            unsafe { avx2::copy_sub_sub_add(dst, src, sub1, sub2, add) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::copy_sub_sub_add(dst, src, sub1, sub2, add) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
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
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above and all slice lengths asserted equal.
            unsafe { avx2::copy_sub_sub_add_add(dst, src, sub1, sub2, add1, add2) };
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and all slice lengths asserted equal.
        unsafe { neon::copy_sub_sub_add_add(dst, src, sub1, sub2, add1, add2) };
        return;
    }

    #[cfg(not(target_arch = "aarch64"))]
    scalar::copy_sub_sub_add_add(dst, src, sub1, sub2, add1, add2);
}

/// `SCReLU` dot product: `sum(clamp(acc[i], 0, QA)^2 * weights[i])` in `i64`.
///
/// The result is at scale `QA^2 * QB`.
///
/// # Panics
/// Panics if `acc.len() != weights.len()`.
#[must_use]
#[inline]
pub fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
    assert_eq!(acc.len(), weights.len());

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 verified above and slice lengths asserted equal.
            return unsafe { avx2::screlu_dot(acc, weights) };
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is always available on AArch64 and slice lengths asserted equal.
        return unsafe { neon::screlu_dot(acc, weights) };
    }

    #[cfg(not(target_arch = "aarch64"))]
    scalar::screlu_dot(acc, weights)
}

#[cfg(any(not(target_arch = "aarch64"), test))]
mod scalar {
    use super::{HIDDEN_SIZE, QA};

    pub fn accumulate_features(
        dst: &mut [i16; HIDDEN_SIZE],
        biases: &[i16; HIDDEN_SIZE],
        ft_weights: &[[i16; HIDDEN_SIZE]],
        features: &[usize],
    ) {
        *dst = *biases;
        for &f in features {
            vec_add(dst, &ft_weights[f]);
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
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::{
        __m256i, _mm_add_epi64, _mm_cvtsi128_si64, _mm_unpackhi_epi64, _mm256_add_epi16,
        _mm256_add_epi64, _mm256_castsi256_si128, _mm256_extracti128_si256, _mm256_loadu_si256,
        _mm256_max_epi16, _mm256_min_epi16, _mm256_mul_epi32, _mm256_mullo_epi16,
        _mm256_set1_epi16, _mm256_setzero_si256, _mm256_srai_epi16, _mm256_srli_epi64,
        _mm256_storeu_si256, _mm256_sub_epi16, _mm256_unpackhi_epi16, _mm256_unpacklo_epi16,
    };

    use super::{HIDDEN_SIZE, QA};

    #[target_feature(enable = "avx2")]
    pub unsafe fn accumulate_features(
        dst: &mut [i16; HIDDEN_SIZE],
        biases: &[i16; HIDDEN_SIZE],
        ft_weights: &[[i16; HIDDEN_SIZE]],
        features: &[usize],
    ) {
        const CHUNK: usize = 128; // 8 x 16 i16 lanes in 8 YMM registers
        const { assert!(HIDDEN_SIZE.is_multiple_of(CHUNK)) };

        let mut offset = 0;
        while offset < HIDDEN_SIZE {
            // SAFETY: offset + 128 <= HIDDEN_SIZE for every iteration; ft_weights[f] bounds-checked.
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
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn vec_add(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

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
    pub unsafe fn vec_sub(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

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

    #[target_feature(enable = "avx2")]
    fn hsum_epi64(v: __m256i) -> i64 {
        let hi128 = _mm256_extracti128_si256(v, 1);
        let lo128 = _mm256_castsi256_si128(v);
        let sum128 = _mm_add_epi64(lo128, hi128);
        let hi64 = _mm_unpackhi_epi64(sum128, sum128);
        let sum64 = _mm_add_epi64(sum128, hi64);
        _mm_cvtsi128_si64(sum64)
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use std::arch::aarch64::{
        vaddq_s16, vaddvq_s64, vdupq_n_s16, vdupq_n_s64, vget_high_s16, vget_high_s32,
        vget_low_s16, vget_low_s32, vld1q_s16, vmaxq_s16, vminq_s16, vmlal_s32, vmovl_s16,
        vmulq_s32, vst1q_s16, vsubq_s16,
    };

    use super::{HIDDEN_SIZE, QA};

    pub unsafe fn accumulate_features(
        dst: &mut [i16; HIDDEN_SIZE],
        biases: &[i16; HIDDEN_SIZE],
        ft_weights: &[[i16; HIDDEN_SIZE]],
        features: &[usize],
    ) {
        const CHUNK: usize = 64; // 8 x 8 i16 lanes in 8 NEON registers
        const { assert!(HIDDEN_SIZE.is_multiple_of(CHUNK)) };

        let mut offset = 0;
        while offset < HIDDEN_SIZE {
            // SAFETY: offset + 64 <= HIDDEN_SIZE for every iteration; ft_weights[f] bounds-checked.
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
    }

    pub unsafe fn vec_add(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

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

    pub unsafe fn vec_sub(dst: &mut [i16], src: &[i16]) {
        let len = dst.len();
        let dst_ptr = dst.as_mut_ptr();
        let src_ptr = src.as_ptr();
        let mut i = 0;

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
    pub unsafe fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        // SAFETY: caller ensures acc.len() == weights.len() and NEON is mandatory on AArch64.
        unsafe {
            let len = acc.len();
            let mut sum = vdupq_n_s64(0);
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
                sum = vmlal_s32(sum, vget_low_s32(sq_lo), vget_low_s32(w_lo));
                sum = vmlal_s32(sum, vget_high_s32(sq_lo), vget_high_s32(w_lo));

                let clamp_hi = vmovl_s16(vget_high_s16(clamped));
                let w_hi = vmovl_s16(vget_high_s16(w));
                let sq_hi = vmulq_s32(clamp_hi, clamp_hi);
                sum = vmlal_s32(sum, vget_low_s32(sq_hi), vget_low_s32(w_hi));
                sum = vmlal_s32(sum, vget_high_s32(sq_hi), vget_high_s32(w_hi));

                i += 8;
            }

            let mut result = vaddvq_s64(sum);

            while i < len {
                let c = i64::from((*acc.get_unchecked(i)).clamp(0, QA));
                result += c * c * i64::from(*weights.get_unchecked(i));
                i += 1;
            }
            result
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec_add_and_sub_match_scalar_across_lengths_and_wrapping() {
        for len in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, HIDDEN_SIZE] {
            let initial: Vec<i16> = (0..len)
                .map(|i| {
                    if i.is_multiple_of(7) {
                        i16::MAX - 5
                    } else if i.is_multiple_of(11) {
                        i16::MIN + 5
                    } else {
                        ((i as i32 * 37) - 500) as i16
                    }
                })
                .collect();
            let delta: Vec<i16> = (0..len).map(|i| ((i as i32 * 19) - 200) as i16).collect();

            let mut simd_buf = initial.clone();
            let mut scalar_buf = initial.clone();

            vec_add_i16(&mut simd_buf, &delta);
            scalar::vec_add(&mut scalar_buf, &delta);
            assert_eq!(simd_buf, scalar_buf, "vec_add mismatch for len={len}");

            vec_sub_i16(&mut simd_buf, &delta);
            scalar::vec_sub(&mut scalar_buf, &delta);
            assert_eq!(simd_buf, scalar_buf, "vec_sub mismatch for len={len}");
            assert_eq!(simd_buf, initial, "roundtrip mismatch for len={len}");
        }
    }

    #[test]
    fn screlu_dot_matches_scalar_across_lengths() {
        for len in [0, 1, 7, 8, 15, 16, 17, 31, 32, 33, HIDDEN_SIZE, 259] {
            let acc: Vec<i16> = (0..len).map(|i| ((i as i32 * 5) - 300) as i16).collect();
            let weights: Vec<i16> = (0..len).map(|i| ((i as i32 % 201) - 100) as i16).collect();

            let expected = scalar::screlu_dot(&acc, &weights);
            assert_eq!(
                screlu_dot(&acc, &weights),
                expected,
                "screlu_dot mismatch for len={len}",
            );
        }
    }

    #[test]
    fn screlu_dot_handles_extreme_weights_without_i32_overflow() {
        let acc = [QA; HIDDEN_SIZE];
        let max_weights = [i16::MAX; HIDDEN_SIZE];
        let min_weights = [i16::MIN; HIDDEN_SIZE];

        let expected_max = HIDDEN_SIZE as i64 * i64::from(QA) * i64::from(QA) * i64::from(i16::MAX);
        let expected_min = HIDDEN_SIZE as i64 * i64::from(QA) * i64::from(QA) * i64::from(i16::MIN);

        assert_eq!(screlu_dot(&acc, &max_weights), expected_max);
        assert_eq!(screlu_dot(&acc, &min_weights), expected_min);
        assert_eq!(
            screlu_dot(&acc, &max_weights),
            scalar::screlu_dot(&acc, &max_weights),
        );
        assert_eq!(
            screlu_dot(&acc, &min_weights),
            scalar::screlu_dot(&acc, &min_weights),
        );
    }

    #[test]
    fn accumulate_features_matches_scalar() {
        let biases: [i16; HIDDEN_SIZE] = std::array::from_fn(|i| (i as i16).wrapping_mul(13) - 200);
        let ft_weights: Vec<[i16; HIDDEN_SIZE]> = (0..40)
            .map(|f| std::array::from_fn(|h| ((f * 31 + h * 7) as i32 % 401 - 200) as i16))
            .collect();

        for features in [
            &[][..],
            &[0][..],
            &[3, 17, 39][..],
            &(0..32).collect::<Vec<_>>()[..],
        ] {
            let mut simd_dst = [0i16; HIDDEN_SIZE];
            let mut scalar_dst = [0i16; HIDDEN_SIZE];

            accumulate_features(&mut simd_dst, &biases, &ft_weights, features);
            scalar::accumulate_features(&mut scalar_dst, &biases, &ft_weights, features);
            assert_eq!(simd_dst, scalar_dst);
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
    fn fused_copy_kernels_match_scalar_across_lengths_and_wrapping() {
        let make_vec = |len: usize, mul: i32, bias: i32| -> Vec<i16> {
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
        };

        for len in [
            0,
            1,
            7,
            8,
            15,
            16,
            17,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            HIDDEN_SIZE,
            259,
        ] {
            let src = make_vec(len, 37, 500);
            let sub1 = make_vec(len, 19, 200);
            let sub2 = make_vec(len, 53, 900);
            let add1 = make_vec(len, 29, 300);
            let add2 = make_vec(len, 61, 1100);

            let mut simd_dst = vec![0i16; len];
            let mut scalar_dst = vec![0i16; len];

            copy_sub_add_i16(&mut simd_dst, &src, &sub1, &add1);
            scalar::copy_sub_add(&mut scalar_dst, &src, &sub1, &add1);
            assert_eq!(simd_dst, scalar_dst, "copy_sub_add mismatch for len={len}");

            copy_sub_sub_add_i16(&mut simd_dst, &src, &sub1, &sub2, &add1);
            scalar::copy_sub_sub_add(&mut scalar_dst, &src, &sub1, &sub2, &add1);
            assert_eq!(
                simd_dst, scalar_dst,
                "copy_sub_sub_add mismatch for len={len}",
            );

            copy_sub_sub_add_add_i16(&mut simd_dst, &src, &sub1, &sub2, &add1, &add2);
            scalar::copy_sub_sub_add_add(&mut scalar_dst, &src, &sub1, &sub2, &add1, &add2);
            assert_eq!(
                simd_dst, scalar_dst,
                "copy_sub_sub_add_add mismatch for len={len}",
            );
        }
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
}
