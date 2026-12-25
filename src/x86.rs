/*
 * SPDX-FileCopyrightText: 2026 Stalwart Labs <hello@stalw.art>
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

#![allow(unsafe_code)]

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

const TUNED_FOR_SPLIT_LOADS: bool =
    cfg!(all(target_feature = "sse4.2", not(target_feature = "avx")));

/// Loads the 32 bytes at `at`.
///
/// # Safety
///
/// The CPU must support AVX and `at` must be valid for reading 32 bytes.
#[inline]
#[target_feature(enable = "avx")]
pub(crate) unsafe fn load256(at: *const u8) -> __m256i {
    // SAFETY: the caller guarantees 32 readable bytes; both loads are unaligned.
    unsafe {
        if TUNED_FOR_SPLIT_LOADS {
            _mm256_lddqu_si256(at.cast())
        } else {
            _mm256_loadu_si256(at.cast())
        }
    }
}
