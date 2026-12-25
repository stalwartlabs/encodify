/*
 * SPDX-FileCopyrightText: 2026 Stalwart Labs <hello@stalw.art>
 *
 * SPDX-License-Identifier: Apache-2.0 OR MIT
 */

use std::mem::MaybeUninit;

pub(crate) const BLOCK: usize = 64;

pub(crate) const AHEAD: usize = 2;

pub(crate) const WINDOW: usize = 2 * BLOCK;

pub(crate) type Window = [u8; WINDOW];
pub(crate) type Room = [MaybeUninit<u8>; WINDOW];

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BodyMasks {
    pub(crate) equals: u64,
    pub(crate) cr: u64,
    pub(crate) lf: u64,
    pub(crate) blank: u64,
    pub(crate) hex: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct BodyPlan {
    masks: BodyMasks,
    pub(crate) stops: u64,
    pub(crate) irregular: u64,
    soft: u64,
    long: u64,
    crlf_next: u64,
}

impl BodyPlan {
    #[inline(always)]
    pub(crate) fn new(masks: BodyMasks, [first, second]: [u8; AHEAD]) -> Self {
        let BodyMasks {
            equals,
            cr,
            lf,
            blank,
            hex,
        } = masks;
        let next = |mask: u64, ahead: bool| (mask >> 1) | (u64::from(ahead) << (BLOCK - 1));
        let lf_next = next(lf, first == b'\n');
        let cr_next = next(cr, first == b'\r');
        let crlf_next = cr_next & next(lf_next, second == b'\n');
        let hex_next = next(hex, first.is_ascii_hexdigit());
        let digits = hex_next & next(hex_next, second.is_ascii_hexdigit());
        let odd = (cr & !lf_next) | (blank & (lf_next | cr_next));
        BodyPlan {
            masks,
            stops: equals | odd,
            irregular: (equals & !(digits | lf_next | crlf_next)) | odd,
            soft: equals & !digits,
            long: equals & !lf_next,
            crlf_next,
        }
    }

    #[inline(always)]
    pub(crate) fn removed(self) -> usize {
        let equals = self.masks.equals;
        2 * equals.count_ones() as usize + (equals & self.crlf_next).count_ones() as usize
    }

    #[inline(always)]
    pub(crate) fn dropped(self) -> (u64, u64) {
        let equals = self.masks.equals;
        (
            self.soft | (equals << 1) | (self.long << 2),
            (equals >> (BLOCK - 1)) | (self.long >> (BLOCK - 2)),
        )
    }
}

#[cfg(encodify_simd)]
pub(crate) static COMPACT: [[u8; 8]; 256] = {
    let mut table = [[0x80; 8]; 256];
    let mut mask = 0;
    while mask < 256 {
        let mut from = 0;
        let mut to = 0;
        while from < 8 {
            if mask >> from & 1 == 1 {
                table[mask][to] = from as u8;
                to += 1;
            }
            from += 1;
        }
        mask += 1;
    }
    table
};

#[cfg(encodify_simd)]
#[inline(always)]
pub(crate) const fn kept_ends(keep: u64) -> u64 {
    let pairs = keep - ((keep >> 1) & 0x5555_5555_5555_5555);
    let nibbles = (pairs & 0x3333_3333_3333_3333) + ((pairs >> 2) & 0x3333_3333_3333_3333);
    let bytes = (nibbles + (nibbles >> 4)) & 0x0f0f_0f0f_0f0f_0f0f;
    bytes.wrapping_mul(0x0101_0101_0101_0101)
}
