//! Fast, platform-independent deterministic PRNG (Xoshiro256++ seeded via SplitMix64).
//!
//! Having a zero-dependency PRNG inside `slither-core` guarantees bit-for-bit
//! deterministic headless simulations across all platforms and Rust versions.

use std::f32::consts::TAU;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeterministicRng {
    s: [u64; 4],
}

impl DeterministicRng {
    /// Creates a new deterministic RNG from a 64-bit seed using SplitMix64 expansion.
    pub fn from_seed(mut seed: u64) -> Self {
        let mut next_splitmix = || {
            seed = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let s = [
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
            next_splitmix(),
        ];
        Self { s }
    }

    /// Generates the next `u64` using Xoshiro256++.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[0]
            .wrapping_add(self.s[3])
            .rotate_left(23)
            .wrapping_add(self.s[0]);

        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }

    /// Returns a uniform `f32` in `[0.0, 1.0)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // Use the top 24 bits for exact IEEE-754 f32 mantissa precision.
        ((self.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
    }

    /// Returns a uniform `f32` in `[min, max)`.
    #[inline]
    pub fn range_f32(&mut self, min: f32, max: f32) -> f32 {
        min + self.next_f32() * (max - min)
    }

    /// Returns a uniform `u8` in `[0, upper)`.
    #[inline]
    pub fn range_u8(&mut self, upper: u8) -> u8 {
        if upper == 0 {
            return 0;
        }
        (self.next_u64() % (upper as u64)) as u8
    }

    /// Samples a uniformly distributed 2D point inside a disk of `radius`.
    #[inline]
    pub fn point_in_disk(&mut self, radius: f32) -> (f32, f32) {
        let r = radius * self.next_f32().sqrt();
        let theta = self.next_f32() * TAU;
        (r * theta.cos(), r * theta.sin())
    }
}
