//! MT19937 draws compatible with NumPy's seeded RandomState.
mod sampling;
const SIZE: usize = 624;

#[derive(Clone)]
pub(crate) struct Mt19937 {
    state: [u32; SIZE],
    pos: usize,
    spare: Option<f64>,
}

impl Mt19937 {
    pub fn new(seed: u32) -> Self {
        let mut state = [0; SIZE];
        state[0] = seed;
        for i in 1..SIZE {
            let x = state[i - 1];
            state[i] = (x ^ (x >> 30))
                .wrapping_mul(1812433253)
                .wrapping_add(i as u32);
        }
        Self {
            state,
            pos: SIZE,
            spare: None,
        }
    }
    fn twist(&mut self) {
        for i in 0..SIZE {
            let bits = (self.state[i] & 0x80000000) | (self.state[(i + 1) % SIZE] & 0x7fffffff);
            self.state[i] = self.state[(i + 397) % SIZE]
                ^ (bits >> 1)
                ^ if bits & 1 == 0 { 0 } else { 0x9908b0df };
        }
        self.pos = 0;
    }
    #[inline]
    fn temper(mut x: u32) -> u32 {
        x ^= x >> 11;
        x ^= (x << 7) & 0x9d2c5680;
        x ^= (x << 15) & 0xefc60000;
        x ^ (x >> 18)
    }
    fn next(&mut self) -> u32 {
        if self.pos == SIZE {
            self.twist();
        }
        let x = self.state[self.pos];
        self.pos += 1;
        Self::temper(x)
    }
    #[inline]
    fn fraction(a: u32, b: u32) -> f64 {
        let high = (a >> 5) as u64;
        let low = (b >> 6) as u64;
        ((high << 26) | low) as f64 / (1_u64 << 53) as f64
    }
    pub fn uniform(&mut self) -> f64 {
        Self::fraction(self.next(), self.next())
    }
    /// One NumPy-compatible uniform per probability. Between twists every
    /// pair of words is independent, so the inner loop can be vectorized.
    pub(crate) fn sample_bits(&mut self, mut probabilities: &mut [f64]) {
        while !probabilities.is_empty() {
            if self.pos == SIZE {
                self.twist();
            }
            if self.pos == SIZE - 1 {
                probabilities[0] = f64::from(self.uniform() < probabilities[0]);
                probabilities = &mut probabilities[1..];
                continue;
            }
            let count = probabilities.len().min((SIZE - self.pos) / 2);
            let (chunk, rest) = probabilities.split_at_mut(count);
            let words = &self.state[self.pos..self.pos + 2 * count];
            for (p, &[a, b]) in chunk.iter_mut().zip(words.as_chunks::<2>().0) {
                let draw = Self::fraction(Self::temper(a), Self::temper(b));
                *p = f64::from(draw < *p);
            }
            self.pos += 2 * count;
            probabilities = rest;
        }
    }
    pub fn normal(&mut self) -> f64 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        loop {
            let a = 2. * self.uniform() - 1.;
            let b = 2. * self.uniform() - 1.;
            let r = a * a + b * b;
            if r > 0. && r < 1. {
                let scale = (-2. * r.ln() / r).sqrt();
                self.spare = Some(a * scale);
                return b * scale;
            }
        }
    }
    /// Uniform index in 0..=max. Reject the excess instead of using modulo.
    pub fn interval(&mut self, max: usize) -> usize {
        if max == 0 {
            return 0;
        }
        let mask = usize::MAX >> max.leading_zeros();
        loop {
            let mut bits = self.next() as usize;
            if max > u32::MAX as usize {
                bits = bits.wrapping_shl(32) | self.next() as usize;
            }
            let v = bits & mask;
            if v <= max {
                return v;
            }
        }
    }
    pub fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut ids: Vec<_> = (0..n).collect();
        self.shuffle(&mut ids);
        ids
    }
    pub fn shuffle<T>(&mut self, ids: &mut [T]) {
        for i in (1..ids.len()).rev() {
            let j = self.interval(i);
            ids.swap(i, j);
        }
    }
}

// Preserve the position within a twist (and the spare Gaussian draw) so
// resuming training consumes the same sequence, without replaying old draws.
#[cfg(feature = "serde")]
impl serde::Serialize for Mt19937 {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (&self.state[..], self.pos, self.spare).serialize(s)
    }
}

#[cfg(feature = "serde")]
impl<'de> serde::Deserialize<'de> for Mt19937 {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (words, pos, spare) = <(Vec<u32>, usize, Option<f64>)>::deserialize(d)?;
        if words.len() != SIZE
            || words.iter().all(|&v| v == 0)
            || pos > SIZE
            || spare.is_some_and(|v| !v.is_finite())
        {
            return Err(serde::de::Error::custom("invalid MT19937 state"));
        }
        let mut state = [0; SIZE];
        state.copy_from_slice(&words);
        Ok(Self { state, pos, spare })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bulk_bits_cross_twists_without_changing_the_next_draw() {
        for offset in [0, 1, SIZE - 2, SIZE - 1, SIZE] {
            let mut rng = Mt19937::new(158);
            for _ in 0..offset {
                rng.next();
            }
            let mut scalar = rng.clone();
            let mut data: Vec<_> = (0..4097).map(|i| (i % 19) as f64 / 18.).collect();
            let expected: Vec<_> = data
                .iter()
                .map(|&p| f64::from(scalar.uniform() < p))
                .collect();
            for batch in data.chunks_mut(311) {
                rng.sample_bits(batch);
            }
            assert_eq!(data, expected);
            assert_eq!(rng.uniform(), scalar.uniform());
        }
    }
    #[test]
    fn numpy_permutation_fixture() {
        assert_eq!(
            Mt19937::new(747).permutation(18),
            [4, 1, 6, 7, 10, 3, 14, 9, 11, 16, 17, 8, 12, 15, 2, 0, 13, 5]
        );
    }
}
