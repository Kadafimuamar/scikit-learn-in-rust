use crate::Result;
use heaps::Heaps;

mod heaps;

const SORTED_LIMIT: usize = 8_192;

/// Exact one-based order statistic of the last `window` absolute errors.
/// Ties occupy separate ranks. Ordering follows [`f64::total_cmp`], so `-0.0`
/// precedes `0.0`. The first result is available when the window fills;
/// no interpolation is performed.
///
/// A window of size `W` reserves `W` errors in a ring. For `W <= 8192`,
/// a sorted vector reserves another `W` errors (`16 * W` bytes of buffers
/// in total). Updates take O(W) worst case. Larger windows use two heaps
/// sharing `W` slot IDs and an inverse map of `W` positions, all `u16`
/// (`12 * W` bytes including the ring). Updates then take O(log W) worst
/// case. Neither path allocates during updates. Queries take O(1).
///
/// With `serde`, checkpoints store the parameters, total count and retained
/// errors from oldest to newest. Use a format that round-trips `f64` for
/// exact continuation. Loading rebuilds the index.
#[derive(Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize))]
pub struct RollingErrorRank {
    window: usize,
    rank: usize,
    count: usize,
    errors: Ring,
    #[cfg_attr(feature = "serde", serde(skip))]
    index: Index,
}

#[derive(Debug)]
enum Index {
    Sorted(Vec<f64>),
    Heaps(Heaps),
}

// Each error stays in the same ring slot even as it moves through the heaps.
#[derive(Debug)]
struct Ring {
    values: Vec<f64>,
    oldest: usize,
}

impl Ring {
    fn push(&mut self, window: usize, error: f64) -> (usize, Option<f64>) {
        if self.values.len() < window {
            let slot = self.values.len();
            self.values.push(error);
            return (slot, None);
        }
        let slot = self.oldest;
        self.oldest = if slot + 1 == window { 0 } else { slot + 1 };
        (slot, Some(std::mem::replace(&mut self.values[slot], error)))
    }

    fn iter(&self) -> impl ExactSizeIterator<Item = f64> + DoubleEndedIterator {
        let (newer, older) = self.values.split_at(self.oldest);
        (0..self.values.len()).map(move |i| {
            if i < older.len() {
                older[i]
            } else {
                newer[i - older.len()]
            }
        })
    }
}

impl PartialEq for RollingErrorRank {
    fn eq(&self, other: &Self) -> bool {
        // Ring offsets and heap layouts can change on a checkpoint round trip.
        self.window == other.window
            && self.rank == other.rank
            && self.count == other.count
            && self.errors().eq(other.errors())
    }
}

impl Clone for RollingErrorRank {
    fn clone(&self) -> Self {
        // Keep the spare capacity even when cloning a partially filled window.
        let copy = |values: &[f64]| {
            let mut buffer = Vec::with_capacity(self.window);
            buffer.extend_from_slice(values);
            buffer
        };
        Self {
            errors: Ring {
                values: copy(&self.errors.values),
                ..self.errors
            },
            index: match &self.index {
                Index::Sorted(sorted) => Index::Sorted(copy(sorted)),
                Index::Heaps(heaps) => Index::Heaps(heaps.clone()),
            },
            ..*self
        }
    }
}

fn validate_error(error: f64) -> Result<()> {
    if !error.is_finite() || error < 0. {
        return Err("expected a finite nonnegative absolute error");
    }
    Ok(())
}

impl RollingErrorRank {
    pub const MAX_WINDOW: usize = 65_536;

    /// Start an empty window of size `1..=MAX_WINDOW`. Rank 1 selects its
    /// minimum and rank `window` its maximum.
    pub fn new(window: usize, rank: usize) -> Result<Self> {
        if !(1..=Self::MAX_WINDOW).contains(&window) {
            return Err("expected a window of 1 to 65536 errors");
        }
        if !(1..=window).contains(&rank) {
            return Err("expected a one-based rank within the window");
        }
        Ok(Self {
            window,
            rank,
            count: 0,
            errors: Ring {
                values: Vec::with_capacity(window),
                oldest: 0,
            },
            index: if window <= SORTED_LIMIT {
                Index::Sorted(Vec::with_capacity(window))
            } else {
                Index::Heaps(Heaps::new(window))
            },
        })
    }

    /// Record one finite, nonnegative error, evicting the oldest if full.
    /// Invalid errors and count overflow leave the window intact.
    pub fn partial_fit_one(&mut self, error: f64) -> Result<()> {
        validate_error(error)?;
        let count = self.count.checked_add(1).ok_or("sample count overflow")?;
        let (slot, expired) = self.errors.push(self.window, error);
        match &mut self.index {
            Index::Sorted(sorted) => update_sorted(sorted, error, expired),
            Index::Heaps(heaps) => heaps.update(&self.errors.values, self.rank, slot),
        }
        self.count = count;
        Ok(())
    }

    /// The selected error, or `None` until the window is full.
    #[inline]
    pub fn value(&self) -> Option<f64> {
        (self.errors.values.len() == self.window).then(|| match &self.index {
            Index::Sorted(sorted) => sorted[self.rank - 1],
            Index::Heaps(heaps) => heaps.value(&self.errors.values),
        })
    }

    pub fn window(&self) -> usize {
        self.window
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    /// Total accepted errors, including those already evicted.
    pub fn count(&self) -> usize {
        self.count
    }

    /// Retained errors in chronological order, oldest first.
    pub fn errors(&self) -> impl ExactSizeIterator<Item = f64> + DoubleEndedIterator {
        self.errors.iter()
    }
}

#[inline]
fn update_sorted(sorted: &mut Vec<f64>, error: f64, expired: Option<f64>) {
    let position = |v| sorted.partition_point(|x| x.total_cmp(&v).is_lt());
    let insert = position(error);
    if let Some(old) = expired {
        // Both positions refer to the old index. Shift only the interval
        // between them, removing exactly one copy even when values tie.
        let remove = position(old);
        if remove < insert {
            sorted.copy_within(remove + 1..insert, remove);
            sorted[insert - 1] = error;
        } else {
            sorted.copy_within(insert..remove, insert + 1);
            sorted[insert] = error;
        }
    } else {
        sorted.insert(insert, error);
    }
}

#[cfg(feature = "serde")]
mod checkpoint {
    use super::{Index, Ring, RollingErrorRank, validate_error};
    use serde::{
        Deserialize, Deserializer, Serialize, Serializer,
        de::{Error, SeqAccess, Visitor},
    };
    use std::fmt;

    impl Serialize for Ring {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            serializer.collect_seq(self.iter())
        }
    }

    // Bound decoding even when errors precede the parameters or the format
    // provides no sequence length.
    fn read_errors<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f64>, D::Error> {
        struct Errors;
        impl<'de> Visitor<'de> for Errors {
            type Value = Vec<f64>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(f, "at most {} errors", RollingErrorRank::MAX_WINDOW)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let size = seq.size_hint().unwrap_or(0);
                if size > RollingErrorRank::MAX_WINDOW {
                    return Err(A::Error::invalid_length(size, &self));
                }
                let mut errors = Vec::with_capacity(size);
                while let Some(error) = seq.next_element()? {
                    if errors.len() == RollingErrorRank::MAX_WINDOW {
                        return Err(A::Error::invalid_length(errors.len() + 1, &self));
                    }
                    validate_error(error).map_err(A::Error::custom)?;
                    errors.push(error);
                }
                Ok(errors)
            }
        }
        d.deserialize_seq(Errors)
    }

    impl<'de> Deserialize<'de> for RollingErrorRank {
        fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
            #[derive(Deserialize)]
            #[serde(rename = "RollingErrorRank", deny_unknown_fields)]
            struct Snapshot {
                window: usize,
                rank: usize,
                count: usize,
                #[serde(deserialize_with = "read_errors")]
                errors: Vec<f64>,
            }
            let Snapshot {
                window,
                rank,
                count,
                errors,
            } = Snapshot::deserialize(d)?;
            if errors.len() != count.min(window) {
                return Err(D::Error::custom("inconsistent retained error count"));
            }
            let mut state = Self::new(window, rank).map_err(D::Error::custom)?;
            state.count = count;
            state.errors.values.extend_from_slice(&errors);
            match &mut state.index {
                Index::Sorted(sorted) => {
                    sorted.extend_from_slice(&errors);
                    sorted.sort_unstable_by(f64::total_cmp);
                }
                Index::Heaps(heaps) => {
                    for slot in 0..errors.len() {
                        heaps.update(&errors[..=slot], rank, slot);
                    }
                }
            }
            Ok(state)
        }
    }
}
