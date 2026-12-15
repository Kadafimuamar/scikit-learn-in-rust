use std::{cmp::Ordering, ops::Range};

// Both maps are zero-based, including at the maximum window size.
const _: () = assert!(super::RollingErrorRank::MAX_WINDOW - 1 <= u16::MAX as usize);

/// The first `rank` slots form a max-heap of the smallest errors. The rest
/// form a min-heap. The first heap's root is the requested order statistic.
#[derive(Clone, Debug)]
pub(super) struct Heaps {
    slots: Box<[u16]>,
    positions: Box<[u16]>,
}

impl Heaps {
    pub(super) fn new(window: usize) -> Self {
        // Unfilled slots wait at the end in arrival order. Filling one is
        // the same operation as replacing an expired error in place.
        let slots: Box<[_]> = (0..window).map(|i| i as u16).collect();
        Self {
            positions: slots.clone(),
            slots,
        }
    }

    #[inline]
    pub(super) fn value(&self, errors: &[f64]) -> f64 {
        errors[self.slots[0] as usize]
    }

    pub(super) fn update(&mut self, errors: &[f64], rank: usize, slot: usize) {
        let changed = self.positions[slot] as usize;
        // Compare the changed entry with the opposite root. If they cross
        // the rank boundary, exchange them and repair one path in each heap.
        let (low, high) = if changed < rank {
            (changed, rank)
        } else {
            (0, changed)
        };
        let key = |i: usize| errors[self.slots[i] as usize];
        let crossed = high < errors.len() && key(low).total_cmp(&key(high)).is_gt();
        if crossed {
            self.slots.swap(low, high);
        }
        if changed < rank || crossed {
            self.repair(errors, 0..rank.min(errors.len()), low, Ordering::Greater);
        }
        if changed >= rank || crossed {
            self.repair(errors, rank..errors.len(), high, Ordering::Less);
        }
    }

    #[inline]
    fn repair(&mut self, errors: &[f64], range: Range<usize>, at: usize, priority: Ordering) {
        let base = range.start;
        let heap = &mut self.slots[range];
        let above = |a: u16, b: u16| errors[a as usize].total_cmp(&errors[b as usize]) == priority;

        // Hold the changed slot aside. Move its hole up or down the tree,
        // recording the new position of each displaced slot exactly once.
        let mut i = at - base;
        let slot = heap[i];
        while i > 0 {
            let parent = (i - 1) / 2;
            if !above(slot, heap[parent]) {
                break;
            }
            heap[i] = heap[parent];
            self.positions[heap[i] as usize] = (base + i) as u16;
            i = parent;
        }
        while i < heap.len() / 2 {
            let mut child = 2 * i + 1;
            if child + 1 < heap.len() && above(heap[child + 1], heap[child]) {
                child += 1;
            }
            if !above(heap[child], slot) {
                break;
            }
            heap[i] = heap[child];
            self.positions[heap[i] as usize] = (base + i) as u16;
            i = child;
        }
        heap[i] = slot;
        self.positions[slot as usize] = (base + i) as u16;
    }
}
