//! Sparse submission refresh ranges, adapted from Vesper 606b788.
use std::sync::OnceLock;

static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub(super) fn note(ranges: &RefreshRanges) {
    if let RefreshRanges::Sparse(spans) = ranges
        && let (Some(first), Some(last)) = (spans.first(), spans.last())
    {
        let bytes = (last.1 - first.0).saturating_sub(ranges.bytes());
        SKIPPED.fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

pub(super) fn line() {
    let bytes = SKIPPED.swap(0, std::sync::atomic::Ordering::Relaxed);
    if bytes != 0 {
        tracing::info!(target: "victory_gpu::portwatch", gap_bytes_skipped = bytes, "sparse shadow refresh");
    }
}

fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::switch::on("VICTORY_SPARSE_REFRESH"))
}

/// Title-address ranges requested from one shadow, in address order. Keep the
/// common contiguous case inline. A gap of at least one write-watch block
/// does not belong to either request and need not be brought into RAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum RefreshRanges {
    One((usize, usize)),
    Sparse(Vec<(usize, usize)>),
}

impl Default for RefreshRanges {
    fn default() -> Self {
        Self::One((0, 0))
    }
}

impl RefreshRanges {
    pub(super) fn spans(&self) -> &[(usize, usize)] {
        match self {
            Self::One(r) if r.0 < r.1 => std::slice::from_ref(r),
            Self::One(_) => &[],
            Self::Sparse(ranges) => ranges,
        }
    }

    pub(super) fn bytes(&self) -> usize {
        self.spans().iter().map(|&(from, to)| to - from).sum()
    }

    pub(super) fn covers(&self, from: usize, to: usize) -> bool {
        match self {
            Self::One(r) => r.0 <= from && to <= r.1,
            Self::Sparse(spans) => {
                let i = spans.partition_point(|r| r.0 <= from);
                i != 0 && to <= spans[i - 1].1
            }
        }
    }

    /// Keep only ranges that still need work. Returns whether any remain.
    pub(super) fn retain(&mut self, mut keep: impl FnMut(usize, usize) -> bool) -> bool {
        match self {
            Self::One((from, to)) => {
                if *from < *to && keep(*from, *to) {
                    return true;
                }
                *self = Self::default();
                false
            }
            Self::Sparse(ranges) => {
                ranges.retain(|&(from, to)| keep(from, to));
                if let [r] = ranges[..] {
                    *self = Self::One(r);
                    return true;
                }
                !ranges.is_empty()
            }
        }
    }

    pub(super) fn add(&mut self, from: usize, to: usize) {
        self.add_with_policy(from, to, enabled());
    }

    fn add_with_policy(&mut self, from: usize, to: usize, sparse: bool) {
        if from >= to {
            return;
        }
        const GAP: usize = crate::watch::PAGE;
        match self {
            Self::One(r) => {
                if r.0 == r.1 {
                    *r = (from, to);
                } else if sparse && from.saturating_sub(r.1) >= GAP {
                    *self = Self::Sparse(vec![*r, (from, to)]);
                } else if sparse && r.0.saturating_sub(to) >= GAP {
                    *self = Self::Sparse(vec![(from, to), *r]);
                } else {
                    *r = (r.0.min(from), r.1.max(to));
                }
            }
            Self::Sparse(ranges) => {
                let i = ranges.partition_point(|r| from.saturating_sub(r.1) >= GAP);
                let count = ranges[i..].partition_point(|r| r.0.saturating_sub(to) < GAP);
                if count == 0 {
                    ranges.insert(i, (from, to));
                } else {
                    let end = to.max(ranges[i + count - 1].1);
                    ranges[i] = (from.min(ranges[i].0), end);
                    if count > 1 {
                        ranges.drain(i + 1..i + count);
                        if ranges.len() == 1 {
                            *self = Self::One(ranges[0]);
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::RefreshRanges;

    #[test]
    fn sparse_ranges_join_bridges_but_preserve_a_block_sized_hole() {
        let block = crate::watch::PAGE;
        let mut ranges = RefreshRanges::default();
        ranges.add_with_policy(8 * block, 8 * block + 1, true);
        ranges.add_with_policy(4 * block, 4 * block + 1, true);
        ranges.add_with_policy(0, 1, true);
        ranges.add_with_policy(0, 0, true);
        ranges.add_with_policy(1, 3 * block, true);
        assert_eq!(ranges.spans(), &[(0, 3 * block), (4 * block, 4 * block + 1), (8 * block, 8 * block + 1)]);
        ranges.add_with_policy(3 * block + 1, 8 * block, true);
        assert_eq!(ranges, RefreshRanges::One((0, 8 * block + 1)));
        ranges.add_with_policy(usize::MAX - 3, usize::MAX, true);
        assert!(!ranges.covers(8 * block, usize::MAX));
        assert!(ranges.retain(|from, _| from != 0));
        assert_eq!(ranges, RefreshRanges::One((usize::MAX - 3, usize::MAX)));
    }
}
