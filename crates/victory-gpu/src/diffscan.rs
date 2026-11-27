//! Which pieces of a host copy differ from the bytes kept before a submission
//! ran (`crate::shadow::Shadow::copy_back`): the compare that finds where the
//! GPU wrote. It reads every byte of the declared ranges twice and is bound by
//! memory bandwidth. The pieces are independent, so a submission's compares are
//! cut into spans that `crate::shadow::scan_ranges` runs on the copy pool's
//! threads; this file is the compare of one span, in plain `std`.

use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};

/// How many pieces a range of `len` bytes has when its pieces are cut at
/// multiples of `piece` of the addresses and its first byte is `phase` bytes
/// into its piece.
pub(crate) fn pieces(len: usize, phase: usize, piece: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let first = (piece - phase % piece).min(len);
    1 + (len - first).div_ceil(piece)
}

/// For the pieces `span` (indices as of [`pieces`]) of the range `host`/`old`
/// (the same length): whether each differs, stored in `out` at its index.
/// Pieces outside `span` are left alone, so spans may be scanned beside each
/// other.
pub(crate) fn scan(
    host: &[u8],
    old: &[u8],
    phase: usize,
    piece: usize,
    span: Range<usize>,
    out: &[AtomicBool],
) {
    assert_eq!(host.len(), old.len());
    let len = host.len();
    let first = (piece - phase % piece).min(len);
    for i in span {
        let (at, n) = if i == 0 {
            (0, first)
        } else {
            let at = first + (i - 1) * piece;
            (at, piece.min(len - at))
        };
        out[i].store(host[at..at + n] != old[at..at + n], Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{pieces, scan};
    use std::sync::atomic::{AtomicBool, Ordering};

    /// The same answer as comparing piece by piece, for any phase and any
    /// way of cutting the pieces into spans.
    #[test]
    fn matches_the_piece_by_piece_oracle() {
        const PIECE: usize = 64;
        for len in [0, 1, 63, 64, 65, 200, 64 * 7 + 3] {
            for phase in [0, 1, 17, 63] {
                let old: Vec<u8> = (0..len).map(|i| (i * 7) as u8).collect();
                for stride in [1, 5, 61, 130, len + 1] {
                    let mut host = old.clone();
                    for i in (3..len).step_by(stride) {
                        host[i] ^= 0x5a;
                    }
                    let mut expected = Vec::new();
                    let mut at = 0;
                    while at < len {
                        let n = (PIECE - (phase + at) % PIECE).min(len - at);
                        expected.push(host[at..at + n] != old[at..at + n]);
                        at += n;
                    }
                    let count = pieces(len, phase, PIECE);
                    assert_eq!(count, expected.len(), "len {len} phase {phase}");
                    for step in [1, 2, 3, count.max(1)] {
                        let out: Vec<AtomicBool> =
                            (0..count).map(|_| AtomicBool::new(false)).collect();
                        for from in (0..count).step_by(step) {
                            scan(
                                &host,
                                &old,
                                phase,
                                PIECE,
                                from..(from + step).min(count),
                                &out,
                            );
                        }
                        let got: Vec<bool> =
                            out.iter().map(|o| o.load(Ordering::Relaxed)).collect();
                        assert_eq!(
                            got, expected,
                            "len {len} phase {phase} stride {stride} step {step}"
                        );
                    }
                }
            }
        }
    }
}
