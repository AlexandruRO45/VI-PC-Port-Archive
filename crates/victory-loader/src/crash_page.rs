//! Pure helpers for the instruction bytes and memory the Windows crash handler
//! reads.
//!
//! The handler may only read bytes from the page that holds `Rip`: the CPU
//! fetched the faulting instruction there, so that page is mapped, but the
//! next page need not be. These helpers are pure and portable, so Linux tests
//! cover them even though only the Windows handler uses them.

const PAGE_SIZE: usize = 0x1000;

/// Bytes from `addr` to the end of its 4 KiB page, 1 through `PAGE_SIZE`.
pub(crate) fn page_room(addr: usize) -> usize {
    PAGE_SIZE - (addr & (PAGE_SIZE - 1))
}

/// Whether the three-byte instruction head at `addr` lies in one page.
pub(crate) fn head_fits(addr: usize) -> bool {
    page_room(addr) >= 3
}

/// Length of a register-form SSE4a `extrq`/`insertq` instruction, or `None`
/// for anything else.
///
/// The accepted forms are `66 [rex] 0f 78 imm8 imm8` and `66 [rex] 0f 79`
/// (`extrq`), and `f2 [rex] 0f 78 imm8 imm8` and `f2 [rex] 0f 79`
/// (`insertq`). Every byte the returned length covers must be present in
/// `code`.
pub(crate) fn sse4a_len(code: &[u8]) -> Option<usize> {
    let b = |i: usize| code.get(i).copied();
    let prefix = b(0)?;
    let at = if b(1)? & 0xf0 == 0x40 { 2 } else { 1 };
    if !matches!(prefix, 0x66 | 0xf2) || b(at)? != 0x0f || !matches!(b(at + 1)?, 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2)?;
    if modrm >> 6 != 3 {
        return None;
    }
    if b(at + 1)? == 0x78 {
        // The immediate forms carry two extra bytes the length must cover.
        b(at + 3)?;
        b(at + 4)?;
        Some(at + 5)
    } else {
        Some(at + 3)
    }
}

/// Whether reading 8 bytes at `rsp` stays inside the stack `low..=high`.
///
/// The 8 bytes at `rsp` are inside `[low, high]` only when `rsp >= low` and
/// `rsp + 8 <= high`, computed without wrapping for a non-canonical `rsp`.
pub(crate) fn stack_read_fits(rsp: usize, low: usize, high: usize) -> bool {
    rsp >= low && rsp.checked_add(8).is_some_and(|end| end <= high)
}

#[cfg(test)]
mod tests {
    use super::{head_fits, page_room, sse4a_len, stack_read_fits};

    #[test]
    fn page_room_counts_to_the_page_end() {
        assert_eq!(page_room(0x1000), 4096);
        assert_eq!(page_room(0x1ffe), 2);
        assert_eq!(page_room(0x1fff), 1);
        assert_eq!(page_room(0x2000), 4096);
    }

    #[test]
    fn head_fits_needs_three_bytes_in_the_page() {
        assert!(head_fits(0x1ffd));
        assert!(!head_fits(0x1ffe));
        assert!(!head_fits(0x1fff));
        assert!(head_fits(0x2000));
    }

    #[test]
    fn accepts_every_register_form_and_reports_its_length() {
        assert_eq!(sse4a_len(&[0x66, 0x0f, 0x78, 0xc1, 0x01, 0x02]), Some(6));
        assert_eq!(
            sse4a_len(&[0x66, 0x40, 0x0f, 0x78, 0xc1, 0x01, 0x02]),
            Some(7)
        );
        assert_eq!(sse4a_len(&[0x66, 0x0f, 0x79, 0xc1]), Some(4));
        assert_eq!(sse4a_len(&[0x66, 0x40, 0x0f, 0x79, 0xc1]), Some(5));
        assert_eq!(sse4a_len(&[0xf2, 0x0f, 0x78, 0xc1, 0x01, 0x02]), Some(6));
        assert_eq!(
            sse4a_len(&[0xf2, 0x40, 0x0f, 0x78, 0xc1, 0x01, 0x02]),
            Some(7)
        );
        assert_eq!(sse4a_len(&[0xf2, 0x0f, 0x79, 0xc1]), Some(4));
        assert_eq!(sse4a_len(&[0xf2, 0x40, 0x0f, 0x79, 0xc1]), Some(5));
    }

    #[test]
    fn rejects_a_slice_short_of_the_instruction() {
        let immediate = [0x66, 0x40, 0x0f, 0x78, 0xc1, 0x01, 0x02];
        for n in 0..immediate.len() {
            assert_eq!(
                sse4a_len(&immediate[..n]),
                None,
                "accepted a {n}-byte prefix"
            );
        }
        let register = [0x66, 0x0f, 0x79, 0xc1];
        for n in 0..register.len() {
            assert_eq!(
                sse4a_len(&register[..n]),
                None,
                "accepted a {n}-byte prefix"
            );
        }
    }

    #[test]
    fn rejects_a_memory_operand() {
        assert_eq!(sse4a_len(&[0x66, 0x0f, 0x78, 0x01, 0x01, 0x02]), None);
        assert_eq!(sse4a_len(&[0xf2, 0x0f, 0x79, 0x01]), None);
    }

    #[test]
    fn rejects_another_instruction() {
        assert_eq!(sse4a_len(&[0x66, 0x0f, 0x6f, 0xc1]), None);
        assert_eq!(sse4a_len(&[0x0f, 0x78, 0xc1, 0x01, 0x02]), None);
    }

    #[test]
    fn accepts_rsp_at_low_with_room() {
        assert!(stack_read_fits(0x1000, 0x1000, 0x2000));
    }

    #[test]
    fn accepts_rsp_exactly_at_high_minus_8() {
        assert!(stack_read_fits(0x1ff8, 0x1000, 0x2000));
    }

    #[test]
    fn rejects_a_read_past_high() {
        assert!(!stack_read_fits(0x1ff9, 0x1000, 0x2000));
    }

    #[test]
    fn rejects_rsp_below_low() {
        assert!(!stack_read_fits(0x0fff, 0x1000, 0x2000));
    }

    #[test]
    fn rejects_rsp_whose_end_would_overflow() {
        assert!(!stack_read_fits(usize::MAX, 0, usize::MAX));
    }

    #[test]
    fn rejects_inverted_bounds() {
        assert!(!stack_read_fits(0x1500, 0x2000, 0x1000));
    }
}
