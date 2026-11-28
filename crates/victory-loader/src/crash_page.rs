//! Page boundaries for the instruction bytes the exception handler reads.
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

#[cfg(test)]
mod tests {
    use super::{head_fits, page_room};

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
}
