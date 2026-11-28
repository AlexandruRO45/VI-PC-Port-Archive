//! Writes to import-address-table slots without assuming their alignment.

/// Writes `value` to `slot`.
///
/// The PE parser does not guarantee that an import slot is 8-byte aligned, so
/// the store must not assume it.
///
/// # Safety
///
/// `slot` must be valid for writes of 8 bytes; it may be unaligned.
pub(crate) unsafe fn write(slot: *mut u64, value: u64) {
    // SAFETY: forwarded from the caller; `write_unaligned` has no alignment
    // requirement.
    unsafe { std::ptr::write_unaligned(slot, value) };
}

#[cfg(test)]
mod tests {
    use super::write;

    #[repr(align(8))]
    struct Aligned([u8; 16]);

    #[test]
    fn writes_an_aligned_slot() {
        let mut buf = Aligned([0u8; 16]);
        let slot = buf.0.as_mut_ptr() as *mut u64;
        assert_eq!(slot as usize % 8, 0);

        let value = 0x0123_4567_89ab_cdef;
        // SAFETY: `slot` points at 8 writable bytes in `buf`.
        unsafe { write(slot, value) };
        // SAFETY: the write above initialized the same 8 bytes.
        assert_eq!(unsafe { std::ptr::read_unaligned(slot) }, value);
    }

    #[test]
    fn writes_an_unaligned_slot() {
        let mut buf = Aligned([0u8; 16]);
        let slot = buf.0.as_mut_ptr().wrapping_add(1) as *mut u64;
        assert_eq!(slot as usize % 8, 1);

        let value = 0x1122_3344_5566_7788;
        // SAFETY: `slot` starts one byte into `buf` and 8 bytes remain writable.
        unsafe { write(slot, value) };
        // SAFETY: the write above initialized the same 8 bytes.
        assert_eq!(unsafe { std::ptr::read_unaligned(slot) }, value);
    }
}
