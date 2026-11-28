//! The TLS directory's `AddressOfIndex` field.
//!
//! `parse_tls` validates that the TLS directory lies in a section, but not
//! the pointer in its `AddressOfIndex` field. A zero there is malformed: the
//! image asks to have its index written at address 0.

/// Returns the location an image's TLS index is stored at.
///
/// A null `AddressOfIndex` is not a usable index location, so `0` yields
/// `None`; any other value is returned unchanged.
pub(crate) fn index_slot(raw: usize) -> Option<usize> {
    if raw == 0 { None } else { Some(raw) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_is_not_a_slot() {
        assert_eq!(index_slot(0), None);
    }

    #[test]
    fn nonzero_is_returned_unchanged() {
        assert_eq!(index_slot(0x1000), Some(0x1000));
        assert_eq!(index_slot(usize::MAX), Some(usize::MAX));
    }
}
