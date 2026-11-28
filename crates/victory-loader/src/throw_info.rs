//! Bounds for the pointers an MSVC `throw` record hands the crash handler.
//!
//! A C++ throw arrives as `RaiseException(0xE06D7363, ...)`, whose
//! `ExceptionInformation` fields the throwing process fills in — including the
//! `ThrowInfo`, the thrown object and the catchable-type table. The magic in
//! `p[0]` is a public constant, so a title can forge the record and point those
//! fields anywhere. These helpers are pure and portable, so Linux tests cover
//! them even though only the Windows handler uses them.

/// Upper bound on the catchable-type table walk. A forged count must not turn
/// the handler into an unbounded loop over guest-chosen addresses.
const MAX_CATCHABLE_TYPES: usize = 64;

/// Whether `ptr` is a non-null canonical user-mode x86-64 address.
///
/// The throw's pointers come from the crashed process and are untrusted: a
/// forged record can name any value. Null and non-canonical values cannot be
/// mapped, so rejecting them before a dereference keeps the handler from
/// faulting on the obvious cases. A canonical-but-unmapped address can still
/// fault; this predicate does not make the dereference memory-safe.
pub(crate) fn is_user_pointer(ptr: usize) -> bool {
    // On x86-64 with 48-bit virtual addresses the user half ends at
    // 0x0000_7FFF_FFFF_FFFF; anything above is kernel space or non-canonical.
    ptr != 0 && ptr <= 0x0000_7FFF_FFFF_FFFF
}

/// The number of catchable types to read, capped so a forged count cannot make
/// the handler walk an unbounded table.
pub(crate) fn catchable_type_count(count: usize) -> usize {
    count.min(MAX_CATCHABLE_TYPES)
}

#[cfg(test)]
mod tests {
    use super::{catchable_type_count, is_user_pointer};

    #[test]
    fn null_is_not_a_user_pointer() {
        assert!(!is_user_pointer(0));
    }

    #[test]
    fn a_low_address_is_a_user_pointer() {
        assert!(is_user_pointer(0x1000));
    }

    #[test]
    fn the_user_ceiling_is_inclusive() {
        assert!(is_user_pointer(0x0000_7FFF_FFFF_FFFF));
    }

    #[test]
    fn above_the_user_ceiling_is_not_a_user_pointer() {
        assert!(!is_user_pointer(0x0000_8000_0000_0000));
    }

    #[test]
    fn the_top_of_the_address_space_is_not_a_user_pointer() {
        assert!(!is_user_pointer(usize::MAX));
    }

    #[test]
    fn an_empty_type_table_stays_empty() {
        assert_eq!(catchable_type_count(0), 0);
    }

    #[test]
    fn a_small_type_table_is_unchanged() {
        assert_eq!(catchable_type_count(10), 10);
    }

    #[test]
    fn a_large_type_table_is_capped() {
        assert_eq!(catchable_type_count(1000), 64);
    }

    #[test]
    fn a_forged_type_table_is_capped() {
        assert_eq!(catchable_type_count(usize::MAX), 64);
    }
}
