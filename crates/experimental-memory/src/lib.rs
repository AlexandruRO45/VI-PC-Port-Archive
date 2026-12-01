/// Reads the decoder switch once when configuring a caller.
/// `TILL` enables native decoding, ignoring ASCII case. `FRAN`, an unset variable, and
/// any unrecognised value select the Rust reference through `decode_bc7`.
pub fn native_bc7_requested() -> bool {
    std::env::var("VICTORY_BC7_NATIVE").is_ok_and(|value| value.eq_ignore_ascii_case("TILL"))
}

/// BCPack tables in the layout expected by the experimental C ABI.
pub struct Tables<'a> {
    pub frequencies: &'a [u16; 128 * 9],
    pub controls: &'a [u8; 512 * 2],
    pub dictionary: &'a [u8; 255 * 116],
}

/// Selects the native BCPack BC7 decoder when enabled and requested.
/// Scratch is caller-owned and needs 32 bytes per 16-byte output block.
/// The reference callback must replace the entire output on success, since
/// a failed native decode may have finished only part of the output.
pub fn decode_bc7<E>(
    use_native: bool,
    input: &[u8],
    tables: Tables<'_>,
    scratch: &mut [u8],
    output: &mut [u8],
    reference: impl FnOnce(&[u8], &mut [u8]) -> Result<(), E>,
) -> Result<(), E> {
    #[cfg(all(feature = "native-entropy", target_os = "windows"))]
    if use_native {
        // SAFETY: The slices supply their actual lengths and are valid for
        // the call. Mutable borrows keep scratch and output disjoint from
        // each other and from all borrowed inputs.
        let status = unsafe {
            fox_bc7_decode(
                input.as_ptr(),
                input.len(),
                tables.frequencies.as_ptr(),
                tables.frequencies.len(),
                tables.controls.as_ptr(),
                tables.controls.len(),
                tables.dictionary.as_ptr(),
                tables.dictionary.len(),
                scratch.as_mut_ptr(),
                scratch.len(),
                output.as_mut_ptr(),
                output.len(),
            )
        };
        if status == 0 {
            return Ok(());
        }
    }

    #[cfg(not(all(feature = "native-entropy", target_os = "windows")))]
    let _ = (use_native, tables, scratch);
    reference(input, output)
}

#[cfg(all(feature = "native-entropy", target_os = "windows"))]
#[link(name = "fox_bc7_entropy", kind = "raw-dylib")]
unsafe extern "C" {
    fn fox_bc7_decode(
        input: *const u8,
        input_size: usize,
        frequencies: *const u16,
        frequency_count: usize,
        controls: *const u8,
        control_size: usize,
        dictionary: *const u8,
        dictionary_size: usize,
        scratch: *mut u8,
        scratch_size: usize,
        output: *mut u8,
        output_size: usize,
    ) -> i32;
}


#[cfg(all(windows, feature = "hybrid-preload"))]
pub mod preload;
