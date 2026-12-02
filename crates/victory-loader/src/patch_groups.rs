//! Applying a title profile's patch groups (`docs/title-profile-format.md`)
//! to the executable's image: before it is mapped (the prepared copy, by
//! image offset through the section table), or once mapped (the image in
//! memory, before any of its code runs). All or nothing, over every group a
//! choice needs: every site's stock bytes of all of them are checked and
//! their bytes worked out first ([`plan_prepared`]), and nothing is written
//! if one differs, or one asks for a value the run has not given.

use victory_profile::{Profile, Refused, Values};

use crate::PreparedImage;

/// The bytes of the prepared image `image` at image offset `offset`, `len`
/// of them, as a range of its file.
fn file_range(image: &PreparedImage, offset: u64, len: usize) -> Option<std::ops::Range<usize>> {
    let rva = u32::try_from(offset).ok()?;
    let len = u32::try_from(len).ok()?;
    let end = rva.checked_add(len)?;
    image.info.sections.iter().find_map(|section| {
        let start = rva.checked_sub(section.rva)?;
        let backed = if section.virtual_size == 0 {
            section.file_size
        } else {
            section.file_size.min(section.virtual_size)
        };
        if end.checked_sub(section.rva)? > backed {
            return None;
        }
        let file = section.file_offset.checked_add(start)? as usize;
        let file_end = file.checked_add(len as usize)?;
        (file_end <= image.bytes.len()).then_some(file..file_end)
    })
}

/// The runs (image offset, bytes) that `groups` (each with its values) would
/// write into `image`, every group checked; nothing is written.
pub fn plan_prepared(
    profile: &Profile,
    groups: &[(&str, &Values)],
    image: &PreparedImage,
) -> Result<Vec<(u64, Vec<u8>)>, Refused> {
    if profile.image() != image.original_hash.as_bytes() {
        return Err(Refused::Image {
            profile: victory_profile::hex_of(profile.image()),
            executable: image.original_hash.to_hex().to_string(),
        });
    }
    let mut runs = Vec::new();
    for &(group, values) in groups {
        let mut more = profile.writes(group, values, |offset, len| {
            file_range(image, offset, len).map(|r| image.bytes[r].to_vec())
        })?;
        // Every run lies within a site checked above, so inside the image.
        if let Some(&(offset, _)) = more
            .iter()
            .find(|(offset, bytes)| file_range(image, *offset, bytes.len()).is_none())
        {
            return Err(Refused::Stock {
                group: group.to_string(),
                offset,
            });
        }
        runs.append(&mut more);
    }
    Ok(runs)
}

/// Writes `runs` of [`plan_prepared`] into `image`; the bytes written.
pub fn write_prepared(runs: &[(u64, Vec<u8>)], image: &mut PreparedImage) -> usize {
    let mut written = 0;
    for (offset, bytes) in runs {
        if let Some(r) = file_range(image, *offset, bytes.len()) {
            image.bytes[r].copy_from_slice(bytes);
            written += bytes.len();
        }
    }
    written
}

/// Applies `groups` to the prepared image `image`, all or nothing; the bytes
/// written.
pub fn apply_prepared(
    profile: &Profile,
    groups: &[(&str, &Values)],
    image: &mut PreparedImage,
) -> Result<usize, Refused> {
    let runs = plan_prepared(profile, groups, image)?;
    let written = write_prepared(&runs, image);
    let names: Vec<&str> = groups.iter().map(|g| g.0).collect();
    tracing::info!(groups = ?names, written, "title profile: patch groups applied");
    Ok(written)
}

/// Applies `group` to the image of `size` bytes mapped at `base`, all or
/// nothing: every site is checked, then every run made writable, and only
/// then is anything written (a run Windows would not make writable leaves
/// the group unwritten). The bytes written.
///
/// # Safety
/// The image stays mapped and no thread runs its code yet.
#[cfg(windows)]
pub unsafe fn apply_mapped(profile: &Profile, group: &str, values: &Values, base: usize, size: usize) -> Result<usize, Refused> {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let inside = |offset: u64, len: usize| usize::try_from(offset).ok().and_then(|o| o.checked_add(len)).is_some_and(|end| end <= size);
    let runs = profile.writes(group, values, |offset, len| {
        // SAFETY: inside the mapped image (checked).
        inside(offset, len).then(|| unsafe { std::slice::from_raw_parts((base + offset as usize) as *const u8, len) }.to_vec())
    })?;
    // Every run made writable first; each one's old protection kept.
    let mut opened: Vec<(usize, usize, u32)> = Vec::with_capacity(runs.len());
    for (offset, bytes) in &runs {
        let at = base + *offset as usize;
        let mut old = 0;
        // SAFETY: bytes of a site checked above; nothing runs them yet.
        if unsafe { VirtualProtect(at as *const _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
            for &(at, len, old) in &opened {
                let mut was = 0;
                // SAFETY: put back as it was.
                unsafe { VirtualProtect(at as *const _, len, old, &mut was) };
            }
            tracing::warn!(group, offset = %format_args!("{offset:#x}"), "title profile: Windows would not make a patch site writable; the group is not applied");
            return Err(Refused::Stock { group: group.to_string(), offset: *offset });
        }
        opened.push((at, bytes.len(), old));
    }
    let mut written = 0;
    for ((_, bytes), &(at, len, old)) in runs.iter().zip(&opened) {
        // SAFETY: made writable above; put back after.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, len);
            let mut was = 0;
            VirtualProtect(at as *const _, len, old, &mut was);
            FlushInstructionCache(GetCurrentProcess(), at as *const _, len);
        }
        written += len;
    }
    tracing::info!(group, written, "title profile: patch group applied");
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn refuses_late_group_or_other_image_without_writing_any_runs() {
        let original = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let mut prepared = crate::prepare(&original).unwrap();
        let section = prepared
            .info
            .sections
            .iter()
            .find(|section| section.file_size >= 2)
            .unwrap();
        let start = section.rva;
        let file = section.file_offset as usize;
        let snapshot = prepared.bytes.clone();
        let test_file = |hash: &str| {
            format!(
                r#"
format = 1

[image]
blake3 = "{hash}"

[[patch]]
group = "first"
offset = {start}
stock = "{:02x}"
replace = "ff"

[[patch]]
group = "second"
offset = {}
stock = "{:02x}"
replace = "ee"
"#,
                snapshot[file],
                start + 1,
                snapshot[file + 1] ^ 0xff
            )
        };
        let empty = Values::default();
        let groups = [("first", &empty), ("second", &empty)];
        let profile = Profile::parse(
            &test_file(prepared.original_hash.to_hex().as_str()),
            Path::new("."),
            prepared.original_hash.as_bytes(),
        )
        .unwrap();
        assert!(
            matches!(apply_prepared(&profile, &groups, &mut prepared), Err(Refused::Stock { group, .. }) if group == "second")
        );
        assert_eq!(prepared.bytes, snapshot);
        let other = [99; 32];
        let profile = Profile::parse(
            &test_file(&victory_profile::hex_of(&other)),
            Path::new("."),
            &other,
        )
        .unwrap();
        assert!(matches!(
            apply_prepared(&profile, &groups[..1], &mut prepared),
            Err(Refused::Image { .. })
        ));
        assert_eq!(prepared.bytes, snapshot);
    }

    #[test]
    fn refuses_stock_bytes_that_cross_a_section_boundary() {
        let original = std::fs::read(std::env::current_exe().unwrap()).unwrap();
        let prepared = crate::prepare(&original).unwrap();
        let section = prepared
            .info
            .sections
            .iter()
            .find(|section| {
                section.file_size != 0
                    && section.virtual_size != 0
                    && (section.file_offset + section.file_size.min(section.virtual_size))
                        < prepared.bytes.len() as u32
            })
            .unwrap();
        let last = u64::from(section.rva + section.file_size.min(section.virtual_size) - 1);
        assert!(file_range(&prepared, last, 1).is_some());
        assert_eq!(file_range(&prepared, last, 2), None);
    }
}
