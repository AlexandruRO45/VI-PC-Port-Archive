//! `VICTORY_NO_WATCHDOG=1` (every build): stops the title's own hang
//! watchdog (#3624). Grand Theft Auto VI runs a thread that counts down 30
//! seconds whenever its main loop has not ticked, then writes to address 0
//! on purpose. A slow first world frame (pipelines made on a cold cache, a
//! long load) ends the run that way although nothing is broken. The thread
//! tests a quit flag (bit 0 of a byte) at its start and in every round, and
//! returns once it is set; this sets it. A real hang then hangs instead of
//! ending.
//!
//! The flag is found in the code, not at a fixed address, so other builds
//! of the title are covered: the watchdog is the one function that holds
//! both the 30-second countdown (`mov ebp, 30`) and a write to address 0
//! (`mov dword ptr [0], imm32`), and its flag is the writable byte it tests
//! first, and most often.

/// `mov dword ptr [0], imm32`: the title's deliberate fault.
const NULL_WRITE: [u8; 7] = [0xC7, 0x04, 0x25, 0, 0, 0, 0];
/// `mov ebp, 30`: the watchdog's countdown, in seconds.
const COUNTDOWN: [u8; 5] = [0xBD, 0x1E, 0, 0, 0];

/// The RVA of the watchdog's quit flag in code at `text_rva` (`text`),
/// with its functions in `pdata` (`RUNTIME_FUNCTION` entries: begin and end
/// RVA, unwind data); `writable` tells title data from the rest. `None`
/// when no function, or more than one, looks like the watchdog.
pub(crate) fn quit_flag(
    text_rva: u32,
    text: &[u8],
    pdata: &[u8],
    writable: &dyn Fn(u32) -> bool,
) -> Option<u32> {
    let has = |code: &[u8], what: &[u8]| code.windows(what.len()).any(|w| w == what);
    let mut found = None;
    for entry in pdata.as_chunks::<12>().0 {
        let rva = |at: usize| u32::from_le_bytes(entry[at..at + 4].try_into().unwrap());
        let (Some(begin), Some(end)) = (
            rva(0).checked_sub(text_rva),
            rva(4).checked_sub(text_rva),
        ) else {
            continue;
        };
        let Some(code) = text.get(begin as usize..end as usize) else {
            continue;
        };
        if !has(code, &NULL_WRITE) || !has(code, &COUNTDOWN) {
            continue;
        }
        let Some(flag) = tested_first_and_most(rva(0), code, writable) else {
            continue;
        };
        if found.replace(flag).is_some() {
            return None;
        }
    }
    found
}

/// The writable byte the function at `rva` (`code`) tests first and most
/// often (twice at least): `mov r8, byte ptr [rip+disp32]` followed within
/// ten bytes by `test r8, 1`.
fn tested_first_and_most(rva: u32, code: &[u8], writable: &dyn Fn(u32) -> bool) -> Option<u32> {
    let mut counts: Vec<(u32, u32)> = Vec::new();
    for at in 0..code.len().saturating_sub(6) {
        let (op, modrm) = (code[at], code[at + 1]);
        // 8A /r with mod 00, r/m 101: rip-relative; al, cl, dl or bl.
        if op != 0x8A || modrm & 0xC7 != 0x05 || modrm >> 3 & 7 > 3 {
            continue;
        }
        let reg = modrm >> 3 & 7;
        let next = &code[at + 6..(at + 16).min(code.len())];
        let test = next.windows(2).any(|w| reg == 0 && w == [0xA8, 0x01])
            || next.windows(3).any(|w| w == [0xF6, 0xC0 | reg, 0x01]);
        let disp = i32::from_le_bytes(code[at + 2..at + 6].try_into().unwrap());
        let target = (rva + at as u32 + 6).wrapping_add_signed(disp);
        if !test || !writable(target) {
            continue;
        }
        match counts.iter_mut().find(|(t, _)| *t == target) {
            Some((_, n)) => *n += 1,
            None => counts.push((target, 1)),
        }
    }
    let &(first, n) = counts.first()?;
    (n >= 2 && counts.iter().all(|&(t, m)| t == first || m < n)).then_some(first)
}

/// Sets the watchdog's quit flag in the image at `base` twice a second
/// (the title may clear it while starting the thread) if
/// `VICTORY_NO_WATCHDOG` is on; says which byte, or that none was found.
#[cfg(windows)]
pub(crate) fn stop(base: usize, info: &victory_pe::ImageInfo) {
    if std::env::var_os("VICTORY_NO_WATCHDOG").is_none_or(|v| v == "0") {
        return;
    }
    const WRITE: u32 = 0x8000_0000;
    let section = |name: &str| info.sections.iter().find(|s| s.name == name);
    // SAFETY: the sections of the mapped image, readable for their size.
    let bytes = |s: &victory_pe::SectionInfo| unsafe {
        std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize)
    };
    let writable = |rva: u32| {
        info.sections.iter().any(|s| {
            s.characteristics & WRITE != 0 && (s.rva..s.rva + s.virtual_size).contains(&rva)
        })
    };
    // shortcut: code in `.text` and functions in `.pdata`, as the title's
    // images have them; read the exception directory if a build differs.
    let flag = match (section(".text"), section(".pdata")) {
        (Some(text), Some(pdata)) => quit_flag(text.rva, bytes(text), bytes(pdata), &writable),
        _ => None,
    };
    let Some(flag) = flag else {
        eprintln!("VIctory: VICTORY_NO_WATCHDOG: no title watchdog found; it stays on");
        return;
    };
    eprintln!("VIctory: title watchdog off (its quit flag at title+{flag:#x}); a real hang now hangs");
    let at = base + flag as usize;
    std::thread::spawn(move || {
        loop {
            let at = at as *mut u8;
            // SAFETY: a byte of writable title data, found above.
            unsafe { at.write_volatile(at.read_volatile() | 1) };
            std::thread::sleep(std::time::Duration::from_millis(500));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::quit_flag;

    /// A function at 0x1000 that tests the byte at 0x9000 (twice, first)
    /// and 0x9004 (once), counts down 30 and writes to 0 if `watchdog`;
    /// then a function at 0x1100 that only writes to 0.
    fn image(countdown: bool) -> (Vec<u8>, Vec<u8>) {
        let mut text = vec![0xCCu8; 0x200];
        let check = |at: usize, reg: u8, flag: u32, text: &mut Vec<u8>| {
            let disp = (flag as i64 - (0x1000 + at as i64 + 6)) as i32;
            text[at] = 0x8A;
            text[at + 1] = 0x05 | reg << 3;
            text[at + 2..at + 6].copy_from_slice(&disp.to_le_bytes());
            let test: &[u8] = if reg == 0 { &[0xA8, 0x01] } else { &[0xF6, 0xC0 | reg, 0x01] };
            text[at + 6..at + 6 + test.len()].copy_from_slice(test);
        };
        check(0x00, 0, 0x9000, &mut text);
        check(0x10, 2, 0x9004, &mut text);
        if countdown {
            text[0x20..0x25].copy_from_slice(&[0xBD, 0x1E, 0, 0, 0]);
        }
        text[0x30..0x3B].copy_from_slice(&[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D]);
        check(0x40, 1, 0x9000, &mut text);
        text[0x100..0x10B].copy_from_slice(&[0xC7, 0x04, 0x25, 0, 0, 0, 0, 0x21, 0xD4, 0x8B, 0x4D]);
        let mut pdata = Vec::new();
        for (begin, end) in [(0x1000u32, 0x1080u32), (0x1100, 0x1180)] {
            for v in [begin, end, 0] {
                pdata.extend(v.to_le_bytes());
            }
        }
        (text, pdata)
    }

    #[test]
    fn the_watchdogs_quit_flag_is_found_in_its_code() {
        // Given the title's code: a watchdog (countdown, null write, flag tests) and another function that writes to 0
        let (text, pdata) = image(true);
        let data = |rva: u32| (0x9000..0xA000).contains(&rva);
        // When the quit flag is searched for
        // Then it is the byte the watchdog tests first and most, not the one it tests once
        assert_eq!(quit_flag(0x1000, &text, &pdata, &data), Some(0x9000));
        // And a byte outside title data is not taken for it
        assert_eq!(quit_flag(0x1000, &text, &pdata, &|_| false), None);
    }

    #[test]
    fn no_countdown_no_watchdog() {
        // Given code where nothing counts down 30 seconds
        let (text, pdata) = image(false);
        // When the quit flag is searched for
        // Then none is found, so nothing of the title's is written
        assert_eq!(quit_flag(0x1000, &text, &pdata, &|_| true), None);
    }
}
